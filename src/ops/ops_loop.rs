//! Built-in `octos`-driven Autonomous `OpsLoop` Runtime (PRD §1.7.2).
//!
//! Runs the complete 6-phase event-driven lifecycle:
//! `Detect -> Diagnose -> Plan -> Act/Propose -> Verify -> Postmortem`
//!
//! Model & Runtime Execution Chain:
//! 1. Real `octos` CLI binary (`OMINIX_OCTOS_BIN` or auto-discovered from `PATH` / `~/.local/bin/octos`):
//!    `octos chat --provider local --base-url <url> --api-type openai|oasp --model <model>
//!     --max-iterations <n> --data-dir <dir> --no-session-persistence --sandbox read-only
//!     --ask-for-approval never --no-retry --json --message <prompt>`
//! 2. Primary fast triage model (`Qwen4-35B-A3B-oQ4e-mtp`) -> Escalation root-cause model
//!    (`DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`) automatic failover.
//! 3. Direct HTTP LLM fallback via `ClusterScheduler` / `KdnRouter` if `octos` is absent or fails.
//! 4. Deterministic rule-engine fallback if all LLM backends are unreachable.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::process::Command;

use crate::backend::{BackendChatResponse, KdnRouteRequest};
use crate::cluster::AcquireOptions;
use crate::state::AppState;

use super::telemetry::{collect_telemetry_snapshot, detect_anomalies, TelemetrySnapshot};
use super::tools::{
    execute_ops_tool, list_ops_tools, OpsToolCallRequest, OpsToolCallResult, OpsToolTier,
};
use super::{now_ms, IncidentSeverity, IncidentStatus};

/// Auto-discover the compiled `octos` binary from `OMINIX_OCTOS_BIN`, `PATH`,
/// or standard user install locations (`~/.local/bin/octos`, `/usr/local/bin/octos`).
pub fn discover_octos_binary() -> Option<String> {
    if let Ok(raw) = std::env::var("OMINIX_OCTOS_BIN") {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("disabled")
        {
            return None;
        }
        if Path::new(trimmed).is_file() {
            return Some(trimmed.to_string());
        }
    }

    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("octos");
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().to_string());
            }
        }
    }

    let mut fallback_candidates: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        fallback_candidates.push(PathBuf::from(home).join(".local/bin/octos"));
    }
    fallback_candidates.push(PathBuf::from("/Users/ms001/.local/bin/octos"));
    fallback_candidates.push(PathBuf::from("/usr/local/bin/octos"));

    for cand in fallback_candidates {
        if cand.is_file() {
            return Some(cand.to_string_lossy().to_string());
        }
    }
    None
}

/// Runtime configuration for the built-in `octos` autonomous `OpsLoop`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsLoopConfig {
    /// Background autonomous polling loop (off by default unless `OMINIX_OPS_LOOP_ENABLED=1`).
    pub enabled: bool,
    pub interval_secs: u64,
    /// Fast routine triage model (default: local cluster Qwen4).
    pub primary_model: String,
    /// Complex/critical root-cause escalation model (default: local cluster DeepSeek).
    pub escalation_model: String,
    /// Wired memory warning threshold in GiB triggering anomaly detection.
    pub wired_warn_gb: f64,
    /// Allow Tier 1 self-healing actions to run automatically during autonomous cycles.
    pub auto_heal_tier1: bool,
    /// Path to the `octos` CLI binary (auto-discovered via `OMINIX_OCTOS_BIN` or `PATH`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub octos_bin: Option<String>,
    /// Wire protocol passed to `octos chat --api-type` (`openai` or `oasp`).
    pub octos_api_type: String,
    /// Optional explicit local `OminiX-API` base URL for `octos chat --base-url`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub octos_base_url: Option<String>,
    /// Maximum agentic iterations passed to `octos chat --max-iterations`.
    pub octos_max_iterations: u32,
    /// Hard wall-clock timeout in seconds for each `octos chat` subprocess invocation.
    pub octos_timeout_secs: u64,
    /// Isolated data directory for `octos chat --data-dir`.
    pub octos_data_dir: String,
    /// Optional OASP Unix Domain Socket path for local `octos` agent sessions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oasp_socket: Option<String>,
}

impl Default for OpsLoopConfig {
    fn default() -> Self {
        let default_data_dir = std::env::temp_dir()
            .join("ominix-octos-ops")
            .to_string_lossy()
            .to_string();
        Self {
            enabled: false,
            interval_secs: 30,
            primary_model: "Qwen4-35B-A3B-oQ4e-mtp".to_string(),
            escalation_model: "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp".to_string(),
            wired_warn_gb: 175.0,
            auto_heal_tier1: false,
            octos_bin: discover_octos_binary(),
            octos_api_type: "openai".to_string(),
            octos_base_url: None,
            octos_max_iterations: 3,
            octos_timeout_secs: 45,
            octos_data_dir: default_data_dir,
            oasp_socket: crate::handlers::oasp::resolve_oasp_socket_path()
                .map(|p| p.to_string_lossy().to_string()),
        }
    }
}

impl OpsLoopConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("OMINIX_OPS_LOOP_ENABLED") {
            cfg.enabled = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
        }
        if let Ok(v) = std::env::var("OMINIX_OPS_LOOP_INTERVAL_SECS") {
            if let Ok(n) = v.trim().parse::<u64>() {
                cfg.interval_secs = n.max(5);
            }
        }
        if let Ok(v) = std::env::var("OMINIX_OPS_PRIMARY_MODEL") {
            if !v.trim().is_empty() {
                cfg.primary_model = v.trim().to_string();
            }
        }
        if let Ok(v) = std::env::var("OMINIX_OPS_ESCALATION_MODEL") {
            if !v.trim().is_empty() {
                cfg.escalation_model = v.trim().to_string();
            }
        }
        if let Ok(v) = std::env::var("OMINIX_OPS_WIRED_WARN_GB") {
            if let Ok(g) = v.trim().parse::<f64>() {
                if g > 0.0 {
                    cfg.wired_warn_gb = g;
                }
            }
        }
        if let Ok(v) = std::env::var("OMINIX_OPS_AUTO_HEAL_TIER1") {
            cfg.auto_heal_tier1 = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
        }
        cfg.octos_bin = discover_octos_binary();
        if let Ok(v) = std::env::var("OMINIX_OCTOS_API_TYPE") {
            let t = v.trim().to_ascii_lowercase();
            if matches!(t.as_str(), "openai" | "oasp" | "responses") {
                cfg.octos_api_type = t;
            }
        }
        if let Ok(v) = std::env::var("OMINIX_OPS_LOCAL_API_URL") {
            if !v.trim().is_empty() {
                cfg.octos_base_url = Some(v.trim().to_string());
            }
        }
        if let Ok(v) = std::env::var("OMINIX_OCTOS_MAX_ITERATIONS") {
            if let Ok(n) = v.trim().parse::<u32>() {
                cfg.octos_max_iterations = n.clamp(1, 16);
            }
        }
        if let Ok(v) = std::env::var("OMINIX_OCTOS_TIMEOUT_SECS") {
            if let Ok(n) = v.trim().parse::<u64>() {
                cfg.octos_timeout_secs = n.clamp(5, 300);
            }
        }
        if let Ok(v) = std::env::var("OMINIX_OCTOS_DATA_DIR") {
            if !v.trim().is_empty() {
                cfg.octos_data_dir = v.trim().to_string();
            }
        }
        cfg
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedOpsAction {
    pub tool: String,
    pub args: Value,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsDiagnosisCard {
    pub incident_id: String,
    pub severity: IncidentSeverity,
    pub target: String,
    pub model_used: String,
    pub runtime: String,
    pub root_cause: String,
    pub planned_actions: Vec<PlannedOpsAction>,
    pub executed_actions: Vec<OpsToolCallResult>,
    pub verified_cleared: bool,
    pub postmortem: String,
}

/// Output of one complete `Detect -> Diagnose -> Plan -> Act/Propose -> Verify -> Postmortem` cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsLoopCycleReport {
    pub ts_ms: u64,
    pub cluster_epoch: u64,
    pub anomalies_detected: usize,
    pub diagnoses: Vec<OpsDiagnosisCard>,
}

/// Interactive natural-language AIOps request (`POST /v1/ops/agent/chat`).
#[derive(Debug, Clone, Deserialize)]
pub struct OpsAgentRequest {
    pub prompt: String,
    #[serde(default)]
    pub escalate: bool,
    #[serde(default = "default_true")]
    pub dry_run: bool,
    #[serde(default)]
    pub execute_plan: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsAgentResponse {
    pub ok: bool,
    pub runtime: String,
    pub model_used: String,
    pub reply: String,
    pub planned_actions: Vec<PlannedOpsAction>,
    pub tool_results: Vec<OpsToolCallResult>,
}

/// Result of calling the local cluster model via `octos` CLI or direct HTTP failover.
struct OpsModelResult {
    model_used: String,
    runtime: String,
    content: String,
}

/// Format a base URL for `octos chat --base-url` according to `--api-type`.
fn format_octos_base_url(raw_root: &str, api_type: &str) -> String {
    let trimmed = raw_root.trim().trim_end_matches('/');
    if api_type == "oasp" {
        if trimmed.starts_with("unix://") || trimmed.starts_with("ws://") || trimmed.starts_with("wss://") {
            return trimmed.to_string();
        }
        return trimmed.to_string();
    }
    if trimmed.ends_with("/v1") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1")
    }
}

/// Execute the real `octos` CLI binary in non-interactive, sandboxed, ephemeral `--json` mode
/// with a strict bounded timeout and automatic process kill on drop.
async fn invoke_octos_cli(
    cfg: &OpsLoopConfig,
    base_url: &str,
    model_id: &str,
    system_prompt: &str,
    user_prompt: &str,
) -> Option<OpsModelResult> {
    let octos_bin = cfg.octos_bin.as_deref()?;
    if !Path::new(octos_bin).is_file() {
        return None;
    }

    let api_type = cfg.octos_api_type.as_str();
    let effective_url = format_octos_base_url(base_url, api_type);
    let _ = std::fs::create_dir_all(&cfg.octos_data_dir);
    // Keep `--cwd` strictly distinct from `--data-dir` (octos rejects `cwd == data_dir`
    // with `chat_workspace_reserved`) while preventing `.octos-workspace.toml` in the repo root.
    let work_dir = std::env::temp_dir().join("ominix-octos-ops-workspace");
    let _ = std::fs::create_dir_all(&work_dir);

    let combined_prompt = format!(
        "{system_prompt}\n\nRespond ONLY with the requested JSON object (no markdown fences, no tool calls).\n\nContext:\n{user_prompt}"
    );

    let mut cmd = Command::new(octos_bin);
    cmd.arg("chat")
        .arg("--cwd")
        .arg(&work_dir)
        .arg("--provider")
        .arg("local")
        .arg("--base-url")
        .arg(&effective_url)
        .arg("--api-type")
        .arg(api_type)
        .arg("--model")
        .arg(model_id)
        .arg("--max-iterations")
        .arg(cfg.octos_max_iterations.max(1).to_string())
        .arg("--data-dir")
        .arg(&cfg.octos_data_dir)
        .arg("--no-session-persistence")
        .arg("--sandbox")
        .arg("read-only")
        .arg("--ask-for-approval")
        .arg("never")
        .arg("--no-retry")
        .arg("--json")
        .arg("--message")
        .arg(&combined_prompt)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(octos_bin, error = %e, "Failed to spawn octos CLI subprocess");
            return None;
        }
    };

    let timeout = Duration::from_secs(cfg.octos_timeout_secs.max(5));
    let output = match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => {
            tracing::warn!(octos_bin, error = %e, "octos CLI wait_with_output failed");
            return None;
        }
        Err(_) => {
            tracing::warn!(
                octos_bin,
                timeout_secs = cfg.octos_timeout_secs,
                "octos CLI timed out; falling back to direct HTTP inference"
            );
            return None;
        }
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        tracing::debug!(
            octos_bin,
            code = ?output.status.code(),
            stderr = %stderr.chars().take(240).collect::<String>(),
            "octos CLI returned non-zero status; falling back to direct HTTP inference"
        );
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }

    // `octos chat --json` emits a single JSON line:
    // `{"text": "...", "model": "...", "input_tokens": N, "output_tokens": M}`.
    let last_line = trimmed.lines().rev().find(|l| !l.trim().is_empty())?;
    if let Ok(parsed) = serde_json::from_str::<Value>(last_line) {
        if parsed.get("error").is_some() {
            return None;
        }
        if let Some(txt) = parsed.get("text").and_then(Value::as_str).map(str::trim) {
            if !txt.is_empty() {
                let model = parsed
                    .get("model")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(model_id)
                    .to_string();
                return Some(OpsModelResult {
                    model_used: model,
                    runtime: format!("octos-cli/{api_type}"),
                    content: txt.to_string(),
                });
            }
        }
    }

    Some(OpsModelResult {
        model_used: model_id.to_string(),
        runtime: format!("octos-cli/{api_type}"),
        content: trimmed.to_string(),
    })
}

/// Resolve an accessible HTTP/OASP endpoint for `model_id` so `octos chat` can call it.
async fn resolve_model_endpoint_for_octos(state: &AppState, model_id: &str) -> Option<String> {
    let cfg = &state.ops.config;
    if let Some(ref explicit) = cfg.octos_base_url {
        return Some(explicit.clone());
    }
    if cfg.octos_api_type == "oasp" {
        if let Some(ref sock) = cfg.oasp_socket {
            if Path::new(sock).exists() {
                return Some(format!("unix://{sock}"));
            }
        }
    }
    // Check live KdnRouter replicas serving `model_id`.
    let (replicas, _) = state.kdn_router.snapshots().await;
    if let Some(rep) = replicas.iter().find(|r| {
        r.healthy
            && !r.draining
            && r.base_url.is_some()
            && (r.models.is_empty() || r.models.iter().any(|m| m == model_id))
    }) {
        return rep.base_url.clone();
    }
    // Check live ClusterScheduler ready replicas.
    if let Some(cluster) = state.cluster.as_ref() {
        if let Some((_replica_id, base_url)) = cluster.ready_replicas_for_model(model_id).await.into_iter().next() {
            return Some(base_url);
        }
    }
    None
}

/// Invoke the local cluster's own Qwen4 (fast routine) or DeepSeek (complex escalation):
/// 1. Real `octos chat` subprocess against local endpoint (`Qwen4 -> DeepSeek` failover),
/// 2. Direct HTTP failover via `ClusterScheduler` / `KdnRouter` (`Qwen4 -> DeepSeek`),
/// 3. Caller falls back cleanly to deterministic rule engine if all backends are offline.
async fn invoke_local_cluster_model(
    state: &AppState,
    system_prompt: &str,
    user_prompt: &str,
    escalate: bool,
) -> Option<OpsModelResult> {
    let cfg = &state.ops.config;
    let candidates: Vec<&str> = if escalate {
        vec![cfg.escalation_model.as_str(), cfg.primary_model.as_str()]
    } else {
        vec![cfg.primary_model.as_str(), cfg.escalation_model.as_str()]
    };

    // 1. Real `octos` CLI runtime execution (auto-discovered or `OMINIX_OCTOS_BIN`).
    if cfg.octos_bin.is_some() {
        for model_id in &candidates {
            if let Some(base_url) = resolve_model_endpoint_for_octos(state, model_id).await {
                if let Some(res) =
                    invoke_octos_cli(cfg, &base_url, model_id, system_prompt, user_prompt).await
                {
                    return Some(res);
                }
            }
        }
    }

    let build_body = |model_id: &str| {
        serde_json::to_vec(&json!({
            "model": model_id,
            "stream": false,
            "temperature": 0.1,
            "max_tokens": 1024,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        }))
        .unwrap_or_default()
    };

    // 2. Direct ClusterScheduler HTTP failover (prefers already-ready replicas first).
    if let Some(cluster) = state.cluster.as_ref() {
        for model_id in &candidates {
            if !cluster.routes_model(model_id).await {
                continue;
            }
            if cluster.ready_replicas_for_model(model_id).await.is_empty() {
                continue;
            }
            let opts = AcquireOptions {
                prefix_key: Some(format!("ops-loop:{model_id}")),
                schedule_class: "control".into(),
                priority: 190,
                ..AcquireOptions::default()
            };
            if let Ok(lease) = cluster.acquire_replica(model_id, opts, None).await {
                if let Ok(resp) = lease
                    .post_chat_completions(build_body(&lease.model_id), Some("application/json"))
                    .await
                {
                    if resp.status().is_success() {
                        if let Ok(val) = resp.json::<Value>().await {
                            if let Some(txt) = extract_assistant_text(&val) {
                                return Some(OpsModelResult {
                                    model_used: lease.model_id.clone(),
                                    runtime: "octos-opsloop/cluster".into(),
                                    content: txt,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Direct KdnRouter HTTP failover (Ascend 910B / MLX / SGLang upstreams).
    if !state.kdn_router.is_empty().await {
        for model_id in &candidates {
            if !state.kdn_router.has_route_for_model(model_id).await {
                continue;
            }
            let req = KdnRouteRequest {
                model_id: (*model_id).to_string(),
                prefix_key: Some(format!("ops-loop:{model_id}")),
                ..Default::default()
            };
            if let Ok(lease) = state.kdn_router.select_and_lease(&req).await {
                if let Ok(resp) = lease
                    .backend
                    .chat_completions(build_body(model_id), Some("application/json".into()))
                    .await
                {
                    let val_opt = match resp {
                        BackendChatResponse::Json { body, .. } => Some(body),
                        BackendChatResponse::Stream { response } => response.json::<Value>().await.ok(),
                    };
                    if let Some(val) = val_opt {
                        if let Some(txt) = extract_assistant_text(&val) {
                            return Some(OpsModelResult {
                                model_used: (*model_id).to_string(),
                                runtime: "octos-opsloop/kdn".into(),
                                content: txt,
                            });
                        }
                    }
                }
            }
        }
    }

    None
}

fn extract_assistant_text(val: &Value) -> Option<String> {
    val.pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Extract a JSON object from raw model output (handles optional markdown code fences or prose prefix).
fn extract_json_object_str(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed
        .strip_prefix("```json")
        .and_then(|s| s.strip_suffix("```"))
        .or_else(|| trimmed.strip_prefix("```").and_then(|s| s.strip_suffix("```")))
    {
        return inner.trim();
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if end > start {
            return &trimmed[start..=end];
        }
    }
    trimmed
}

/// Parse optional JSON plan `{ "root_cause": "...", "actions": [{"tool": ..., "args": ..., "reason": ...}] }`
/// returned by `octos` / Qwen4 / DeepSeek, falling back cleanly to plain-text root-cause + rule recommendations.
fn parse_model_diagnosis_plan(
    raw: &str,
    fallback_actions: Vec<PlannedOpsAction>,
) -> (String, Vec<PlannedOpsAction>) {
    let json_candidate = extract_json_object_str(raw);

    if let Ok(val) = serde_json::from_str::<Value>(json_candidate) {
        let root_cause = val
            .get("root_cause")
            .or_else(|| val.get("reply"))
            .and_then(Value::as_str)
            .unwrap_or(raw.trim())
            .to_string();
        let actions: Vec<PlannedOpsAction> = val
            .get("actions")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        let tool = item.get("tool").and_then(Value::as_str)?.to_string();
                        let args = item.get("args").cloned().unwrap_or_else(|| json!({}));
                        let reason = item
                            .get("reason")
                            .and_then(Value::as_str)
                            .unwrap_or("recommended by ops model")
                            .to_string();
                        Some(PlannedOpsAction { tool, args, reason })
                    })
                    .collect()
            })
            .unwrap_or(fallback_actions);
        return (root_cause, actions);
    }

    (raw.trim().to_string(), fallback_actions)
}

fn deterministic_plan_for_anomaly(kind: &str, target: &str) -> Vec<PlannedOpsAction> {
    match kind {
        "wired_memory_pressure" => vec![PlannedOpsAction {
            tool: "cluster.rebalance".into(),
            args: json!({"action": "evict_idle", "force": false}),
            reason: format!("Relieve wired memory pressure on node '{target}' by evicting idle sidecars"),
        }],
        "node_offline" => vec![PlannedOpsAction {
            tool: "node.cordon".into(),
            args: json!({"node_id": target}),
            reason: format!("Cordon offline node '{target}' to prevent scheduling onto dead host"),
        }],
        "replica_unhealthy" => vec![PlannedOpsAction {
            tool: "kdn.directory".into(),
            args: json!({}),
            reason: format!("Inspect KDN routing state while replica '{target}' is excluded"),
        }],
        _ => vec![PlannedOpsAction {
            tool: "metrics.query".into(),
            args: json!({}),
            reason: "Collect detailed 4-layer telemetry snapshot".into(),
        }],
    }
}

/// Run one full 6-phase `octos` `OpsLoop` cycle:
/// `Detect -> Diagnose (octos/Qwen4/DeepSeek) -> Plan -> Act/Propose -> Verify -> Postmortem`.
pub async fn run_ops_loop_cycle_once(state: &AppState) -> OpsLoopCycleReport {
    // Phase 1: Detect
    let snap: TelemetrySnapshot = collect_telemetry_snapshot(state).await;
    let anomalies = detect_anomalies(&snap, state.ops.config.wired_warn_gb);
    let mut diagnoses = Vec::with_capacity(anomalies.len());

    let tools_summary: Vec<String> = list_ops_tools()
        .into_iter()
        .map(|t| format!("{} ({})", t.name, t.tier.as_str()))
        .collect();
    let system_prompt = format!(
        "You are the OminiX-API v2 octos AIOps agent. Respond with JSON: \
         {{\"root_cause\": \"...\", \"actions\": [{{\"tool\": \"...\", \"args\": {{}}, \"reason\": \"...\"}}]}}. \
         Available tools: {}",
        tools_summary.join(", ")
    );

    for anomaly in &anomalies {
        let (inc, _) = state.ops.open_or_update_incident(anomaly).await;
        let escalate = anomaly.severity == IncidentSeverity::Critical;
        let default_actions = deterministic_plan_for_anomaly(&anomaly.kind, &anomaly.target);

        let user_prompt = json!({
            "incident": inc.incident_id,
            "kind": anomaly.kind,
            "severity": anomaly.severity,
            "target": anomaly.target,
            "summary": anomaly.summary,
            "cluster_epoch": snap.cluster_epoch,
            "nodes": snap.l1_hardware.nodes,
            "kdn_replicas": snap.l2_inference.kdn_replicas,
        })
        .to_string();

        // Phase 2 & 3: Diagnose + Plan
        let (model_used, runtime, root_cause, planned_actions) = match invoke_local_cluster_model(
            state,
            &system_prompt,
            &user_prompt,
            escalate,
        )
        .await
        {
            Some(res) => {
                let (rc, acts) = parse_model_diagnosis_plan(&res.content, default_actions);
                (res.model_used, res.runtime, rc, acts)
            }
            None => (
                "rule-engine-fallback".to_string(),
                "octos-opsloop/fallback".to_string(),
                format!("Automated triage (no live LLM responder available): {}", anomaly.summary),
                default_actions,
            ),
        };

        let _ = state
            .ops
            .append_incident_note(
                &inc.incident_id,
                "diagnose",
                format!("[{runtime}/{model_used}] {root_cause}"),
                Some(root_cause.clone()),
                Some(model_used.clone()),
                Some(IncidentStatus::Mitigating),
            )
            .await;

        let plan_summary = if planned_actions.is_empty() {
            "no actions planned".to_string()
        } else {
            planned_actions
                .iter()
                .map(|a| a.tool.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = state
            .ops
            .append_incident_note(
                &inc.incident_id,
                "plan",
                format!("Planned {} action(s): {}", planned_actions.len(), plan_summary),
                None,
                None,
                None,
            )
            .await;

        // Phase 4: Act / Propose
        let mut executed = Vec::new();
        let mut has_pending_approval = false;
        for action in &planned_actions {
            let tier = list_ops_tools()
                .into_iter()
                .find(|t| t.name == action.tool)
                .map(|t| t.tier);
            let should_execute = match tier {
                Some(OpsToolTier::Tier0ReadOnly) => true,
                Some(OpsToolTier::Tier1SelfHeal) => state.ops.config.auto_heal_tier1,
                Some(OpsToolTier::Tier2ApprovalRequired) => true, // Safely queues human approval ticket!
                None => false,
            };
            if should_execute {
                let res = execute_ops_tool(
                    state,
                    OpsToolCallRequest {
                        tool: action.tool.clone(),
                        args: action.args.clone(),
                        dry_run: false,
                        actor: Some(format!("{runtime}:{model_used}")),
                        approved_bypass: false,
                    },
                )
                .await;
                let phase = if res.status == "approval_required" {
                    has_pending_approval = true;
                    "propose"
                } else {
                    "act"
                };
                let _ = state
                    .ops
                    .append_incident_note(
                        &inc.incident_id,
                        phase,
                        format!("tool '{}' -> status={}", res.tool, res.status),
                        None,
                        None,
                        None,
                    )
                    .await;
                executed.push(res);
            }
        }

        // Phase 5: Verify (re-check live telemetry after actions)
        let post_snap = collect_telemetry_snapshot(state).await;
        let post_anomalies = detect_anomalies(&post_snap, state.ops.config.wired_warn_gb);
        let verified_cleared = !post_anomalies
            .iter()
            .any(|a| a.kind == anomaly.kind && a.target == anomaly.target);

        let verify_summary = if verified_cleared {
            format!("Verified: anomaly '{}' on '{}' cleared after actions", anomaly.kind, anomaly.target)
        } else {
            format!(
                "Verified: anomaly '{}' on '{}' still active (pending_approvals={})",
                anomaly.kind, anomaly.target, has_pending_approval
            )
        };
        let _ = state
            .ops
            .append_incident_note(&inc.incident_id, "verify", verify_summary, None, None, None)
            .await;

        // Phase 6: Postmortem
        let postmortem = format!(
            "Incident {} ({} on {}): diagnosed via {} ({}); executed {} tool(s); verified_cleared={}; pending_human_approval={}.",
            inc.incident_id,
            anomaly.kind,
            anomaly.target,
            runtime,
            model_used,
            executed.len(),
            verified_cleared,
            has_pending_approval,
        );
        let final_status = if verified_cleared && !has_pending_approval {
            Some(IncidentStatus::Resolved)
        } else {
            None
        };
        let _ = state
            .ops
            .append_incident_note(
                &inc.incident_id,
                "postmortem",
                postmortem.clone(),
                None,
                None,
                final_status,
            )
            .await;

        diagnoses.push(OpsDiagnosisCard {
            incident_id: inc.incident_id,
            severity: anomaly.severity,
            target: anomaly.target.clone(),
            model_used,
            runtime,
            root_cause,
            planned_actions,
            executed_actions: executed,
            verified_cleared,
            postmortem,
        });
    }

    let report = OpsLoopCycleReport {
        ts_ms: now_ms(),
        cluster_epoch: snap.cluster_epoch,
        anomalies_detected: anomalies.len(),
        diagnoses,
    };
    state.ops.publish_cycle_report(report.clone());
    report
}

/// Interactive natural-language AIOps orchestration (`POST /v1/ops/agent/chat`)
/// calling real `octos` CLI -> local cluster `Qwen4` (or escalating to `DeepSeek`) with Dry-Run preflight!
pub async fn handle_natural_language_ops(
    state: &AppState,
    req: OpsAgentRequest,
) -> OpsAgentResponse {
    let snap = collect_telemetry_snapshot(state).await;
    let tools_json = serde_json::to_string(&list_ops_tools()).unwrap_or_default();
    let system_prompt = format!(
        "You are the OminiX-API v2 octos AIOps operator assistant. \
         Translate the operator's request into a JSON object: \
         {{\"reply\": \"...\", \"actions\": [{{\"tool\": \"...\", \"args\": {{}}, \"reason\": \"...\"}}]}}. \
         Available typed Ops tools: {tools_json}"
    );
    let user_prompt = json!({
        "operator_request": req.prompt,
        "cluster_epoch": snap.cluster_epoch,
        "nodes": snap.l1_hardware.nodes,
        "pods": snap.l1_hardware.pods,
        "kdn_replicas": snap.l2_inference.kdn_replicas,
    })
    .to_string();

    let (model_used, runtime, reply, planned_actions) = match invoke_local_cluster_model(
        state,
        &system_prompt,
        &user_prompt,
        req.escalate,
    )
    .await
    {
        Some(res) => {
            let (txt, acts) = parse_model_diagnosis_plan(&res.content, Vec::new());
            (res.model_used, res.runtime, txt, acts)
        }
        None => (
            "rule-engine-fallback".to_string(),
            "octos-opsloop/fallback".to_string(),
            format!(
                "No live Qwen4/DeepSeek replica reachable right now; cluster_epoch={}, nodes={}, replicas={}.",
                snap.cluster_epoch,
                snap.l1_hardware.nodes.len(),
                snap.l2_inference.kdn_replicas.len()
            ),
            vec![PlannedOpsAction {
                tool: "cluster.topology".into(),
                args: json!({}),
                reason: "Inspect current cluster topology".into(),
            }],
        ),
    };

    let mut tool_results = Vec::new();
    if req.execute_plan || req.dry_run {
        for act in &planned_actions {
            let res = execute_ops_tool(
                state,
                OpsToolCallRequest {
                    tool: act.tool.clone(),
                    args: act.args.clone(),
                    dry_run: req.dry_run && !req.execute_plan,
                    actor: Some(format!("{runtime}:{model_used}")),
                    approved_bypass: false,
                },
            )
            .await;
            tool_results.push(res);
        }
    }

    OpsAgentResponse {
        ok: true,
        runtime,
        model_used,
        reply,
        planned_actions,
        tool_results,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    use salvo::prelude::*;
    use tokio::sync::{broadcast, mpsc, RwLock};

    use crate::backend::{BackendCapabilities, HttpOpenAiBackend, KdnRouter, ModelCatalog};
    use crate::cluster::node_agent::{HardwareFingerprint, MemoryTelemetry, NodeJoinPayload};
    use crate::cluster::ClusterTopologyRegistry;
    use crate::inference::InferenceRequest;
    use crate::ops::OpsEngine;
    use crate::server_config::ServerConfig;
    use crate::types::ResponseStore;

    #[tokio::test]
    async fn real_octos_cli_subprocess_drives_full_6phase_opsloop_and_mcp_bridge() {
        let Some(octos_bin) = discover_octos_binary() else {
            // Skip cleanly only on environments where `octos` is not installed.
            return;
        };

        // 1. Sanity-check real `octos --help` subprocess execution.
        let help_out = Command::new(&octos_bin)
            .arg("--help")
            .output()
            .await
            .expect("spawn octos --help");
        assert!(help_out.status.success());
        assert!(String::from_utf8_lossy(&help_out.stdout).contains("chat"));

        // 2. Spawn a local OpenAI SSE + JSON mock server representing local Qwen4 on ms004.
        #[handler]
        async fn mock_health(res: &mut Response) {
            res.render(Json(json!({
                "status": "ok",
                "engine": "qwen4-mlx",
                "model": "Qwen4-35B-A3B-oQ4e-mtp"
            })));
        }
        #[handler]
        async fn mock_models(res: &mut Response) {
            res.render(Json(json!({
                "object": "list",
                "data": [{
                    "id": "Qwen4-35B-A3B-oQ4e-mtp",
                    "object": "model",
                    "max_model_len": 131072
                }]
            })));
        }
        #[handler]
        async fn mock_chat(req: &mut Request, res: &mut Response) {
            let body: Value = req.parse_json().await.unwrap_or_else(|_| json!({}));
            let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
            let model = body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("Qwen4-35B-A3B-oQ4e-mtp");
            let plan = json!({
                "root_cause": "octos diagnosed ms004 wired memory at 183 GiB above 175 GiB threshold",
                "actions": [
                    {"tool": "node.inspect_hardware", "args": {"node_id": "ms004"}, "reason": "Inspect wired memory"},
                    {"tool": "node.drain_and_leave", "args": {"node_id": "ms004"}, "reason": "Queue Tier 2 approval"}
                ]
            })
            .to_string();

            if stream {
                res.headers_mut().insert(
                    salvo::http::header::CONTENT_TYPE,
                    "text/event-stream; charset=utf-8".parse().unwrap(),
                );
                let c1 = json!({
                    "id": "chatcmpl-octos-1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": plan}, "finish_reason": Value::Null}]
                });
                let c2 = json!({
                    "id": "chatcmpl-octos-1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 35, "total_tokens": 77}
                });
                let sse = format!("data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n");
                let _ = res.write_body(sse);
            } else {
                res.render(Json(json!({
                    "id": "chatcmpl-octos-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": plan}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 35, "total_tokens": 77}
                })));
            }
        }

        let llm_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let llm_router = Router::new()
            .push(Router::with_path("health").get(mock_health))
            .push(Router::with_path("v1/models").get(mock_models))
            .push(Router::with_path("v1/chat/completions").post(mock_chat));
        let llm_acc = TcpListener::new(format!("127.0.0.1:{llm_port}")).bind().await;
        let llm_task = tokio::spawn(async move {
            Server::new(llm_acc).serve(llm_router).await;
        });
        tokio::time::sleep(Duration::from_millis(20)).await;

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let kdn = Arc::new(KdnRouter::new());
        kdn.register_backend(Arc::new(HttpOpenAiBackend::new(
            "qwen4-ms004",
            "ms004",
            format!("http://127.0.0.1:{llm_port}"),
            None,
            vec!["Qwen4-35B-A3B-oQ4e-mtp".into()],
            false,
            BackendCapabilities::default(),
            client.clone(),
        )))
        .await;
        kdn.refresh_all_health_and_kv(None).await;

        let topo = Arc::new(ClusterTopologyRegistry::default());
        topo.join_node(NodeJoinPayload {
            node_id: "ms004".into(),
            agent_url: "http://127.0.0.1:18094".into(),
            worker_host: Some("127.0.0.1".into()),
            token: None,
            roles: vec!["qwen4".into()],
            dedicated_elastic: false,
            preference_penalty_gb: 0.0,
            port_range_start: 8030,
            port_range_end: 8060,
            soft_wired_gb: Some(185.0),
            hard_wired_gb: Some(200.0),
            hardware: HardwareFingerprint {
                arch: "mlx".into(),
                chip: "Apple M3 Ultra".into(),
                device_count: 1,
                total_mem_gb: 256.0,
                ..HardwareFingerprint::default()
            },
            memory: MemoryTelemetry {
                total_gb: 256.0,
                wired_gb: 183.0, // Triggers wired_memory_pressure!
                free_reclaimable_gb: 28.0,
                ..MemoryTelemetry::default()
            },
            disk_models: vec![],
            workers: vec![],
        })
        .await
        .unwrap();

        let octos_dir = tempfile::tempdir().unwrap();
        let ops_cfg = OpsLoopConfig {
            octos_bin: Some(octos_bin),
            octos_api_type: "openai".into(),
            octos_base_url: Some(format!("http://127.0.0.1:{llm_port}")),
            octos_max_iterations: 2,
            octos_timeout_secs: 20,
            octos_data_dir: octos_dir.path().to_string_lossy().to_string(),
            ..OpsLoopConfig::default()
        };

        let (inf_tx, _) = mpsc::channel::<InferenceRequest>(4);
        let (tr_tx, _) = mpsc::channel(1);
        let (pr_tx, _) = broadcast::channel(1);
        let (dl_tx, _) = mpsc::channel(1);
        let (dlp_tx, _) = broadcast::channel(1);
        let state = AppState {
            inference_tx: inf_tx,
            training_tx: tr_tx,
            progress_tx: pr_tx,
            cancel_flag: Default::default(),
            download_tx: dl_tx,
            download_progress_tx: dlp_tx,
            download_cancel_flags: Default::default(),
            server_config: Arc::new(ServerConfig::default()),
            sglang_router: None,
            ascend_cluster: None,
            ascend_config: None,
            ascend_tts_backend: None,
            response_store: Arc::new(RwLock::new(ResponseStore::default())),
            responses_upstream: None,
            active_responses: Arc::new(AtomicUsize::new(0)),
            oasp_runtime: Arc::new(crate::handlers::oasp::OaspRuntime::default()),
            cluster: None,
            model_catalog: Arc::new(ModelCatalog::new()),
            kdn_router: kdn,
            topology_registry: topo,
            ops: Arc::new(OpsEngine::new(ops_cfg)),
        };

        let api_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let api_acc = TcpListener::new(format!("127.0.0.1:{api_port}")).bind().await;
        let api_task = tokio::spawn(async move {
            Server::new(api_acc)
                .serve(crate::router::build_router(state))
                .await;
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        let base = format!("http://127.0.0.1:{api_port}");

        // 3. Trigger real `octos chat` subprocess execution via POST /v1/ops/agent/diagnose!
        let diag: Value = client
            .post(format!("{base}/v1/ops/agent/diagnose"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let report = &diag["report"];
        assert_eq!(report["anomalies_detected"], 1);
        let card = &report["diagnoses"][0];
        assert_eq!(card["runtime"], "octos-cli/openai");
        assert_eq!(card["model_used"], "Qwen4-35B-A3B-oQ4e-mtp");
        assert!(card["root_cause"].as_str().unwrap().contains("octos diagnosed ms004"));
        assert_eq!(card["verified_cleared"], false);
        assert!(card["postmortem"].as_str().unwrap().contains("octos-cli/openai"));

        // Verify all 6 lifecycle phases recorded in incident timeline!
        let inc_list: Value = client
            .get(format!("{base}/v1/ops/incidents"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let timeline = inc_list["incidents"][0]["timeline"].as_array().unwrap();
        let phases: Vec<&str> = timeline
            .iter()
            .filter_map(|e| e["phase"].as_str())
            .collect();
        assert!(phases.contains(&"detect"));
        assert!(phases.contains(&"diagnose"));
        assert!(phases.contains(&"plan"));
        assert!(phases.contains(&"act"));
        assert!(phases.contains(&"propose"));
        assert!(phases.contains(&"verify"));
        assert!(phases.contains(&"postmortem"));

        // 4. Exercise the Ops MCP JSON-RPC tool bridge (`POST /v1/ops/mcp`)!
        let mcp_init: Value = client
            .post(format!("{base}/v1/ops/mcp"))
            .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(mcp_init["result"]["serverInfo"]["name"], "ominix-ops-mcp");

        let mcp_list: Value = client
            .post(format!("{base}/v1/ops/mcp"))
            .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(mcp_list["result"]["tools"].as_array().unwrap().len() >= 13);

        let mcp_call_t0: Value = client
            .post(format!("{base}/v1/ops/mcp"))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "cluster.topology", "arguments": {}}
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(mcp_call_t0["result"]["isError"], false);
        assert_eq!(mcp_call_t0["result"]["structuredContent"]["status"], "executed");

        let mcp_call_t2: Value = client
            .post(format!("{base}/v1/ops/mcp"))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "cluster.switch_mode", "arguments": {"mode": "mode_b"}}
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            mcp_call_t2["result"]["structuredContent"]["status"],
            "approval_required"
        );

        api_task.abort();
        llm_task.abort();
    }
}

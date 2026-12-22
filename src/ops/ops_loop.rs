//! Built-in `octos`-driven Autonomous `OpsLoop` Scaffold (PRD §1.7.2).
//!
//! Runs the event-driven `Detect -> Diagnose -> Plan -> Act/Propose -> Verify -> Postmortem`
//! loop calling the cluster's own healthy models:
//! - Primary fast triage model: `Qwen4-35B-A3B` (default `Qwen4-35B-A3B-oQ4e-mtp`)
//! - Escalation root-cause model: `DeepSeek-V4.1-Flash` (default `DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`)
//! - Automatic model failover + deterministic rule fallback if all LLM nodes are down.
//! - Exposes typed tool contracts aligned with `octos-agent` & local OASP UDS.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::backend::{BackendChatResponse, KdnRouteRequest};
use crate::cluster::AcquireOptions;
use crate::state::AppState;

use super::telemetry::{collect_telemetry_snapshot, detect_anomalies, TelemetrySnapshot};
use super::tools::{
    execute_ops_tool, list_ops_tools, OpsToolCallRequest, OpsToolCallResult, OpsToolTier,
};
use super::{now_ms, IncidentSeverity, IncidentStatus};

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
    /// Optional path to an `octos` CLI binary if delegating deep runbooks externally.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub octos_bin: Option<String>,
    /// Optional OASP Unix Domain Socket path for local `octos` agent sessions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oasp_socket: Option<String>,
}

impl Default for OpsLoopConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            interval_secs: 30,
            primary_model: "Qwen4-35B-A3B-oQ4e-mtp".to_string(),
            escalation_model: "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp".to_string(),
            wired_warn_gb: 175.0,
            auto_heal_tier1: false,
            octos_bin: None,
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
        if let Ok(v) = std::env::var("OMINIX_OCTOS_BIN") {
            if !v.trim().is_empty() {
                cfg.octos_bin = Some(v.trim().to_string());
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
}

/// Output of one complete `Detect -> Diagnose -> Plan -> Act/Propose -> Verify` cycle.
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

/// Result of calling the local cluster model (Qwen4 -> DeepSeek failover) for Ops reasoning.
struct OpsModelResult {
    model_used: String,
    runtime: String,
    content: String,
}

/// Invoke the local cluster's own Qwen4 (fast routine) or DeepSeek (complex escalation)
/// via `ClusterScheduler` or `KdnRouter`, with automatic multi-model failover.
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

    // 1. Try ClusterScheduler (prefers already-ready replicas first to avoid triggering cold loads during outage triage).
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

    // 2. Try unified KdnRouter (e.g., Ascend 910B or direct MLX/SGLang upstreams).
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

/// Parse optional JSON plan `{ "root_cause": "...", "actions": [{"tool": ..., "args": ..., "reason": ...}] }`
/// returned by Qwen4 / DeepSeek, falling back cleanly to plain-text root-cause + rule recommendations.
fn parse_model_diagnosis_plan(
    raw: &str,
    fallback_actions: Vec<PlannedOpsAction>,
) -> (String, Vec<PlannedOpsAction>) {
    let trimmed = raw.trim();
    let json_candidate = trimmed
        .strip_prefix("```json")
        .and_then(|s| s.strip_suffix("```"))
        .or_else(|| trimmed.strip_prefix("```").and_then(|s| s.strip_suffix("```")))
        .unwrap_or(trimmed)
        .trim();

    if let Ok(val) = serde_json::from_str::<Value>(json_candidate) {
        let root_cause = val
            .get("root_cause")
            .or_else(|| val.get("reply"))
            .and_then(Value::as_str)
            .unwrap_or(trimmed)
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

    (trimmed.to_string(), fallback_actions)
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

/// Run one full `octos` `OpsLoop` cycle: Detect -> Diagnose (Qwen4/DeepSeek) -> Plan -> Act/Propose -> Verify.
pub async fn run_ops_loop_cycle_once(state: &AppState) -> OpsLoopCycleReport {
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
                root_cause.clone(),
                Some(root_cause.clone()),
                Some(model_used.clone()),
                Some(IncidentStatus::Mitigating),
            )
            .await;

        let mut executed = Vec::new();
        for action in &planned_actions {
            let tier = list_ops_tools()
                .into_iter()
                .find(|t| t.name == action.tool)
                .map(|t| t.tier);
            let should_execute = match tier {
                Some(OpsToolTier::Tier0ReadOnly) => true,
                Some(OpsToolTier::Tier1SelfHeal) => state.ops.config.auto_heal_tier1,
                Some(OpsToolTier::Tier2ApprovalRequired) => true, // Will queue human approval ticket safely!
                None => false,
            };
            if should_execute {
                let res = execute_ops_tool(
                    state,
                    OpsToolCallRequest {
                        tool: action.tool.clone(),
                        args: action.args.clone(),
                        dry_run: false,
                        actor: Some(format!("octos-opsloop:{model_used}")),
                        approved_bypass: false,
                    },
                )
                .await;
                let _ = state
                    .ops
                    .append_incident_note(
                        &inc.incident_id,
                        "act",
                        format!("tool '{}' -> status={}", res.tool, res.status),
                        None,
                        None,
                        None,
                    )
                    .await;
                executed.push(res);
            }
        }

        diagnoses.push(OpsDiagnosisCard {
            incident_id: inc.incident_id,
            severity: anomaly.severity,
            target: anomaly.target.clone(),
            model_used,
            runtime,
            root_cause,
            planned_actions,
            executed_actions: executed,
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
/// calling local cluster `Qwen4` (or escalating to `DeepSeek`) with Dry-Run preflight!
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
                    actor: Some(format!("octos-agent-chat:{model_used}")),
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

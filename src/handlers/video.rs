use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use base64::Engine;
use salvo::http::StatusCode;
use salvo::prelude::*;
use serde_json::{json, Value};

use crate::cluster::{AdmissionEventCallback, AdmissionStatus, ClusterScheduler};
use crate::error::render_error;
use crate::handlers::helpers::get_state;
use crate::handlers::oasp::types::{
    apply_schedule_headers, resolve_http_schedule, PriorityGate, ResolvedSchedule,
};

fn h3_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .expect("failed to build reqwest client for H3 upstream")
    })
}

/// Configurable timeout for `magi2-daemon` `/generate` HTTP calls (`MAGI2_GENERATE_TIMEOUT_SECS`,
/// default `2400s` = 40 minutes so native `720p 10s–15s` clips never hit an internal gateway timeout).
pub fn magi2_generate_timeout_secs() -> u64 {
    std::env::var("MAGI2_GENERATE_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|s| s.max(60))
        .unwrap_or(2400)
}

fn magi2_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(magi2_generate_timeout_secs()))
            .build()
            .expect("failed to build reqwest client for MAGI-2 upstream")
    })
}

fn h3_health_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_millis(1500))
            .build()
            .expect("failed to build reqwest health client for video upstream")
    })
}

/// Shared single-slot OASP priority queue for 4-Mac GPU video pipelines (`h3-daemon` and on-demand `magi2-daemon`).
/// Guarantees H3 and MAGI-2 never contend with each other on the 4-Mac GPUs, and strictly honors OASP priority.
fn h3_priority_gate() -> &'static Arc<PriorityGate> {
    static GATE: OnceLock<Arc<PriorityGate>> = OnceLock::new();
    GATE.get_or_init(|| PriorityGate::new(1))
}

static MAGI2_IDLE_GEN: AtomicU64 = AtomicU64::new(0);
static H3_IDLE_GEN: AtomicU64 = AtomicU64::new(0);

/// Return configured `H3_UPSTREAM_URL` (trimmed, no trailing slash), if set.
pub fn h3_upstream_url() -> Option<String> {
    std::env::var("H3_UPSTREAM_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

pub fn h3_launch_script() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("H3_LAUNCH_SCRIPT") {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("none") || trimmed == "0" {
            return None;
        }
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            return p.is_file().then_some(p);
        }
    }
    let default_p = PathBuf::from("/Users/Shared/h3-agy/launch4.sh");
    default_p.is_file().then_some(default_p)
}

/// Whether `h3-daemon` is managed on-demand (default `true` when `h3_launch_script()` exists,
/// freeing ~27 GB/Mac across `ms001..ms004` when idle so MAGI-2 and DS4F never OOM).
pub fn h3_on_demand_enabled() -> bool {
    let env_on = std::env::var("H3_ON_DEMAND")
        .ok()
        .map(|s| {
            let t = s.trim();
            !t.is_empty() && t != "0" && !t.eq_ignore_ascii_case("false")
        })
        .unwrap_or(true);
    env_on && h3_launch_script().is_some()
}

/// Idle unload delay in seconds after an on-demand H3 request completes (`0` = unload immediately).
fn h3_idle_shutdown_secs() -> u64 {
    std::env::var("H3_IDLE_SHUTDOWN_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

/// True when MiniMax-H3 on-demand serving is configured (`H3_UPSTREAM_URL` + launcher script).
pub fn h3_configured() -> bool {
    h3_upstream_url().is_some() && h3_on_demand_enabled()
}

/// Return configured `MAGI2_UPSTREAM_URL` (trimmed, no trailing slash), if set.
pub fn magi2_upstream_url() -> Option<String> {
    std::env::var("MAGI2_UPSTREAM_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

pub fn magi2_launch_script() -> Option<PathBuf> {
    std::env::var("MAGI2_LAUNCH_SCRIPT")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
}

fn magi2_encode_script() -> PathBuf {
    std::env::var("MAGI2_ENCODE_SCRIPT")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                "/Users/Shared/src/OminiX-MLX-monorepo/magi2-mlx/scripts/encode_qwen35_prompt.py",
            )
        })
}

fn magi2_qwen_python() -> String {
    std::env::var("MAGI2_QWEN_PYTHON")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "/Users/Shared/h3-agy/venv/bin/python".to_string())
}

fn magi2_qwen_dir() -> String {
    std::env::var("MAGI2_QWEN_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "/Users/Shared/models/Qwen3.5-27B-8bit".to_string())
}

fn magi2_dense_bits() -> String {
    std::env::var("MAGI2_DENSE_BITS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| s == "8" || s == "16")
        .unwrap_or_else(|| "8".to_string())
}

fn magi2_cache_gb() -> String {
    std::env::var("MAGI2_CACHE_GB")
        .ok()
        .and_then(|s| {
            let t = s.trim().to_string();
            (!t.is_empty()).then_some(t)
        })
        .unwrap_or_else(|| "3".to_string())
}

/// Wired-RAM ceiling (GiB per Mac) above which on-demand MAGI-2 automatically switches to
/// low-RAM `MAGI2_STREAM_MOE=1` (`~20 GB/Mac` instead of `~88 GB/Mac`) to guarantee zero OOM.
/// Calibrated so `125 GiB (DS4F full L1 KV) + 88 GiB (resident MAGI-2) = 213 GiB < 215 GiB`.
fn magi2_max_preboot_wired_gb() -> f64 {
    std::env::var("MAGI2_MAX_PREBOOT_WIRED_GB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(125.0)
}

/// Hard wired-RAM abort ceiling (GiB per Mac) above which MAGI-2 refuses to boot (`503`) rather
/// than risking macOS Jetsam / watchdog panic.
fn magi2_hard_abort_wired_gb() -> f64 {
    std::env::var("MAGI2_HARD_ABORT_WIRED_GB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(200.0)
}

/// Transport for 4-Mac `magi2-daemon` (`"tcp"` default to avoid macOS TB5 RDMA QP exhaustion when
/// co-hosted with both `dsv41-serve` and `h3-daemon`; set `MAGI2_TRANSPORT=jaccl` if running solo).
fn magi2_transport() -> String {
    std::env::var("MAGI2_TRANSPORT")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s == "tcp" || s == "jaccl")
        .unwrap_or_else(|| "tcp".to_string())
}

/// Idle unload delay in seconds after a MAGI-2 request completes (`0` = unload immediately to return
/// ~80 GB/Mac back to DS4F/H3/ASR/TTS with zero lingering footprint).
fn magi2_idle_shutdown_secs() -> u64 {
    std::env::var("MAGI2_IDLE_SHUTDOWN_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

/// True when `model` selects the on-demand 4-Mac MAGI-2 NVFP4 engine.
pub fn is_magi2_model(model: &str) -> bool {
    matches!(
        model.trim().to_ascii_lowercase().as_str(),
        "magi-2" | "magi2" | "magi-2-nvfp4" | "rba-magi-2-nvfp4" | "sand-magi-2"
    )
}

/// True when MAGI-2 on-demand serving is configured (`MAGI2_UPSTREAM_URL` + launcher script exist).
pub fn magi2_configured() -> bool {
    magi2_upstream_url().is_some() && magi2_launch_script().is_some()
}

/// Probe `magi2-daemon` `/health` with a short timeout, verifying `"service": "magi2-daemon"`.
pub async fn probe_magi2_health(base_url: &str) -> bool {
    let url = format!("{base_url}/health");
    let Ok(resp) = h3_health_client().get(&url).send().await else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(val) = resp.json::<Value>().await else {
        return false;
    };
    val.get("status").and_then(Value::as_str) == Some("ok")
        && val.get("service").and_then(Value::as_str) == Some("magi2-daemon")
        && val.get("ready").and_then(Value::as_bool).unwrap_or(true)
}

/// Force-kill any orphaned `launch4_magi2_daemon.sh` / `magi2-daemon` across all 4 Macs.
/// Guarantees two ~85 GB/Mac instances can NEVER overlap even after an HTTP disconnect or OOM kill.
async fn force_reap_magi2_cluster() {
    let script = r#"
pkill -9 -f "[l]aunch4_magi2_daemon.sh" 2>/dev/null || true
pkill -9 -x magi2-daemon 2>/dev/null || true
for h in ms002 ms003 ms004; do
  ssh -o BatchMode=yes -o ConnectTimeout=4 "$h" "pkill -9 -x magi2-daemon 2>/dev/null || true" >/dev/null 2>&1 &
done
wait 2>/dev/null || true
"#;
    let _ = tokio::process::Command::new("/bin/bash")
        .arg("-c")
        .arg(script)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await;
}

async fn shutdown_magi2_and_wait(base_url: &str) -> bool {
    let url = format!("{base_url}/shutdown");
    let _ = h3_health_client().post(&url).send().await;
    for _ in 0..24 {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if !probe_magi2_health(base_url).await {
            // Confirm no orphaned remote/local magi2-daemon remains before returning.
            tokio::time::sleep(Duration::from_millis(500)).await;
            force_reap_magi2_cluster().await;
            return true;
        }
    }
    tracing::warn!("MAGI-2 graceful /shutdown timed out -> force-reaping across ms001..ms004");
    force_reap_magi2_cluster().await;
    !probe_magi2_health(base_url).await
}

/// Cancellation-safe RAII guard for an active on-demand MAGI-2 request.
/// If the HTTP client disconnects or times out mid-generation (causing Tokio to cancel & drop
/// the handler future before Phase 4 runs), `Drop` removes the temp condition file and spawns
/// a detached background reap so an 85 GB/Mac `magi2-daemon` can NEVER leak into the next request.
struct Magi2LifecycleGuard {
    base_url: String,
    temp_cond: Option<PathBuf>,
    armed: bool,
}

impl Drop for Magi2LifecycleGuard {
    fn drop(&mut self) {
        if let Some(p) = self.temp_cond.take() {
            let _ = std::fs::remove_file(p);
        }
        if self.armed {
            let base = self.base_url.clone();
            tracing::warn!("MAGI-2 request dropped/cancelled mid-flight -> spawning detached 4-Mac reap");
            tokio::spawn(async move {
                let _ = shutdown_magi2_and_wait(&base).await;
            });
        }
    }
}

fn extract_port_from_url(base_url: &str) -> u16 {
    base_url
        .rsplit(':')
        .next()
        .and_then(|s| s.split('/').next())
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(8026)
}

fn extract_host_port_from_url(base_url: &str) -> Option<String> {
    let trimmed = base_url
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let host_port = trimmed.split('/').next().unwrap_or("").trim();
    if host_port.is_empty() {
        None
    } else {
        Some(host_port.to_string())
    }
}

async fn resolve_magi2_yield_state_addr(cluster: Option<&Arc<ClusterScheduler>>) -> Option<String> {
    if let Ok(raw) = std::env::var("MAGI2_YIELD_STATE_ADDR") {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("none") || trimmed == "0" {
            return None;
        }
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Some(c) = cluster {
        if let Some(addr) = c.primary_llm_state_addr().await {
            return Some(addr);
        }
    }
    std::env::var("RESPONSES_UPSTREAM_URL")
        .ok()
        .and_then(|u| extract_host_port_from_url(&u))
}

/// Force-kill any orphaned `h3-daemon` / `h3-agy/launch4.sh` across all 4 Macs.
async fn force_reap_h3_cluster() {
    let script = r#"
pkill -9 -f "h3-agy/[l]aunch4.sh" 2>/dev/null || true
pkill -9 -x h3-daemon 2>/dev/null || true
for h in ms002 ms003 ms004; do
  ssh -o BatchMode=yes -o ConnectTimeout=4 "$h" "pkill -9 -x h3-daemon 2>/dev/null || true" >/dev/null 2>&1 &
done
wait 2>/dev/null || true
"#;
    let _ = tokio::process::Command::new("/bin/bash")
        .arg("-c")
        .arg(script)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await;
}

/// Gracefully shut down 4-Mac `h3-daemon` (via `POST /generate` `{"prompt":"","shutdown":true}`)
/// and confirm all 4 ranks exit cleanly, falling back to force-reap if needed.
async fn shutdown_h3_and_wait(base_url: &str) -> bool {
    let url = format!("{base_url}/generate");
    let _ = h3_health_client()
        .post(&url)
        .json(&json!({"prompt": "", "shutdown": true}))
        .send()
        .await;
    for _ in 0..20 {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if !probe_h3_health(base_url).await {
            tokio::time::sleep(Duration::from_millis(400)).await;
            force_reap_h3_cluster().await;
            return true;
        }
    }
    tracing::warn!("H3 graceful shutdown timed out -> force-reaping across ms001..ms004");
    force_reap_h3_cluster().await;
    !probe_h3_health(base_url).await
}

struct H3LifecycleGuard {
    base_url: String,
    armed: bool,
}

impl Drop for H3LifecycleGuard {
    fn drop(&mut self) {
        if self.armed {
            let base = self.base_url.clone();
            tracing::warn!("H3 on-demand request dropped/cancelled mid-flight -> spawning detached 4-Mac reap");
            tokio::spawn(async move {
                let _ = shutdown_h3_and_wait(&base).await;
            });
        }
    }
}

async fn boot_h3_daemon(
    base_url: &str,
    launch_script: &Path,
    yield_state_addr: Option<&str>,
) -> Result<u64, (u16, String)> {
    let t0 = Instant::now();
    let http_port = extract_port_from_url(base_url);
    let log_dir = PathBuf::from("/Users/Shared/h3-agy/logs");
    let _ = std::fs::create_dir_all(&log_dir);
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("api_ondemand.log"))
        .map_err(|e| (500, format!("failed opening H3 launcher log: {e}")))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| (500, format!("failed cloning H3 launcher log handle: {e}")))?;

    tracing::info!(
        "Booting on-demand 4-Mac h3-daemon on :{} (yield_addr={:?})",
        http_port,
        yield_state_addr
    );

    let mut cmd = tokio::process::Command::new("/bin/bash");
    if let Some(addr) = yield_state_addr {
        cmd.env("H3_YIELD_STATE_ADDR", addr);
    }
    cmd.arg(launch_script)
        .arg("h3-daemon")
        .arg("--port")
        .arg(http_port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));

    let mut child = cmd
        .spawn()
        .map_err(|e| (500, format!("failed spawning H3 launcher: {e}")))?;

    for _ in 0..240 {
        if probe_h3_health(base_url).await {
            let boot_ms = t0.elapsed().as_millis() as u64;
            tracing::info!("On-demand h3-daemon READY in {} ms", boot_ms);
            return Ok(boot_ms);
        }
        if let Ok(Some(status)) = child.try_wait() {
            return Err((
                503,
                format!(
                    "H3 launcher exited prematurely ({status}); check /Users/Shared/h3-agy/logs/api_ondemand.log"
                ),
            ));
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    let _ = child.kill().await;
    Err((504, "timed out waiting for on-demand h3-daemon /health".to_string()))
}

/// Probe current wired memory (GiB) across `ms001..ms004` via `vm_stat` so MAGI-2 never boots
/// blindly into a macOS Jetsam / watchdog OOM condition.
async fn probe_cluster_max_wired_gb() -> Option<(f64, String)> {
    let script = r#"
awk_prog='/Pages wired down:/ {gsub(/\./,"",$4); printf "%.1f\n", $4*16384/1073741824}'
echo "ms001=$(vm_stat 2>/dev/null | awk "$awk_prog")" &
for h in ms002 ms003 ms004; do
  (
    w=$(ssh -o BatchMode=yes -o ConnectTimeout=3 "$h" "vm_stat 2>/dev/null | awk '$awk_prog'" 2>/dev/null)
    echo "$h=$w"
  ) &
done
wait
"#;
    let out = tokio::time::timeout(
        Duration::from_secs(6),
        tokio::process::Command::new("/bin/bash")
            .arg("-c")
            .arg(script)
            .stdin(Stdio::null())
            .output(),
    )
    .await
    .ok()?
    .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut max_w = 0.0f64;
    let mut parts = Vec::new();
    for line in text.lines() {
        if let Some((host, val)) = line.split_once('=') {
            if let Ok(w) = val.trim().parse::<f64>() {
                if w > max_w {
                    max_w = w;
                }
                parts.push(format!("{host}={w:.1}G"));
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some((max_w, parts.join(", ")))
    }
}

async fn boot_magi2_daemon(
    base_url: &str,
    launch_script: &Path,
    yield_state_addr: Option<&str>,
    stream_moe: bool,
) -> Result<u64, (u16, String)> {
    let t0 = Instant::now();
    let http_port = extract_port_from_url(base_url);
    let coord_port = 61500u16 + ((std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_millis())
        .unwrap_or(0)
        % 200) as u16);
    let log_dir = PathBuf::from("/Users/Shared/models/MAGI-2-NVFP4/logs");
    let _ = std::fs::create_dir_all(&log_dir);
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("api_ondemand.log"))
        .map_err(|e| (500, format!("failed opening MAGI-2 launcher log: {e}")))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| (500, format!("failed cloning MAGI-2 launcher log handle: {e}")))?;

    let dense_bits = magi2_dense_bits();
    let cache_gb = if stream_moe {
        "2".to_string()
    } else {
        magi2_cache_gb()
    };
    let transport = magi2_transport();
    let transport_flag = if transport == "jaccl" { "--jaccl" } else { "--tcp" };

    tracing::info!(
        "Booting on-demand 4-Mac magi2-daemon on :{} (transport={}, coord={}, dense_bits={}, cache_gb={}, stream_moe={}, yield_addr={:?})",
        http_port,
        transport,
        coord_port,
        dense_bits,
        cache_gb,
        stream_moe,
        yield_state_addr
    );

    let mut cmd = tokio::process::Command::new("/bin/bash");
    if let Some(addr) = yield_state_addr {
        cmd.env("MAGI2_YIELD_STATE_ADDR", addr);
    }
    cmd.arg(launch_script)
        .arg(transport_flag)
        .arg("--http-port")
        .arg(http_port.to_string())
        .arg("--coord-port")
        .arg(coord_port.to_string())
        .arg("--dense-bits")
        .arg(&dense_bits)
        .arg("--stream-moe")
        .arg(if stream_moe { "1" } else { "0" })
        .arg("--cache-gb")
        .arg(&cache_gb)
        .arg("--sage-attn")
        .arg("1")
        .arg("--sol-keep")
        .arg("auto")
        .arg("--teacache")
        .arg("0.15")
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));

    let mut child = cmd
        .spawn()
        .map_err(|e| (500, format!("failed spawning MAGI-2 launcher: {e}")))?;

    // Poll /health until all 4 Macs finish loading (~15-35s), aborting early if launcher exits.
    for _ in 0..240 {
        if probe_magi2_health(base_url).await {
            let boot_ms = t0.elapsed().as_millis() as u64;
            tracing::info!("On-demand magi2-daemon READY in {} ms", boot_ms);
            return Ok(boot_ms);
        }
        if let Ok(Some(status)) = child.try_wait() {
            return Err((
                503,
                format!(
                    "MAGI-2 launcher exited prematurely ({status}); check /Users/Shared/models/MAGI-2-NVFP4/logs/api_ondemand.log"
                ),
            ));
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    let _ = child.start_kill();
    Err((504, "timed out waiting 90s for on-demand magi2-daemon boot".to_string()))
}

async fn run_phase1_qwen_prompt_encode(
    prompt: &str,
    ref_groups: Option<&Value>,
    out_cond: &Path,
) -> Result<u64, (u16, String)> {
    let t0 = Instant::now();
    let script = magi2_encode_script();
    if !script.is_file() {
        return Err((
            500,
            format!("MAGI-2 prompt encoder script not found: {}", script.display()),
        ));
    }
    let python = magi2_qwen_python();
    let qwen_dir = magi2_qwen_dir();
    let mut cmd = tokio::process::Command::new(&python);
    cmd.env_remove("DYLD_LIBRARY_PATH")
        .arg(&script)
        .arg("--model-path")
        .arg(&qwen_dir)
        .arg("--prompt")
        .arg(prompt)
        .arg("--out")
        .arg(out_cond)
        .stdin(Stdio::null());
    if let Some(rg) = ref_groups {
        if rg.as_array().is_some_and(|a| !a.is_empty()) {
            let rg_str = serde_json::to_string(rg)
                .map_err(|e| (400, format!("invalid reference_groups JSON: {e}")))?;
            cmd.arg("--ref-groups").arg(rg_str);
        }
    }
    let out = cmd
        .output()
        .await
        .map_err(|e| (500, format!("failed running Qwen3.5-27B prompt encoder: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let msg = format!(
            "MAGI-2 prompt encoder failed ({}): {} {}",
            out.status,
            stdout.trim(),
            stderr.trim()
        );
        tracing::error!("{}", msg);
        return Err((502, msg));
    }
    Ok(t0.elapsed().as_millis() as u64)
}

/// Root directory where H3 video outputs are stored and served via `/v1/videos/files/{**path}`.
pub fn h3_output_root() -> PathBuf {
    std::env::var("H3_OUTPUT_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/Shared/h3-agy/out"))
}

/// Probe `h3-daemon` `/health` with a short timeout.
pub async fn probe_h3_health(base_url: &str) -> bool {
    let url = format!("{base_url}/health");
    let Ok(resp) = h3_health_client().get(&url).send().await else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(val) = resp.json::<Value>().await else {
        return false;
    };
    val.get("status").and_then(Value::as_str) == Some("ok")
}

fn compute_download_url(mp4_path: &str, root: &Path) -> Option<String> {
    let canon_root = std::fs::canonicalize(root).ok()?;
    let canon_file = std::fs::canonicalize(mp4_path).ok()?;
    let rel = canon_file.strip_prefix(&canon_root).ok()?;
    let rel_str = rel.to_str()?;
    Some(format!("/v1/videos/files/{rel_str}"))
}

fn resolve_safe_output_file(root: &Path, rel: &str) -> Result<PathBuf, (u16, String)> {
    let trimmed = rel.trim_start_matches('/');
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err((400, "invalid video file path".to_string()));
    }
    let rel_path = Path::new(trimmed);
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) => {}
            _ => return Err((400, "invalid video file path component".to_string())),
        }
    }
    let canon_root = std::fs::canonicalize(root)
        .map_err(|_| (404, "video output directory not found".to_string()))?;
    let candidate = canon_root.join(rel_path);
    let canon_file =
        std::fs::canonicalize(&candidate).map_err(|_| (404, "video file not found".to_string()))?;
    if !canon_file.starts_with(&canon_root) || !canon_file.is_file() {
        return Err((403, "access denied".to_string()));
    }
    let ext = canon_file
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(ext.as_str(), "mp4" | "wav" | "png" | "jpg" | "jpeg") {
        return Err((403, "unsupported file type".to_string()));
    }
    Ok(canon_file)
}

/// Priority-scheduled upstream JSON call to `h3-daemon` (`POST /generate`), shared by HTTP and OASP WS.
/// Enforces:
/// 1. Strict OASP priority queue ordering across concurrent video callers.
/// 2. GPU contention deferral behind active `dsv41-serve` traffic for `batch`/`background`/`priority < 110`.
/// Returns `(response_json, queue_wait_ms, contention_deferred_ms)`.
pub async fn call_h3_generate_scheduled(
    cluster: Option<&Arc<ClusterScheduler>>,
    payload: &Value,
    sched: &ResolvedSchedule,
    on_contention: Option<&AdmissionEventCallback>,
) -> Result<(Value, u64, u64), (u16, String)> {
    let Some(base_url) = h3_upstream_url() else {
        return Err((
            503,
            "H3_UPSTREAM_URL is not configured on this gateway".to_string(),
        ));
    };
    let mut obj = payload
        .as_object()
        .cloned()
        .ok_or_else(|| (400, "request payload must be a JSON object".to_string()))?;

    let prompt_ok = obj
        .get("prompt")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    if !prompt_ok {
        return Err((400, "field 'prompt' is required".to_string()));
    }

    let want_b64 = obj
        .remove("response_format")
        .and_then(|v| v.as_str().map(|s| s.eq_ignore_ascii_case("b64_json")))
        .unwrap_or(false);
    // Remove gateway-only routing / schedule fields before forwarding to h3-daemon.
    let requested_model = obj
        .remove("model")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "minimax-h3".to_string());
    obj.remove("schedule");
    obj.remove("x_ominix_schedule");
    // Cooperative step-level GPU yield in h3-daemon for preemptible/batch video requests.
    let default_yield_on_llm = sched.preemptible || sched.priority < 110;
    obj.entry("yield_on_llm".to_string())
        .or_insert_with(|| json!(default_yield_on_llm));

    // 1. Acquire single-GPU H3 slot in strict OASP priority order
    let (_permit, queue_wait_ms) = h3_priority_gate().acquire(sched.priority).await;
    let my_gen = H3_IDLE_GEN.fetch_add(1, Ordering::SeqCst) + 1;

    // 2. Yield to higher-priority active primary LLM (dsv41-serve) when batch/background/low-priority
    let contention_deferred_ms = if let Some(c) = cluster {
        c.maybe_defer_video_for_contention(
            &requested_model,
            "ms001",
            &sched.class,
            sched.priority,
            on_contention,
        )
        .await
    } else {
        0
    };
    if let Some(cb) = on_contention {
        cb(AdmissionStatus::ReplicaSelected {
            model_id: requested_model.clone(),
            replica_id: "h3-daemon".to_string(),
            node_id: "ms001".to_string(),
            base_url: base_url.clone(),
            prefix_affinity_hit: false,
        });
    }

    // 2b. On-demand 4-Mac h3-daemon boot (frees ~27 GB/Mac when idle so MAGI-2 & DS4F never OOM!)
    let on_demand = h3_on_demand_enabled();
    let mut guard = H3LifecycleGuard {
        base_url: base_url.clone(),
        armed: false,
    };
    let mut boot_ms = 0u64;
    if on_demand {
        if let Some(m2_url) = magi2_upstream_url() {
            if probe_magi2_health(&m2_url).await {
                tracing::info!("Unloading idle magi2-daemon before booting on-demand h3-daemon");
                let _ = shutdown_magi2_and_wait(&m2_url).await;
            }
        }
        if !probe_h3_health(&base_url).await {
            if let Some(c) = cluster {
                let evicted = c.run_maintenance_sweep(true).await;
                if !evicted.is_empty() {
                    tracing::info!(?evicted, "Evicted idle elastic replicas before booting on-demand h3-daemon");
                }
            }
            force_reap_h3_cluster().await;
            let launch_script = h3_launch_script().ok_or_else(|| {
                (503, "H3_LAUNCH_SCRIPT is not configured or missing".to_string())
            })?;
            let yield_state_addr = resolve_magi2_yield_state_addr(cluster).await;
            guard.armed = true;
            match boot_h3_daemon(&base_url, &launch_script, yield_state_addr.as_deref()).await {
                Ok(ms) => boot_ms = ms,
                Err(e) => {
                    let _ = shutdown_h3_and_wait(&base_url).await;
                    guard.armed = false;
                    return Err(e);
                }
            }
        } else {
            guard.armed = true;
        }
    }

    let out_root = h3_output_root();
    let has_out_dir = obj
        .get("out_dir")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    if !has_out_dir {
        let run_dir = out_root.join(format!("api_{}", uuid::Uuid::new_v4().simple()));
        if let Err(e) = std::fs::create_dir_all(&run_dir) {
            if on_demand && h3_idle_shutdown_secs() == 0 {
                let _ = shutdown_h3_and_wait(&base_url).await;
                guard.armed = false;
            }
            return Err((500, format!("failed creating H3 output directory: {e}")));
        }
        obj.insert("out_dir".to_string(), json!(run_dir.to_string_lossy()));
    }

    let url = format!("{base_url}/generate");
    let gen_res: Result<Value, (u16, String)> = async {
        let up_resp = h3_client()
            .post(&url)
            .json(&Value::Object(obj))
            .send()
            .await
            .map_err(|e| (503, format!("H3 upstream unavailable: {e}")))?;

        let code = up_resp.status().as_u16();
        let text = up_resp
            .text()
            .await
            .map_err(|e| (502, format!("failed reading H3 upstream response: {e}")))?;
        let val: Value =
            serde_json::from_str(&text).unwrap_or_else(|_| json!({ "ok": false, "error": text }));

        if !(200..300).contains(&code) {
            let msg = val
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or(&text)
                .to_string();
            return Err((code, msg));
        }
        if val.get("ok").and_then(Value::as_bool) == Some(false) {
            let msg = val
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("H3 generation failed")
                .to_string();
            return Err((502, msg));
        }
        Ok(val)
    }
    .await;

    let idle_secs = h3_idle_shutdown_secs();
    let unloaded = if on_demand {
        if idle_secs == 0 || gen_res.is_err() {
            let ok = shutdown_h3_and_wait(&base_url).await;
            guard.armed = false;
            ok
        } else {
            guard.armed = false;
            let base_bg = base_url.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(idle_secs)).await;
                if H3_IDLE_GEN.load(Ordering::SeqCst) == my_gen {
                    tracing::info!("H3 idle for {}s -> unloading h3-daemon", idle_secs);
                    let _ = shutdown_h3_and_wait(&base_bg).await;
                }
            });
            false
        }
    } else {
        false
    };

    let mut val = gen_res?;

    if let Some(map) = val.as_object_mut() {
        map.entry("model".to_string())
            .or_insert_with(|| json!(requested_model));
        map.insert(
            "lifecycle".to_string(),
            json!({
                "mode": if on_demand { "on_demand" } else { "resident" },
                "boot_ms": boot_ms,
                "unloaded": unloaded,
                "idle_shutdown_secs": idle_secs,
            }),
        );
        map.insert(
            "oasp_schedule".to_string(),
            json!({
                "class": sched.class,
                "priority": sched.priority,
                "preemptible": sched.preemptible,
                "clamped": sched.clamped,
                "source": sched.source,
                "queue_wait_ms": queue_wait_ms,
                "contention_deferred_ms": contention_deferred_ms,
            }),
        );
        if let Some(mp4_path) = map.get("mp4_path").and_then(Value::as_str).map(str::to_string) {
            if let Some(dl) = compute_download_url(&mp4_path, &out_root) {
                map.insert("download_url".to_string(), json!(dl));
            }
            if want_b64 {
                match tokio::fs::read(&mp4_path).await {
                    Ok(bytes) => {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                        map.insert("b64_mp4".to_string(), json!(b64));
                    }
                    Err(e) => {
                        tracing::warn!("Failed reading generated H3 MP4 for b64_json: {}", e);
                    }
                }
            }
        }
    }

    Ok((val, queue_wait_ms, contention_deferred_ms))
}

/// Unified priority-scheduled video generation dispatcher (MiniMax-H3 resident vs MAGI-2 on-demand).
pub async fn call_video_generate_scheduled(
    cluster: Option<&Arc<ClusterScheduler>>,
    payload: &Value,
    sched: &ResolvedSchedule,
    on_contention: Option<&AdmissionEventCallback>,
) -> Result<(Value, u64, u64), (u16, String)> {
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("minimax-h3");
    if is_magi2_model(model) {
        call_magi2_generate_scheduled(cluster, payload, sched, on_contention).await
    } else {
        call_h3_generate_scheduled(cluster, payload, sched, on_contention).await
    }
}

/// Guard against legacy clients (e.g. from the old 12.5fps era) that omit `fps` while explicitly
/// sending `interp_fps: 2`: when native `fps >= 24.0`, clamp `interp_fps` back to `1` unless the
/// caller explicitly sets `force_interp: true` (avoiding unintended `25 -> 50fps` `VTFrameProcessor`
/// optical-flow jitter and 2x post-processing overhead).
fn normalize_magi2_interp_fps(obj: &mut serde_json::Map<String, Value>) {
    let force_interp = obj
        .remove("force_interp")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let fps = obj.get("fps").and_then(Value::as_f64).unwrap_or(25.0);
    let interp = obj.get("interp_fps").and_then(Value::as_u64).unwrap_or(1);
    if fps >= 24.0 && interp > 1 && !force_interp {
        tracing::info!(
            "MAGI-2: clamping legacy interp_fps={} -> 1 for native {}fps (pass force_interp=true to allow {}fps optical-flow interpolation)",
            interp,
            fps,
            fps * (interp as f64)
        );
        obj.insert("interp_fps".to_string(), json!(1));
    }
}

/// Zero-overlap on-demand 4-Mac MAGI-2 NVFP4 generation pipeline (Plan B):
/// 1. Acquires shared video OASP priority gate + defers behind active DS4F LLM slots.
/// 2. Phase 1: If `prompt` needs encoding (no `cond_path`), ensures `magi2-daemon` is unloaded so
///    `Qwen3.5-27B-8bit` (28 GB) and 482B DiT (~80 GB/Mac) NEVER overlap on `ms001`, encodes to a
///    temp safetensors file, and exits Python immediately to release all 28 GB.
/// 3. Phase 2: On-demand boots `magi2-daemon` across `ms001..ms004` (`--dense-bits 8 --cache-gb 4`, ~14s).
/// 4. Phase 3: Forwards `POST /generate` with `cond_path` + output inside `h3_output_root()/magi2_<uuid>/`.
/// 5. Phase 4: Unloads `magi2-daemon` immediately (when `MAGI2_IDLE_SHUTDOWN_SECS=0`, default) or after
///    idle timer so all ~80 GB/Mac returns to DS4F / H3 / ASR / TTS cleanly.
pub async fn call_magi2_generate_scheduled(
    cluster: Option<&Arc<ClusterScheduler>>,
    payload: &Value,
    sched: &ResolvedSchedule,
    on_contention: Option<&AdmissionEventCallback>,
) -> Result<(Value, u64, u64), (u16, String)> {
    let Some(base_url) = magi2_upstream_url() else {
        return Err((
            503,
            "MAGI2_UPSTREAM_URL is not configured on this gateway".to_string(),
        ));
    };
    let Some(launch_script) = magi2_launch_script() else {
        return Err((
            503,
            "MAGI2_LAUNCH_SCRIPT is not configured or missing".to_string(),
        ));
    };
    let mut obj = payload
        .as_object()
        .cloned()
        .ok_or_else(|| (400, "request payload must be a JSON object".to_string()))?;

    let has_cond = obj
        .get("cond_path")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let prompt_str = obj
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if !has_cond && prompt_str.is_empty() {
        return Err((400, "field 'prompt' or 'cond_path' is required".to_string()));
    }

    let want_b64 = obj
        .remove("response_format")
        .and_then(|v| v.as_str().map(|s| s.eq_ignore_ascii_case("b64_json")))
        .unwrap_or(false);
    let requested_model = obj
        .remove("model")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "magi-2".to_string());
    obj.remove("schedule");
    obj.remove("x_ominix_schedule");

    // Accept OpenAI/H3-style `duration` alias for MAGI-2's `seconds`.
    if !obj.contains_key("seconds") {
        if let Some(dur) = obj.remove("duration") {
            obj.insert("seconds".to_string(), dur);
        }
    }
    // Apply jitter-free high-quality defaults if caller omitted them:
    // native 25.0 fps + interp_fps=1 (no VTFrameProcessor 12.5Hz optical-flow jitter),
    // accelerated by Sol-Sage2 + TeaCache + Dual-ANE SPAN-2x (0% GPU, ~2s).
    obj.entry("resolution".to_string()).or_insert_with(|| json!("540p"));
    obj.entry("fps".to_string()).or_insert_with(|| json!(25.0));
    obj.entry("teacache".to_string()).or_insert_with(|| json!(0.15));
    obj.entry("sol_keep".to_string()).or_insert_with(|| json!("auto"));
    obj.entry("upscale_ane".to_string()).or_insert_with(|| json!(true));
    obj.entry("interp_fps".to_string()).or_insert_with(|| json!(1));
    normalize_magi2_interp_fps(&mut obj);
    // Default batch/background video jobs cooperatively yield between DiT steps when primary LLM is busy;
    // explicit interactive/agent priority callers bypass step-level yield unless they opt in.
    let default_yield_on_llm = sched.preemptible || sched.priority < 110;
    obj.entry("yield_on_llm".to_string())
        .or_insert_with(|| json!(default_yield_on_llm));

    // 1. Acquire shared single-GPU video slot in strict OASP priority order
    let (_permit, queue_wait_ms) = h3_priority_gate().acquire(sched.priority).await;
    let my_gen = MAGI2_IDLE_GEN.fetch_add(1, Ordering::SeqCst) + 1;

    // 2. Yield to active primary LLM (dsv41-serve) for batch/background/low-priority requests
    let contention_deferred_ms = if let Some(c) = cluster {
        c.maybe_defer_video_for_contention(
            &requested_model,
            "ms001",
            &sched.class,
            sched.priority,
            on_contention,
        )
        .await
    } else {
        0
    };
    if let Some(cb) = on_contention {
        cb(AdmissionStatus::ReplicaSelected {
            model_id: requested_model.clone(),
            replica_id: "magi2-daemon".to_string(),
            node_id: "ms001".to_string(),
            base_url: base_url.clone(),
            prefix_affinity_hit: false,
        });
    }

    // 3. Phase 1: Zero-overlap Qwen3.5-27B-8bit prompt encoding BEFORE DiT loads.
    // Arm cancellation-safe RAII guard immediately so client disconnects NEVER leak an 85 GB/Mac daemon.
    let mut guard = Magi2LifecycleGuard {
        base_url: base_url.clone(),
        temp_cond: None,
        armed: false,
    };
    let mut encode_ms = 0u64;
    if !has_cond {
        if probe_magi2_health(&base_url).await {
            tracing::info!("Unloading warm magi2-daemon before 27B prompt encoding to avoid ms001 RAM overlap");
            let _ = shutdown_magi2_and_wait(&base_url).await;
        } else {
            // Reap any orphaned zombie magi2-daemon (e.g. hung single-threaded HTTP loop) BEFORE 27B load!
            force_reap_magi2_cluster().await;
        }
        let cond_file = PathBuf::from(format!(
            "/tmp/magi2_api_cond_{}.safetensors",
            uuid::Uuid::new_v4().simple()
        ));
        let ref_groups = obj.get("reference_groups").cloned();
        encode_ms = run_phase1_qwen_prompt_encode(&prompt_str, ref_groups.as_ref(), &cond_file).await?;
        obj.insert(
            "cond_path".to_string(),
            json!(cond_file.to_string_lossy().to_string()),
        );
        guard.temp_cond = Some(cond_file);
    }

    // 4. Phase 2: Boot on-demand 4-Mac magi2-daemon if not already healthy
    let yield_state_addr = resolve_magi2_yield_state_addr(cluster).await;
    let boot_ms = if !probe_magi2_health(&base_url).await {
        // Mutual exclusion: unload idle h3-daemon (~27 GB/Mac) before booting MAGI-2!
        if h3_on_demand_enabled() {
            if let Some(h3_url) = h3_upstream_url() {
                if probe_h3_health(&h3_url).await {
                    tracing::info!("Unloading idle h3-daemon (~27 GB/Mac) before booting 4-Mac magi2-daemon");
                    let _ = shutdown_h3_and_wait(&h3_url).await;
                }
            }
        }
        // Proactively evict idle unpinned elastic workers (e.g. idle Qwen4-35B holding ~34 GiB on ms004)
        // before loading ~74 GiB/Mac of MAGI-2 weights across ms001–ms004 so no node hits VM swap on Step 1.
        if let Some(c) = cluster {
            let evicted = c.run_maintenance_sweep(true).await;
            if !evicted.is_empty() {
                tracing::info!(
                    ?evicted,
                    "Evicted idle elastic replicas before booting 4-Mac magi2-daemon"
                );
            }
        }
        // Hard 4-Mac wired-RAM admission guardrail: prevent OOM / Jetsam / watchdog panic!
        let mut use_stream_moe = std::env::var("MAGI2_STREAM_MOE")
            .ok()
            .map(|s| s.trim() == "1" || s.trim().eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if let Some((max_wired_gb, summary)) = probe_cluster_max_wired_gb().await {
            let hard_abort = magi2_hard_abort_wired_gb();
            let max_resident = magi2_max_preboot_wired_gb();
            tracing::info!(
                "MAGI-2 pre-boot 4-Mac wired RAM check: max={:.1} GiB ({}) [resident_limit={:.1}G, abort={:.1}G]",
                max_wired_gb,
                summary,
                max_resident,
                hard_abort
            );
            if max_wired_gb > hard_abort {
                return Err((
                    503,
                    format!(
                        "Cluster memory guardrail refused MAGI-2 boot to prevent OOM (max wired {max_wired_gb:.1} GiB > {hard_abort:.1} GiB limit: {summary})"
                    ),
                ));
            }
            if !use_stream_moe && max_wired_gb > max_resident {
                tracing::warn!(
                    "Cluster max wired {:.1} GiB > {:.1} GiB resident threshold ({}) -> auto-enabling low-RAM MAGI2_STREAM_MOE=1 (~20 GB/Mac)",
                    max_wired_gb,
                    max_resident,
                    summary
                );
                use_stream_moe = true;
            }
        }
        guard.armed = true;
        match boot_magi2_daemon(
            &base_url,
            &launch_script,
            yield_state_addr.as_deref(),
            use_stream_moe,
        )
        .await
        {
            Ok(ms) => ms,
            Err(e) => {
                let _ = shutdown_magi2_and_wait(&base_url).await;
                guard.armed = false;
                return Err(e);
            }
        }
    } else {
        guard.armed = true;
        0
    };

    // 5. Phase 3: Prepare safe output path inside shared video output root and invoke /generate
    let out_root = h3_output_root();
    if !obj
        .get("out_mp4")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        let run_dir = out_root.join(format!("magi2_{}", uuid::Uuid::new_v4().simple()));
        if let Err(e) = std::fs::create_dir_all(&run_dir) {
            if magi2_idle_shutdown_secs() == 0 {
                let _ = shutdown_magi2_and_wait(&base_url).await;
                guard.armed = false;
            }
            return Err((500, format!("failed creating MAGI-2 output directory: {e}")));
        }
        obj.insert(
            "out_mp4".to_string(),
            json!(run_dir.join("output.mp4").to_string_lossy()),
        );
    }

    let url = format!("{base_url}/generate");
    let gen_res: Result<Value, (u16, String)> = async {
        let up_resp = magi2_client()
            .post(&url)
            .json(&Value::Object(obj))
            .send()
            .await
            .map_err(|e| (503, format!("MAGI-2 upstream unavailable: {e}")))?;

        let code = up_resp.status().as_u16();
        let text = up_resp
            .text()
            .await
            .map_err(|e| (502, format!("failed reading MAGI-2 upstream response: {e}")))?;
        let val: Value =
            serde_json::from_str(&text).unwrap_or_else(|_| json!({ "ok": false, "error": text }));

        if !(200..300).contains(&code) {
            let msg = val
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or(&text)
                .to_string();
            return Err((code, msg));
        }
        if val.get("ok").and_then(Value::as_bool) == Some(false) {
            let msg = val
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("MAGI-2 generation failed")
                .to_string();
            return Err((502, msg));
        }
        Ok(val)
    }
    .await;

    if let Some(p) = guard.temp_cond.take() {
        let _ = std::fs::remove_file(p);
    }

    // 6. Phase 4: Immediately release ~80 GB/Mac (or arm idle shutdown timer)
    let idle_secs = magi2_idle_shutdown_secs();
    let unloaded = if idle_secs == 0 || gen_res.is_err() {
        let ok = shutdown_magi2_and_wait(&base_url).await;
        guard.armed = false;
        ok
    } else {
        guard.armed = false;
        let base_bg = base_url.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(idle_secs)).await;
            if MAGI2_IDLE_GEN.load(Ordering::SeqCst) == my_gen {
                tracing::info!("MAGI-2 idle for {}s -> unloading magi2-daemon", idle_secs);
                let _ = shutdown_magi2_and_wait(&base_bg).await;
            }
        });
        false
    };

    let mut val = gen_res?;
    if let Some(map) = val.as_object_mut() {
        map.insert("model".to_string(), json!(requested_model));
        map.insert(
            "lifecycle".to_string(),
            json!({
                "mode": "on_demand",
                "encode_ms": encode_ms,
                "boot_ms": boot_ms,
                "unloaded": unloaded,
                "idle_shutdown_secs": idle_secs,
            }),
        );
        map.insert(
            "oasp_schedule".to_string(),
            json!({
                "class": sched.class,
                "priority": sched.priority,
                "preemptible": sched.preemptible,
                "clamped": sched.clamped,
                "source": sched.source,
                "queue_wait_ms": queue_wait_ms,
                "contention_deferred_ms": contention_deferred_ms,
            }),
        );
        if let Some(mp4_path) = map.get("mp4_path").and_then(Value::as_str).map(str::to_string) {
            if let Some(dl) = compute_download_url(&mp4_path, &out_root) {
                map.insert("download_url".to_string(), json!(dl));
            }
            if want_b64 {
                match tokio::fs::read(&mp4_path).await {
                    Ok(bytes) => {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                        map.insert("b64_mp4".to_string(), json!(b64));
                    }
                    Err(e) => {
                        tracing::warn!("Failed reading generated MAGI-2 MP4 for b64_json: {}", e);
                    }
                }
            }
        }
    }

    Ok((val, queue_wait_ms, contention_deferred_ms))
}

/// POST /v1/videos/generations (and POST /videos/generations)
#[handler]
pub async fn videos_generations(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let cluster = get_state(depot).ok().and_then(|s| s.cluster.clone());
    let raw = req
        .payload_with_max_size(32 * 1024 * 1024)
        .await
        .map_err(|e| {
            tracing::error!("Failed reading video generation request body: {}", e);
            StatusError::bad_request()
        })?;
    let mut payload: Value = serde_json::from_slice(raw).map_err(|e| {
        tracing::error!("Failed parsing video generation request JSON: {}", e);
        StatusError::bad_request()
    })?;
    if payload.get("async").and_then(Value::as_bool) == Some(true) {
        if let Some(obj) = payload.as_object_mut() {
            obj.remove("async");
        }
        return crate::handlers::oasp::submit_video_job_http(req, depot, res, payload).await;
    }
    let sched = resolve_http_schedule(req, Some(&payload), "video");
    match call_video_generate_scheduled(cluster.as_ref(), &payload, &sched, None).await {
        Ok((val, queue_wait_ms, contention_deferred_ms)) => {
            apply_schedule_headers(res, &sched, queue_wait_ms, Some(contention_deferred_ms));
            res.render(Json(val));
        }
        Err((code, msg)) => {
            tracing::error!("POST /v1/videos/generations failed (status={}): {}", code, msg);
            apply_schedule_headers(res, &sched, 0, Some(0));
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
            render_error(res, status, &msg, "video_generation_error");
        }
    }
    Ok(())
}

/// GET /v1/videos/files/{**path} (and GET /videos/files/{**path})
#[handler]
pub async fn videos_file_content(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    let rel = req.param::<String>("path").unwrap_or_default();
    let root = h3_output_root();
    match resolve_safe_output_file(&root, &rel) {
        Ok(path) => match tokio::fs::read(&path).await {
            Ok(data) => {
                let ct = match path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .as_deref()
                {
                    Some("mp4") => "video/mp4",
                    Some("wav") => "audio/wav",
                    Some("png") => "image/png",
                    Some("jpg") | Some("jpeg") => "image/jpeg",
                    _ => "application/octet-stream",
                };
                if let Ok(hv) = ct.parse() {
                    res.headers_mut()
                        .insert(salvo::http::header::CONTENT_TYPE, hv);
                }
                let _ = res.write_body(data);
            }
            Err(e) => {
                render_error(
                    res,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    &format!("failed reading video file: {e}"),
                    "io_error",
                );
            }
        },
        Err((code, msg)) => {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST);
            render_error(res, status, &msg, "invalid_request_error");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_path_traversal_components() {
        let root = std::env::temp_dir();
        assert!(resolve_safe_output_file(&root, "../etc/passwd").is_err());
        assert!(resolve_safe_output_file(&root, "foo/../../bar.mp4").is_err());
        assert!(resolve_safe_output_file(&root, "").is_err());
    }

    #[test]
    fn magi2_model_routing_and_port_parsing() {
        assert!(is_magi2_model("magi-2"));
        assert!(is_magi2_model("MAGI-2"));
        assert!(is_magi2_model("magi2"));
        assert!(is_magi2_model("magi-2-nvfp4"));
        assert!(!is_magi2_model("minimax-h3"));
        assert!(!is_magi2_model("h3"));
        assert_eq!(extract_port_from_url("http://127.0.0.1:8026"), 8026);
        assert_eq!(extract_port_from_url("http://127.0.0.1:9001/"), 9001);
        assert_eq!(
            extract_host_port_from_url("http://127.0.0.1:8013/v1"),
            Some("127.0.0.1:8013".to_string())
        );
    }

    #[test]
    fn normalize_magi2_interp_fps_clamps_legacy_2x_on_native_25fps() {
        // 1. Legacy client sends interp_fps=2 with default native fps=25.0 -> clamped to 1
        let mut legacy = serde_json::Map::new();
        legacy.insert("fps".into(), json!(25.0));
        legacy.insert("interp_fps".into(), json!(2));
        normalize_magi2_interp_fps(&mut legacy);
        assert_eq!(legacy["interp_fps"], json!(1));

        // 2. Explicit 12.5fps + interp_fps=2 -> preserved (12.5 -> 25fps)
        let mut half_rate = serde_json::Map::new();
        half_rate.insert("fps".into(), json!(12.5));
        half_rate.insert("interp_fps".into(), json!(2));
        normalize_magi2_interp_fps(&mut half_rate);
        assert_eq!(half_rate["interp_fps"], json!(2));

        // 3. Explicit force_interp=true on 25fps -> preserved as 2 and force_interp stripped
        let mut forced = serde_json::Map::new();
        forced.insert("fps".into(), json!(25.0));
        forced.insert("interp_fps".into(), json!(2));
        forced.insert("force_interp".into(), json!(true));
        normalize_magi2_interp_fps(&mut forced);
        assert_eq!(forced["interp_fps"], json!(2));
        assert!(!forced.contains_key("force_interp"));
    }
}

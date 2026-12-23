//! Per-node worker manager (`ominix-node`) protocol, macOS `vm_stat` telemetry,
//! Salvo HTTP server router, and control-plane HTTP client (ADR 0005 Phase 1).
//!
//! This module is intentionally self-contained (zero `crate::` references outside
//! external crates) so it compiles cleanly in both `ominix-api` and the standalone
//! lightweight `ominix-node` binary without pulling in MLX/Metal libraries.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::TcpListener as StdTcpListener;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE};
use salvo::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::{oneshot, Mutex};

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const DEFAULT_PAGE_SIZE_BYTES: u64 = 16_384;

static WORKER_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

#[cfg(unix)]
const SIGTERM: i32 = 15;

// ============================================================================
// Wire Protocol Types
// ============================================================================

/// Parsed host unified-memory telemetry (macOS `vm_stat` + `sysctl hw.memsize`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryTelemetry {
    pub total_gb: f64,
    pub wired_gb: f64,
    pub active_gb: f64,
    pub inactive_gb: f64,
    pub free_gb: f64,
    pub speculative_gb: f64,
    /// `free + inactive + speculative` (matches ADR 0005 §1.1 reclaimable headroom).
    pub free_reclaimable_gb: f64,
    pub compressor_gb: f64,
    pub page_size_bytes: u64,
}

impl Default for MemoryTelemetry {
    fn default() -> Self {
        Self {
            total_gb: 256.0,
            wired_gb: 0.0,
            active_gb: 0.0,
            inactive_gb: 0.0,
            free_gb: 256.0,
            speculative_gb: 0.0,
            free_reclaimable_gb: 256.0,
            compressor_gb: 0.0,
            page_size_bytes: DEFAULT_PAGE_SIZE_BYTES,
        }
    }
}

/// Active worker entry reported by `GET /node/status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerInfo {
    pub worker_id: String,
    pub model_id: String,
    pub port: u16,
    pub pid: Option<u32>,
    /// `"starting" | "ready" | "stopping" | "exited"`
    pub state: String,
    pub rss_gb: f64,
    pub est_wired_gb: f64,
    pub active_slots: usize,
    pub started_at_ms: u64,
    pub last_used_ms: u64,
    pub pinned_ctxs: usize,
    pub health_url: String,
    pub base_url: String,
}

/// Hardware fingerprint discovered automatically by `ominix-node` (PRD §1.6).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareFingerprint {
    /// Accelerator architecture: `"mlx" | "ascend" | "cuda" | "cpu"`
    pub arch: String,
    /// Chip / accelerator SKU (e.g. `"Apple M3 Ultra"`, `"Ascend 910B1"`, `"NVIDIA H100"`).
    pub chip: String,
    /// Number of accelerator devices on this node (e.g. `1` unified GPU, `8` 910B NPUs).
    pub device_count: usize,
    pub total_mem_gb: f64,
    #[serde(default)]
    pub hbm_per_device_gb: f64,
    #[serde(default)]
    pub nvme_free_gb: f64,
    /// Optional high-speed fabric identifier (e.g. RoCE domain) enabling multi-node Pod auto-assembly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roce_fabric_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_bandwidth_gbps: Option<f64>,
    #[serde(default)]
    pub supported_engines: Vec<String>,
}

impl Default for HardwareFingerprint {
    fn default() -> Self {
        Self {
            arch: if cfg!(target_os = "macos") {
                "mlx".to_string()
            } else {
                "cpu".to_string()
            },
            chip: "unknown".to_string(),
            device_count: 1,
            total_mem_gb: 256.0,
            hbm_per_device_gb: 0.0,
            nvme_free_gb: 0.0,
            roce_fabric_id: None,
            link_bandwidth_gbps: None,
            supported_engines: Vec::new(),
        }
    }
}

/// On-disk cached model metadata scanned automatically by `ominix-node` (PRD §1.2 & §1.6).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskModelRecord {
    pub model_id: String,
    pub path: String,
    pub size_bytes: u64,
    /// `"safetensors" | "gguf" | "mlx" | "unknown"`
    pub format: String,
    /// Derived strictly from `<model_dir>/config.json` — never hardcoded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub has_vision: bool,
}

/// Payload for `POST /v1/cluster/nodes/join` (dynamic node registration & re-join).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeJoinPayload {
    pub node_id: String,
    pub agent_url: String,
    #[serde(default)]
    pub worker_host: Option<String>,
    #[serde(default)]
    pub token: Option<String>,
    #[serde(default)]
    pub roles: Vec<String>,
    #[serde(default)]
    pub dedicated_elastic: bool,
    #[serde(default)]
    pub preference_penalty_gb: f64,
    #[serde(default = "default_port_start")]
    pub port_range_start: u16,
    #[serde(default = "default_port_end")]
    pub port_range_end: u16,
    #[serde(default)]
    pub soft_wired_gb: Option<f64>,
    #[serde(default)]
    pub hard_wired_gb: Option<f64>,
    #[serde(default)]
    pub hardware: HardwareFingerprint,
    #[serde(default)]
    pub memory: MemoryTelemetry,
    #[serde(default)]
    pub disk_models: Vec<DiskModelRecord>,
    #[serde(default)]
    pub workers: Vec<WorkerInfo>,
}

fn default_port_start() -> u16 {
    8014
}

fn default_port_end() -> u16 {
    8080
}

/// Payload for `POST /v1/cluster/nodes/{node_id}/heartbeat`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHeartbeatPayload {
    #[serde(default)]
    pub ts_ms: u64,
    pub memory: MemoryTelemetry,
    #[serde(default)]
    pub gpu_util_pct: f32,
    #[serde(default)]
    pub workers: Vec<WorkerInfo>,
    #[serde(default)]
    pub disk_models: Option<Vec<DiskModelRecord>>,
    #[serde(default)]
    pub hardware: Option<HardwareFingerprint>,
}

/// Payload for `POST /v1/cluster/nodes/{node_id}/leave`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NodeLeavePayload {
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub force: bool,
}

/// Telemetry snapshot returned by `GET /node/status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeStatus {
    pub node_id: String,
    pub ts_ms: u64,
    pub total_mem_gb: f64,
    pub wired_gb: f64,
    pub active_gb: f64,
    pub free_reclaimable_gb: f64,
    pub gpu_util_pct: f32,
    pub memory: MemoryTelemetry,
    pub workers: Vec<WorkerInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware: Option<HardwareFingerprint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disk_models: Vec<DiskModelRecord>,
}

/// Request payload for `POST /node/workers/start`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartWorkerRequest {
    pub model_id: String,
    #[serde(default)]
    pub port: Option<u16>,
    /// Command + arguments; `{port}`, `{model_id}`, `{host}`, and `{node_id}` are expanded.
    pub launch_cmd: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default = "default_health_path")]
    pub health_path: String,
    #[serde(default = "default_startup_timeout_secs")]
    pub startup_timeout_secs: u64,
    #[serde(default)]
    pub est_wired_gb: f64,
    #[serde(default)]
    pub soft_wired_gb: Option<f64>,
    #[serde(default)]
    pub hard_wired_gb: Option<f64>,
}

fn default_health_path() -> String {
    "/health".to_string()
}

fn default_startup_timeout_secs() -> u64 {
    60
}

/// Response payload for `POST /node/workers/start`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartWorkerResponse {
    pub ok: bool,
    pub worker: WorkerInfo,
    pub startup_ms: u64,
}

/// Request payload for `POST /node/workers/stop`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StopWorkerRequest {
    #[serde(default)]
    pub worker_id: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub port: Option<u16>,
    #[serde(default)]
    pub grace_timeout_ms: Option<u64>,
}

/// Response payload for `POST /node/workers/stop`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StopWorkerResponse {
    pub ok: bool,
    pub worker_id: String,
    pub model_id: String,
    pub port: u16,
    pub pid: Option<u32>,
    pub wired_gb_before: f64,
    pub wired_gb_after: f64,
    pub elapsed_ms: u64,
}

// ============================================================================
// Real macOS vm_stat & sysctl Memory Telemetry
// ============================================================================

/// Parse `vm_stat` text output into `MemoryTelemetry`.
pub fn parse_vm_stat_output(output: &str, total_mem_bytes: Option<u64>) -> MemoryTelemetry {
    let mut page_size = DEFAULT_PAGE_SIZE_BYTES;
    let mut pages_free = 0u64;
    let mut pages_active = 0u64;
    let mut pages_inactive = 0u64;
    let mut pages_speculative = 0u64;
    let mut pages_wired = 0u64;
    let mut pages_compressor = 0u64;

    for line in output.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.split("page size of ").nth(1) {
            if let Some(num_str) = rest.split_whitespace().next() {
                if let Ok(ps) = num_str.parse::<u64>() {
                    if ps > 0 {
                        page_size = ps;
                    }
                }
            }
            continue;
        }
        let Some((key, val_raw)) = trimmed.split_once(':') else {
            continue;
        };
        let val = val_raw
            .trim()
            .trim_end_matches('.')
            .parse::<u64>()
            .unwrap_or(0);
        match key.trim() {
            "Pages free" => pages_free = val,
            "Pages active" => pages_active = val,
            "Pages inactive" => pages_inactive = val,
            "Pages speculative" => pages_speculative = val,
            "Pages wired down" => pages_wired = val,
            "Pages occupied by compressor" => pages_compressor = val,
            _ => {}
        }
    }

    let to_gb = |pages: u64| ((pages as f64) * (page_size as f64)) / BYTES_PER_GIB;
    let wired_gb = to_gb(pages_wired);
    let active_gb = to_gb(pages_active);
    let inactive_gb = to_gb(pages_inactive);
    let free_gb = to_gb(pages_free);
    let speculative_gb = to_gb(pages_speculative);
    let compressor_gb = to_gb(pages_compressor);
    let free_reclaimable_gb = free_gb + inactive_gb + speculative_gb;

    let total_gb = total_mem_bytes
        .map(|b| (b as f64) / BYTES_PER_GIB)
        .unwrap_or_else(|| {
            let sum = wired_gb + active_gb + free_reclaimable_gb + compressor_gb;
            if sum > 0.0 {
                sum
            } else {
                256.0
            }
        });

    MemoryTelemetry {
        total_gb,
        wired_gb,
        active_gb,
        inactive_gb,
        free_gb,
        speculative_gb,
        free_reclaimable_gb,
        compressor_gb,
        page_size_bytes: page_size,
    }
}

fn host_total_mem_bytes() -> Option<u64> {
    static TOTAL_BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *TOTAL_BYTES.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .and_then(|s| s.trim().parse::<u64>().ok())
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    })
}

/// Sample real host unified memory via macOS `vm_stat` + `sysctl hw.memsize`.
pub fn sample_host_memory(total_mem_gb_override: Option<f64>) -> MemoryTelemetry {
    let total_bytes = total_mem_gb_override
        .map(|gb| (gb * BYTES_PER_GIB) as u64)
        .or_else(host_total_mem_bytes);

    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = std::process::Command::new("/usr/bin/vm_stat").output() {
            if output.status.success() {
                if let Ok(text) = String::from_utf8(output.stdout) {
                    return parse_vm_stat_output(&text, total_bytes);
                }
            }
        }
    }

    let total_gb = total_bytes
        .map(|b| (b as f64) / BYTES_PER_GIB)
        .unwrap_or(256.0);
    MemoryTelemetry {
        total_gb,
        free_gb: total_gb,
        free_reclaimable_gb: total_gb,
        ..MemoryTelemetry::default()
    }
}

/// Probe local hardware fingerprint (Apple Silicon / Ascend 910B / CUDA / CPU)
/// with optional operator overrides (`OMINIX_NODE_ARCH`, `OMINIX_NODE_CHIP`,
/// `OMINIX_NODE_DEVICES`, `OMINIX_ROCE_FABRIC_ID`, `OMINIX_NODE_ENGINES`).
pub fn detect_hardware_fingerprint(total_mem_gb: f64) -> HardwareFingerprint {
    let arch = std::env::var("OMINIX_NODE_ARCH")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if cfg!(target_os = "macos") {
                "mlx".to_string()
            } else if std::path::Path::new("/usr/local/Ascend").exists() {
                "ascend".to_string()
            } else if std::path::Path::new("/dev/nvidia0").exists() {
                "cuda".to_string()
            } else {
                "cpu".to_string()
            }
        });

    let chip = std::env::var("OMINIX_NODE_CHIP")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            #[cfg(target_os = "macos")]
            {
                std::process::Command::new("/usr/sbin/sysctl")
                    .args(["-n", "machdep.cpu.brand_string"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .and_then(|o| String::from_utf8(o.stdout).ok())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "Apple Silicon".to_string())
            }
            #[cfg(not(target_os = "macos"))]
            {
                match arch.as_str() {
                    "ascend" => "Ascend 910B".to_string(),
                    "cuda" => "NVIDIA GPU".to_string(),
                    _ => "x86_64/arm64 CPU".to_string(),
                }
            }
        });

    let device_count = std::env::var("OMINIX_NODE_DEVICES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1);

    let hbm_per_device_gb = std::env::var("OMINIX_NODE_HBM_PER_DEVICE_GB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|&g| g > 0.0)
        .unwrap_or(if arch == "mlx" { total_mem_gb } else { 64.0 });

    let roce_fabric_id = std::env::var("OMINIX_ROCE_FABRIC_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let link_bandwidth_gbps = std::env::var("OMINIX_LINK_BANDWIDTH_GBPS")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|&g| g > 0.0);

    let supported_engines = std::env::var("OMINIX_NODE_ENGINES")
        .ok()
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| match arch.as_str() {
            "mlx" => vec![
                "dsv41-mlx".into(),
                "qwen4-mlx".into(),
                "ominix-h3-mlx".into(),
                "qwen3-asr".into(),
                "qwen3-tts".into(),
            ],
            "ascend" => vec!["dsv41-ascend-serve".into(), "mistral5-ascend".into()],
            "cuda" => vec!["ominix-cuda".into(), "sglang-worker-v0".into()],
            _ => vec!["cpu".into()],
        });

    HardwareFingerprint {
        arch,
        chip,
        device_count,
        total_mem_gb,
        hbm_per_device_gb,
        nvme_free_gb: 0.0,
        roce_fabric_id,
        link_bandwidth_gbps,
        supported_engines,
    }
}

fn parse_context_len_from_config_json(cfg: &serde_json::Value) -> Option<u64> {
    for c in [cfg, &cfg["text_config"], &cfg["llm_config"], &cfg["language_config"]] {
        for key in ["max_position_embeddings", "max_seq_len", "n_positions"] {
            if let Some(n) = c.get(key).and_then(|v| v.as_u64()).filter(|&n| n > 0) {
                return Some(n);
            }
        }
        if let Some(rs) = c.get("rope_scaling") {
            let orig = rs.get("original_max_position_embeddings").and_then(|v| v.as_f64());
            let factor = rs.get("factor").and_then(|v| v.as_f64());
            if let (Some(o), Some(f)) = (orig, factor) {
                let scaled = (o * f).round();
                if scaled > 0.0 && scaled.is_finite() {
                    return Some(scaled as u64);
                }
            }
        }
    }
    None
}

/// Scan local model directories for cached weights (`safetensors` / `gguf` / `config.json`),
/// dynamically reading `context_window` and `has_vision` from `config.json` (never hardcoded).
pub fn scan_local_disk_models(dirs: &[std::path::PathBuf]) -> Vec<DiskModelRecord> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for root in dirs {
        let Ok(entries) = std::fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.') || !seen.insert(name.to_string()) {
                continue;
            }
            let cfg_path = path.join("config.json");
            let mut has_safetensors = false;
            let mut has_gguf = false;
            let mut has_model_marker = cfg_path.is_file()
                || path.join("tokenizer.json").is_file()
                || path.join("model.safetensors.index.json").is_file();
            let mut total_bytes = 0u64;
            if let Ok(files) = std::fs::read_dir(&path) {
                for f in files.flatten() {
                    let fp = f.path();
                    if let Ok(meta) = std::fs::metadata(&fp) {
                        if meta.is_file() {
                            total_bytes = total_bytes.saturating_add(meta.len());
                            if let Some(ext) = fp.extension().and_then(|e| e.to_str()) {
                                match ext {
                                    "safetensors" => has_safetensors = true,
                                    "gguf" => has_gguf = true,
                                    "mlx" | "npz" | "bin" => has_model_marker = true,
                                    _ => {}
                                }
                            }
                        } else if meta.is_dir() {
                            // Inspect 1 level deep (e.g., nested weights/ or checkpoints/ dirs)
                            if let Ok(subfiles) = std::fs::read_dir(&fp) {
                                for sf in subfiles.flatten() {
                                    let sfp = sf.path();
                                    if let Ok(smeta) = std::fs::metadata(&sfp) {
                                        if smeta.is_file() {
                                            total_bytes = total_bytes.saturating_add(smeta.len());
                                            if let Some(ext) =
                                                sfp.extension().and_then(|e| e.to_str())
                                            {
                                                match ext {
                                                    "safetensors" => has_safetensors = true,
                                                    "gguf" => has_gguf = true,
                                                    _ => {}
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !has_model_marker && !has_safetensors && !has_gguf {
                continue;
            }
            let (context_window, has_vision) = if cfg_path.is_file() {
                std::fs::read_to_string(&cfg_path)
                    .ok()
                    .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
                    .map(|v| {
                        let ctx = parse_context_len_from_config_json(&v);
                        let vis = v.get("vision_config").is_some()
                            || v.get("visual").is_some()
                            || v.get("vision_tower").is_some()
                            || v.get("mm_projector_type").is_some();
                        (ctx, vis)
                    })
                    .unwrap_or((None, false))
            } else {
                (None, false)
            };
            let format = if has_safetensors {
                "safetensors"
            } else if has_gguf {
                "gguf"
            } else {
                "mlx"
            };
            out.push(DiskModelRecord {
                model_id: name.to_string(),
                path: path.to_string_lossy().to_string(),
                size_bytes: total_bytes,
                format: format.to_string(),
                context_window,
                has_vision,
            });
        }
    }
    out.sort_by(|a, b| a.model_id.cmp(&b.model_id));
    out
}

/// Measure a single child process's resident memory in GiB via `ps -o rss= -p <pid>`.
fn sample_process_rss_gb(pid: u32) -> Option<f64> {
    #[cfg(unix)]
    {
        let out = std::process::Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &pid.to_string()])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let kb: u64 = String::from_utf8(out.stdout).ok()?.trim().parse().ok()?;
        Some((kb as f64 * 1024.0) / BYTES_PER_GIB)
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        None
    }
}

// ============================================================================
// Node Agent Runtime & Process Lifecycle Manager
// ============================================================================

/// Configuration for a local `ominix-node` daemon.
#[derive(Debug, Clone)]
pub struct NodeAgentConfig {
    pub node_id: String,
    pub advertise_host: String,
    pub port_range_start: u16,
    pub port_range_end: u16,
    pub total_mem_gb: Option<f64>,
    pub hard_wired_gb: f64,
    pub token: Option<String>,
}

impl Default for NodeAgentConfig {
    fn default() -> Self {
        Self {
            node_id: hostname_fallback(),
            advertise_host: "127.0.0.1".to_string(),
            port_range_start: 8014,
            port_range_end: 8080,
            total_mem_gb: None,
            hard_wired_gb: 200.0,
            token: None,
        }
    }
}

fn hostname_fallback() -> String {
    if let Ok(h) = std::env::var("OMINIX_NODE_ID") {
        let trimmed = h.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    std::process::Command::new("/bin/hostname")
        .arg("-s")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "node-local".to_string())
}

/// Handle to a worker managed exclusively by this `NodeAgentRuntime`.
pub enum WorkerHandle {
    /// Real OS child process spawned via `tokio::process::Command`.
    Process(tokio::process::Child),
    /// In-process synthetic worker (used for pure-CPU integration tests).
    InProcess {
        stop_tx: Option<oneshot::Sender<()>>,
        join: tokio::task::JoinHandle<()>,
    },
}

/// Pluggable spawner callback used by zero-GPU multi-node integration tests.
pub type CustomWorkerSpawner = Arc<
    dyn Fn(
            String,
            u16,
            StartWorkerRequest,
        ) -> Pin<Box<dyn Future<Output = Result<(WorkerHandle, Option<u32>), String>> + Send>>
        + Send
        + Sync,
>;

/// Pluggable memory sampler callback (defaults to real macOS `vm_stat`).
pub type MemorySampler = Arc<dyn Fn(&[WorkerInfo]) -> MemoryTelemetry + Send + Sync>;

struct ManagedWorker {
    info: WorkerInfo,
    handle: WorkerHandle,
}

/// Thread-safe runtime backing `ominix-node` HTTP endpoints.
pub struct NodeAgentRuntime {
    pub config: NodeAgentConfig,
    workers: Mutex<HashMap<String, ManagedWorker>>,
    health_client: reqwest::Client,
    memory_sampler: MemorySampler,
    custom_spawner: Option<CustomWorkerSpawner>,
}

impl NodeAgentRuntime {
    /// Create a production runtime backed by real macOS `vm_stat` and OS child processes.
    pub fn new(config: NodeAgentConfig) -> Self {
        let total_override = config.total_mem_gb;
        let memory_sampler: MemorySampler =
            Arc::new(move |_workers: &[WorkerInfo]| sample_host_memory(total_override));
        Self::with_hooks(config, memory_sampler, None)
    }

    /// Create a runtime with custom memory sampler and/or worker spawner (for pure-CPU tests).
    pub fn with_hooks(
        config: NodeAgentConfig,
        memory_sampler: MemorySampler,
        custom_spawner: Option<CustomWorkerSpawner>,
    ) -> Self {
        let health_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(500))
            .timeout(Duration::from_secs(2))
            .no_proxy()
            .build()
            .expect("reqwest client");
        Self {
            config,
            workers: Mutex::new(HashMap::new()),
            health_client,
            memory_sampler,
            custom_spawner,
        }
    }

    /// Reap any workers that have already exited and return live `WorkerInfo` snapshots.
    async fn snapshot_live_workers(&self) -> Vec<WorkerInfo> {
        let mut map = self.workers.lock().await;
        let mut dead_ids = Vec::new();
        for (id, mw) in map.iter_mut() {
            let exited = match &mut mw.handle {
                WorkerHandle::Process(child) => matches!(child.try_wait(), Ok(Some(_))),
                WorkerHandle::InProcess { join, .. } => join.is_finished(),
            };
            if exited {
                dead_ids.push(id.clone());
            } else if let Some(pid) = mw.info.pid {
                if let Some(rss) = sample_process_rss_gb(pid) {
                    mw.info.rss_gb = rss;
                }
            }
        }
        for id in dead_ids {
            map.remove(&id);
        }
        let mut out: Vec<WorkerInfo> = map.values().map(|mw| mw.info.clone()).collect();
        out.sort_by(|a, b| a.started_at_ms.cmp(&b.started_at_ms));
        out
    }

    /// Sample `GET /node/status` telemetry + active worker table.
    pub async fn status(&self) -> NodeStatus {
        let workers = self.snapshot_live_workers().await;
        let mem = (self.memory_sampler)(&workers);
        NodeStatus {
            node_id: self.config.node_id.clone(),
            ts_ms: now_ms(),
            total_mem_gb: mem.total_gb,
            wired_gb: mem.wired_gb,
            active_gb: mem.active_gb,
            free_reclaimable_gb: mem.free_reclaimable_gb,
            gpu_util_pct: 0.0,
            hardware: Some(detect_hardware_fingerprint(mem.total_gb)),
            disk_models: configured_model_dirs_from_env()
                .map(|dirs| scan_local_disk_models(&dirs))
                .unwrap_or_default(),
            memory: mem,
            workers,
        }
    }

    /// Build a dynamic `NodeJoinPayload` for registering with `OminiX-API` control plane.
    pub async fn build_join_payload(&self, listen_port: u16, roles: Vec<String>) -> NodeJoinPayload {
        let st = self.status().await;
        NodeJoinPayload {
            node_id: self.config.node_id.clone(),
            agent_url: format!("http://{}:{listen_port}", self.config.advertise_host),
            worker_host: Some(self.config.advertise_host.clone()),
            token: self.config.token.clone(),
            roles,
            dedicated_elastic: false,
            preference_penalty_gb: 0.0,
            port_range_start: self.config.port_range_start,
            port_range_end: self.config.port_range_end,
            soft_wired_gb: None,
            hard_wired_gb: Some(self.config.hard_wired_gb),
            hardware: st.hardware.unwrap_or_else(|| detect_hardware_fingerprint(st.total_mem_gb)),
            memory: st.memory,
            disk_models: st.disk_models,
            workers: st.workers,
        }
    }

    fn allocate_port(
        &self,
        requested: Option<u16>,
        in_use: &HashSet<u16>,
    ) -> Result<u16, (u16, String)> {
        if let Some(p) = requested {
            if in_use.contains(&p) {
                return Err((409, format!("port {p} is already assigned to an active worker")));
            }
            return Ok(p);
        }
        for port in self.config.port_range_start..=self.config.port_range_end {
            if port == 0 || in_use.contains(&port) {
                continue;
            }
            if StdTcpListener::bind(("127.0.0.1", port)).is_ok() {
                return Ok(port);
            }
        }
        // Fallback: ask the OS for an ephemeral port if the configured range is occupied.
        let sock = StdTcpListener::bind(("127.0.0.1", 0))
            .map_err(|e| (500, format!("failed to allocate worker port: {e}")))?;
        let port = sock
            .local_addr()
            .map_err(|e| (500, format!("failed to inspect allocated port: {e}")))?
            .port();
        Ok(port)
    }

    /// Spawn an isolated model worker process, poll its `/health` endpoint until 2xx,
    /// and register it in the active worker table.
    pub async fn start_worker(
        &self,
        req: StartWorkerRequest,
    ) -> Result<StartWorkerResponse, (u16, String)> {
        let t0 = Instant::now();
        if req.model_id.trim().is_empty() {
            return Err((400, "model_id is required".to_string()));
        }
        if req.launch_cmd.is_empty() && self.custom_spawner.is_none() {
            return Err((400, "launch_cmd must not be empty".to_string()));
        }

        // Reap dead children and check node-side hard wired-memory guardrail.
        let live = self.snapshot_live_workers().await;
        let mem = (self.memory_sampler)(&live);
        let hard_cap = req.hard_wired_gb.unwrap_or(self.config.hard_wired_gb);
        if mem.wired_gb + req.est_wired_gb > hard_cap {
            return Err((
                507,
                format!(
                    "node '{}' hard wired-memory guardrail exceeded: current={:.1} GiB + est={:.1} GiB > hard_cap={:.1} GiB",
                    self.config.node_id, mem.wired_gb, req.est_wired_gb, hard_cap
                ),
            ));
        }

        let (worker_id, port, health_url, base_url) = {
            let mut map = self.workers.lock().await;
            let in_use: HashSet<u16> = map.values().map(|w| w.info.port).collect();
            let port = self.allocate_port(req.port, &in_use)?;
            let seq = WORKER_SEQ.fetch_add(1, Ordering::Relaxed);
            let worker_id = format!("w_{}_{}_{}", self.config.node_id, port, seq);
            let health_path = if req.health_path.starts_with('/') {
                req.health_path.clone()
            } else {
                format!("/{}", req.health_path)
            };
            let health_url = format!("http://127.0.0.1:{port}{health_path}");
            let base_url = format!("http://{}:{port}", self.config.advertise_host);

            let (handle, pid) = if let Some(ref spawner) = self.custom_spawner {
                spawner(worker_id.clone(), port, req.clone())
                    .await
                    .map_err(|e| (500, format!("custom worker spawn failed: {e}")))?
            } else {
                let expand = |s: &str| {
                    s.replace("{port}", &port.to_string())
                        .replace("{model_id}", &req.model_id)
                        .replace("{host}", &self.config.advertise_host)
                        .replace("{node_id}", &self.config.node_id)
                };
                let expanded_cmd: Vec<String> = req.launch_cmd.iter().map(|a| expand(a)).collect();
                let mut cmd = tokio::process::Command::new(&expanded_cmd[0]);
                cmd.args(&expanded_cmd[1..])
                    .stdin(Stdio::null())
                    .stdout(Stdio::inherit())
                    .stderr(Stdio::inherit())
                    .kill_on_drop(true);
                for (k, v) in &req.env {
                    cmd.env(k, expand(v));
                }
                cmd.env("OMINIX_WORKER_PORT", port.to_string());
                cmd.env("OMINIX_WORKER_MODEL", &req.model_id);
                cmd.env("OMINIX_NODE_ID", &self.config.node_id);

                let child = cmd.spawn().map_err(|e| {
                    (
                        500,
                        format!("failed to spawn worker '{}': {e}", expanded_cmd[0]),
                    )
                })?;
                let pid = child.id();
                (WorkerHandle::Process(child), pid)
            };

            let now = now_ms();
            let info = WorkerInfo {
                worker_id: worker_id.clone(),
                model_id: req.model_id.clone(),
                port,
                pid,
                state: "starting".to_string(),
                rss_gb: req.est_wired_gb,
                est_wired_gb: req.est_wired_gb,
                active_slots: 0,
                started_at_ms: now,
                last_used_ms: now,
                pinned_ctxs: 0,
                health_url: health_url.clone(),
                base_url: base_url.clone(),
            };
            map.insert(worker_id.clone(), ManagedWorker { info, handle });
            (worker_id, port, health_url, base_url)
        };

        // Poll health endpoint until 2xx, early child exit, or startup timeout.
        let deadline = Instant::now() + Duration::from_secs(req.startup_timeout_secs.max(1));
        loop {
            if let Ok(resp) = self.health_client.get(&health_url).send().await {
                if resp.status().is_success() {
                    let mut map = self.workers.lock().await;
                    if let Some(mw) = map.get_mut(&worker_id) {
                        mw.info.state = "ready".to_string();
                        mw.info.last_used_ms = now_ms();
                        if let Some(pid) = mw.info.pid {
                            if let Some(rss) = sample_process_rss_gb(pid) {
                                mw.info.rss_gb = rss;
                            }
                        }
                        let worker = mw.info.clone();
                        return Ok(StartWorkerResponse {
                            ok: true,
                            worker,
                            startup_ms: t0.elapsed().as_millis() as u64,
                        });
                    }
                    return Err((500, "worker disappeared during startup".to_string()));
                }
            }

            // Check if the child exited prematurely before becoming healthy.
            let exited_early = {
                let mut map = self.workers.lock().await;
                if let Some(mw) = map.get_mut(&worker_id) {
                    match &mut mw.handle {
                        WorkerHandle::Process(child) => match child.try_wait() {
                            Ok(Some(status)) => Some(format!("worker exited early: {status}")),
                            _ => None,
                        },
                        WorkerHandle::InProcess { join, .. } => {
                            if join.is_finished() {
                                Some("in-process worker exited early".to_string())
                            } else {
                                None
                            }
                        }
                    }
                } else {
                    Some("worker removed during startup".to_string())
                }
            };
            if let Some(err_msg) = exited_early {
                let _ = self.force_remove_worker(&worker_id).await;
                return Err((502, err_msg));
            }

            if Instant::now() >= deadline {
                let _ = self.force_remove_worker(&worker_id).await;
                return Err((
                    504,
                    format!(
                        "worker '{worker_id}' ({}) on port {port} ({base_url}) failed health check within {}s",
                        req.model_id, req.startup_timeout_secs
                    ),
                ));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    async fn force_remove_worker(&self, worker_id: &str) {
        let removed = self.workers.lock().await.remove(worker_id);
        if let Some(mw) = removed {
            Self::terminate_handle(mw.handle, Duration::from_millis(1_000)).await;
        }
    }

    async fn terminate_handle(handle: WorkerHandle, grace: Duration) {
        match handle {
            WorkerHandle::Process(mut child) => {
                #[cfg(unix)]
                if let Some(pid) = child.id() {
                    if pid > 1 {
                        // Safe: PID belongs exclusively to the child spawned by this runtime.
                        unsafe {
                            let _ = kill(pid as i32, SIGTERM);
                        }
                    }
                }
                match tokio::time::timeout(grace, child.wait()).await {
                    Ok(_) => {}
                    Err(_) => {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                    }
                }
            }
            WorkerHandle::InProcess { stop_tx, join } => {
                if let Some(tx) = stop_tx {
                    let _ = tx.send(());
                }
                let _ = tokio::time::timeout(grace, join).await;
            }
        }
    }

    /// Gracefully unload a managed worker (`SIGTERM` -> wait grace -> `SIGKILL` fallback)
    /// and report wired memory before & after. Never touches unmanaged PIDs.
    pub async fn stop_worker(
        &self,
        req: StopWorkerRequest,
    ) -> Result<StopWorkerResponse, (u16, String)> {
        let t0 = Instant::now();
        let before_live = self.snapshot_live_workers().await;
        let wired_before = (self.memory_sampler)(&before_live).wired_gb;

        let removed = {
            let mut map = self.workers.lock().await;
            let target_id = if let Some(ref wid) = req.worker_id {
                map.contains_key(wid).then(|| wid.clone())
            } else if let Some(port) = req.port {
                map.values()
                    .find(|mw| mw.info.port == port)
                    .map(|mw| mw.info.worker_id.clone())
            } else if let Some(ref mid) = req.model_id {
                map.values()
                    .find(|mw| mw.info.model_id == *mid)
                    .map(|mw| mw.info.worker_id.clone())
            } else {
                None
            };
            match target_id {
                Some(id) => map.remove(&id),
                None => {
                    return Err((404, "matching managed worker not found".to_string()));
                }
            }
        };

        let Some(mw) = removed else {
            return Err((404, "matching managed worker not found".to_string()));
        };

        let grace = Duration::from_millis(req.grace_timeout_ms.unwrap_or(3_000).clamp(100, 30_000));
        Self::terminate_handle(mw.handle, grace).await;

        let after_live = self.snapshot_live_workers().await;
        let wired_after = (self.memory_sampler)(&after_live).wired_gb;

        Ok(StopWorkerResponse {
            ok: true,
            worker_id: mw.info.worker_id,
            model_id: mw.info.model_id,
            port: mw.info.port,
            pid: mw.info.pid,
            wired_gb_before: wired_before,
            wired_gb_after: wired_after,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        })
    }

    /// Gracefully stop all workers spawned by this agent (used on daemon shutdown).
    pub async fn shutdown_all_workers(&self) {
        let drained: Vec<ManagedWorker> = {
            let mut map = self.workers.lock().await;
            map.drain().map(|(_, v)| v).collect()
        };
        for mw in drained {
            Self::terminate_handle(mw.handle, Duration::from_secs(2)).await;
        }
    }
}

// ============================================================================
// Salvo HTTP Router for `ominix-node`
// ============================================================================

#[handler]
async fn node_auth_hoop(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
    ctrl: &mut FlowCtrl,
) {
    let Ok(rt) = depot.obtain::<Arc<NodeAgentRuntime>>() else {
        ctrl.call_next(req, depot, res).await;
        return;
    };
    let Some(expected) = rt.config.token.as_deref() else {
        ctrl.call_next(req, depot, res).await;
        return;
    };
    let presented = req
        .headers()
        .get(salvo::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .map(str::trim);
    if presented == Some(expected) {
        ctrl.call_next(req, depot, res).await;
    } else {
        res.status_code(salvo::http::StatusCode::UNAUTHORIZED);
        res.render(Json(json!({
            "error": {"message": "missing or invalid node agent token", "type": "authentication_error"}
        })));
        ctrl.skip_rest();
    }
}

#[handler]
async fn agent_health(depot: &mut Depot, res: &mut Response) {
    let node_id = depot
        .obtain::<Arc<NodeAgentRuntime>>()
        .map(|rt| rt.config.node_id.clone())
        .unwrap_or_else(|_| "unknown".to_string());
    res.render(Json(json!({
        "status": "healthy",
        "service": "ominix-node",
        "node_id": node_id,
    })));
}

#[handler]
async fn agent_node_status(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let rt = depot
        .obtain::<Arc<NodeAgentRuntime>>()
        .map_err(|_| StatusError::internal_server_error())?;
    let status = rt.status().await;
    res.render(Json(status));
    Ok(())
}

#[handler]
async fn agent_start_worker(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let rt = depot
        .obtain::<Arc<NodeAgentRuntime>>()
        .map_err(|_| StatusError::internal_server_error())?
        .clone();
    let payload: StartWorkerRequest = req.parse_json().await.map_err(|_| StatusError::bad_request())?;
    match rt.start_worker(payload).await {
        Ok(resp) => res.render(Json(resp)),
        Err((code, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::INTERNAL_SERVER_ERROR);
            res.status_code(sc);
            res.render(Json(json!({"ok": false, "error": msg})));
        }
    }
    Ok(())
}

#[handler]
async fn agent_stop_worker(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let rt = depot
        .obtain::<Arc<NodeAgentRuntime>>()
        .map_err(|_| StatusError::internal_server_error())?
        .clone();
    let payload: StopWorkerRequest = req.parse_json().await.map_err(|_| StatusError::bad_request())?;
    match rt.stop_worker(payload).await {
        Ok(resp) => res.render(Json(resp)),
        Err((code, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::INTERNAL_SERVER_ERROR);
            res.status_code(sc);
            res.render(Json(json!({"ok": false, "error": msg})));
        }
    }
    Ok(())
}

/// Build the Salvo router for `ominix-node` exposing:
/// - `GET  /health`
/// - `GET  /node/status`
/// - `POST /node/workers/start`
/// - `POST /node/workers/stop`
pub fn build_node_agent_router(runtime: Arc<NodeAgentRuntime>) -> Router {
    Router::new()
        .hoop(affix_state::inject(runtime))
        .push(Router::with_path("health").get(agent_health))
        .push(
            Router::with_path("node")
                .hoop(node_auth_hoop)
                .push(Router::with_path("status").get(agent_node_status))
                .push(
                    Router::with_path("workers")
                        .push(Router::with_path("start").post(agent_start_worker))
                        .push(Router::with_path("stop").post(agent_stop_worker)),
                ),
        )
}

// ============================================================================
// Control-Plane HTTP Client (`OminiX-API` -> `ominix-node`)
// ============================================================================

#[derive(Clone)]
pub struct NodeAgentClient {
    client: reqwest::Client,
}

impl Default for NodeAgentClient {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeAgentClient {
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(120))
            .no_proxy()
            .build()
            .expect("node agent reqwest client");
        Self { client }
    }

    pub async fn get_status(
        &self,
        agent_url: &str,
        token: Option<&str>,
    ) -> Result<NodeStatus, String> {
        let url = format!("{}/node/status", agent_url.trim_end_matches('/'));
        let mut req = self.client.get(&url).timeout(Duration::from_secs(3));
        if let Some(tok) = token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("GET {url} failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("GET {url} returned HTTP {}", resp.status().as_u16()));
        }
        resp.json::<NodeStatus>()
            .await
            .map_err(|e| format!("invalid NodeStatus JSON from {url}: {e}"))
    }

    pub async fn start_worker(
        &self,
        agent_url: &str,
        token: Option<&str>,
        body: &StartWorkerRequest,
    ) -> Result<StartWorkerResponse, (u16, String)> {
        let url = format!("{}/node/workers/start", agent_url.trim_end_matches('/'));
        let timeout_secs = body.startup_timeout_secs.saturating_add(15);
        let mut req = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/json")
            .timeout(Duration::from_secs(timeout_secs))
            .json(body);
        if let Some(tok) = token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| (502, format!("POST {url} failed: {e}")))?;
        let status = resp.status().as_u16();
        if !resp.status().is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err((status, text));
        }
        resp.json::<StartWorkerResponse>()
            .await
            .map_err(|e| (502, format!("invalid StartWorkerResponse from {url}: {e}")))
    }

    pub async fn stop_worker(
        &self,
        agent_url: &str,
        token: Option<&str>,
        body: &StopWorkerRequest,
    ) -> Result<StopWorkerResponse, (u16, String)> {
        let url = format!("{}/node/workers/stop", agent_url.trim_end_matches('/'));
        let mut req = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/json")
            .timeout(Duration::from_secs(15))
            .json(body);
        if let Some(tok) = token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| (502, format!("POST {url} failed: {e}")))?;
        let status = resp.status().as_u16();
        if !resp.status().is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err((status, text));
        }
        resp.json::<StopWorkerResponse>()
            .await
            .map_err(|e| (502, format!("invalid StopWorkerResponse from {url}: {e}")))
    }
}

fn parse_dir_list(raw: &str) -> Vec<std::path::PathBuf> {
    raw.split([':', ','])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
        .collect()
}

pub fn configured_model_dirs_from_env() -> Option<Vec<std::path::PathBuf>> {
    for key in ["OMINIX_NODE_MODEL_DIRS", "OMINIX_MODELS_DIR", "MODELS_DIR"] {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            if matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "none" | "off" | "0" | "disabled"
            ) {
                return None;
            }
            let dirs = parse_dir_list(trimmed);
            if !dirs.is_empty() {
                return Some(dirs);
            }
        }
    }

    // Default well-known local model cache directories when present on this host.
    let mut defaults = Vec::new();
    let shared = std::path::PathBuf::from("/Users/Shared/models");
    if shared.is_dir() {
        defaults.push(shared);
    }
    if let Some(home) = std::env::var_os("HOME") {
        let user_models = std::path::PathBuf::from(home).join(".OminiX/models");
        if user_models.is_dir() {
            defaults.push(user_models);
        }
    }
    if defaults.is_empty() {
        None
    } else {
        Some(defaults)
    }
}

/// Client used by `ominix-node` to register (`join`), push `heartbeat`, and gracefully `leave`
/// the `OminiX-API` control plane over LAN / Tailscale / FRP.
#[derive(Clone)]
pub struct ControlPlaneClient {
    client: reqwest::Client,
}

impl Default for ControlPlaneClient {
    fn default() -> Self {
        Self::new()
    }
}

impl ControlPlaneClient {
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(10))
            .no_proxy()
            .build()
            .expect("control plane client");
        Self { client }
    }

    pub async fn join(
        &self,
        control_plane_url: &str,
        token: Option<&str>,
        payload: &NodeJoinPayload,
    ) -> Result<serde_json::Value, String> {
        let url = format!("{}/v1/cluster/nodes/join", control_plane_url.trim_end_matches('/'));
        let mut req = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/json")
            .json(payload);
        if let Some(tok) = token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("POST {url} failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("POST {url} returned HTTP {}", resp.status().as_u16()));
        }
        resp.json::<serde_json::Value>()
            .await
            .map_err(|e| format!("invalid join JSON response: {e}"))
    }

    pub async fn heartbeat(
        &self,
        control_plane_url: &str,
        token: Option<&str>,
        node_id: &str,
        payload: &NodeHeartbeatPayload,
    ) -> Result<serde_json::Value, String> {
        let url = format!(
            "{}/v1/cluster/nodes/{node_id}/heartbeat",
            control_plane_url.trim_end_matches('/')
        );
        let mut req = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/json")
            .json(payload);
        if let Some(tok) = token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("POST {url} failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("POST {url} returned HTTP {}", resp.status().as_u16()));
        }
        resp.json::<serde_json::Value>()
            .await
            .map_err(|e| format!("invalid heartbeat JSON response: {e}"))
    }

    pub async fn leave(
        &self,
        control_plane_url: &str,
        token: Option<&str>,
        node_id: &str,
        payload: &NodeLeavePayload,
    ) -> Result<serde_json::Value, String> {
        let url = format!(
            "{}/v1/cluster/nodes/{node_id}/leave",
            control_plane_url.trim_end_matches('/')
        );
        let mut req = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/json")
            .json(payload);
        if let Some(tok) = token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("POST {url} failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("POST {url} returned HTTP {}", resp.status().as_u16()));
        }
        resp.json::<serde_json::Value>()
            .await
            .map_err(|e| format!("invalid leave JSON response: {e}"))
    }
}

const UDP_DISCOVER_MAGIC: &[u8] = b"OMINIX_DISCOVER_V2";

/// Spawn a lightweight LAN UDP discovery responder on the control plane (`bind_addr`, e.g. `0.0.0.0:18099`).
/// Any `ominix-node` sending `OMINIX_DISCOVER_V2` receives `{"control_plane_url": advertise_url}`.
pub async fn spawn_control_plane_udp_beacon(
    bind_addr: &str,
    advertise_url: String,
) -> std::io::Result<(std::net::SocketAddr, tokio::task::JoinHandle<()>)> {
    let sock = tokio::net::UdpSocket::bind(bind_addr).await?;
    let local_addr = sock.local_addr()?;
    let reply = json!({"protocol": "ominix-discovery/v2", "control_plane_url": advertise_url})
        .to_string()
        .into_bytes();
    let handle = tokio::spawn(async move {
        let mut buf = [0u8; 256];
        while let Ok((n, peer)) = sock.recv_from(&mut buf).await {
            if n >= UDP_DISCOVER_MAGIC.len() && &buf[..UDP_DISCOVER_MAGIC.len()] == UDP_DISCOVER_MAGIC
            {
                let _ = sock.send_to(&reply, peer).await;
            }
        }
    });
    Ok((local_addr, handle))
}

/// Probe a LAN UDP target address (e.g. `255.255.255.255:18099` or `127.0.0.1:<port>`) to
/// auto-discover the `OminiX-API` control plane URL without static configuration.
pub async fn discover_control_plane_udp(
    target_addr: &str,
    timeout: Duration,
) -> Option<String> {
    let sock = tokio::net::UdpSocket::bind("0.0.0.0:0").await.ok()?;
    let _ = sock.set_broadcast(true);
    sock.send_to(UDP_DISCOVER_MAGIC, target_addr).await.ok()?;
    let mut buf = [0u8; 1024];
    let (n, _) = tokio::time::timeout(timeout, sock.recv_from(&mut buf))
        .await
        .ok()?
        .ok()?;
    let val: serde_json::Value = serde_json::from_slice(&buf[..n]).ok()?;
    val.get("control_plane_url")
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MACOS_VM_STAT: &str = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   389521.
Pages active:                                4119999.
Pages inactive:                              4301449.
Pages speculative:                             10181.
Pages throttled:                                   0.
Pages wired down:                            7853045.
Pages purgeable:                                8911.
Pages occupied by compressor:                  46299.
";

    #[test]
    fn parses_real_macos_vm_stat_output() {
        let mem = parse_vm_stat_output(SAMPLE_MACOS_VM_STAT, Some(274_877_906_944));
        assert_eq!(mem.page_size_bytes, 16_384);
        assert!((mem.total_gb - 256.0).abs() < 0.01);
        assert!((mem.wired_gb - 119.83).abs() < 0.05);
        assert!((mem.active_gb - 62.87).abs() < 0.05);
        assert!((mem.free_reclaimable_gb - 71.73).abs() < 0.05);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn samples_live_macos_vm_stat() {
        let mem = sample_host_memory(None);
        assert!(mem.total_gb > 0.0);
        assert!(mem.wired_gb > 0.0);
        assert!(mem.page_size_bytes >= 4096);
    }

    #[tokio::test]
    async fn node_agent_spawns_real_http_worker_and_stops_gracefully() {
        // Use a tiny pure-CPU Python HTTP server subprocess if python3 is installed.
        let python_ok = std::process::Command::new("/usr/bin/python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        if !python_ok {
            return;
        }

        // Bind ominix-node on an ephemeral loopback port.
        let probe = StdTcpListener::bind("127.0.0.1:0").unwrap();
        let agent_port = probe.local_addr().unwrap().port();
        drop(probe);

        let rt = Arc::new(NodeAgentRuntime::with_hooks(
            NodeAgentConfig {
                node_id: "ms004-test".into(),
                advertise_host: "127.0.0.1".into(),
                port_range_start: 19100,
                port_range_end: 19200,
                total_mem_gb: Some(256.0),
                hard_wired_gb: 200.0,
                token: None,
            },
            Arc::new(|workers: &[WorkerInfo]| {
                let extra: f64 = workers.iter().map(|w| w.est_wired_gb).sum();
                MemoryTelemetry {
                    total_gb: 256.0,
                    wired_gb: 115.0 + extra,
                    active_gb: 40.0,
                    free_reclaimable_gb: 90.0 - extra,
                    ..MemoryTelemetry::default()
                }
            }),
            None,
        ));

        let router = build_node_agent_router(rt.clone());
        let acceptor = TcpListener::new(format!("127.0.0.1:{agent_port}")).bind().await;
        let server_task = tokio::spawn(async move {
            Server::new(acceptor).serve(router).await;
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let client = NodeAgentClient::new();
        let agent_url = format!("http://127.0.0.1:{agent_port}");

        // 1. Initial GET /node/status
        let st0 = client.get_status(&agent_url, None).await.unwrap();
        assert_eq!(st0.node_id, "ms004-test");
        assert!((st0.wired_gb - 115.0).abs() < 0.01);
        assert!(st0.workers.is_empty());

        // 2. Hard wired cap refusal (> 200 GiB)
        let cap_err = client
            .start_worker(
                &agent_url,
                None,
                &StartWorkerRequest {
                    model_id: "too-huge".into(),
                    port: None,
                    launch_cmd: vec!["/usr/bin/true".into()],
                    env: HashMap::new(),
                    health_path: "/health".into(),
                    startup_timeout_secs: 5,
                    est_wired_gb: 90.0,
                    soft_wired_gb: Some(185.0),
                    hard_wired_gb: Some(200.0),
                },
            )
            .await
            .unwrap_err();
        assert_eq!(cap_err.0, 507);

        // 3. Spawn real OS HTTP worker subprocess via POST /node/workers/start
        let py_script = r#"
import http.server, signal, sys, threading
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *args): pass
srv = http.server.ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1])), H)
def handle_term(signum, frame):
    threading.Thread(target=srv.shutdown, daemon=True).start()
signal.signal(signal.SIGTERM, handle_term)
srv.serve_forever()
"#;
        let started = client
            .start_worker(
                &agent_url,
                None,
                &StartWorkerRequest {
                    model_id: "qwen4-mock-subproc".into(),
                    port: None,
                    launch_cmd: vec![
                        "/usr/bin/python3".into(),
                        "-c".into(),
                        py_script.into(),
                        "{port}".into(),
                    ],
                    env: HashMap::new(),
                    health_path: "/health".into(),
                    startup_timeout_secs: 10,
                    est_wired_gb: 24.0,
                    soft_wired_gb: Some(185.0),
                    hard_wired_gb: Some(200.0),
                },
            )
            .await
            .expect("worker subprocess starts and passes /health");
        assert!(started.ok);
        assert_eq!(started.worker.state, "ready");
        assert!(started.worker.pid.is_some());

        // 4. GET /node/status reflects live worker + increased wired GB
        let st1 = client.get_status(&agent_url, None).await.unwrap();
        assert_eq!(st1.workers.len(), 1);
        assert_eq!(st1.workers[0].model_id, "qwen4-mock-subproc");
        assert!((st1.wired_gb - 139.0).abs() < 0.01);

        // 5. POST /node/workers/stop gracefully stops worker and frees wired GB
        let stopped = client
            .stop_worker(
                &agent_url,
                None,
                &StopWorkerRequest {
                    worker_id: Some(started.worker.worker_id.clone()),
                    model_id: None,
                    port: None,
                    grace_timeout_ms: Some(3_000),
                },
            )
            .await
            .expect("worker stops cleanly");
        assert!(stopped.ok);
        assert!((stopped.wired_gb_before - 139.0).abs() < 0.01);
        assert!((stopped.wired_gb_after - 115.0).abs() < 0.01);

        let st2 = client.get_status(&agent_url, None).await.unwrap();
        assert!(st2.workers.is_empty());

        server_task.abort();
    }
}

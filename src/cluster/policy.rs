//! Cluster placement policy, guardrails, and configuration schema (ADR 0005).
//!
//! Loaded at startup from `OMINIX_CLUSTER_CONFIG` (path to a JSON or TOML file,
//! or an inline JSON object starting with `{`). When unset, `OminiX-API` keeps
//! its existing single-upstream / local-MLX behavior with zero overhead.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Default per-node wired-memory soft guardrail on 256 GiB Mac Studios (ADR 0005 Decision 5).
pub const DEFAULT_SOFT_WIRED_GB: f64 = 185.0;
/// Default per-node wired-memory hard ceiling on 256 GiB Mac Studios (ADR 0005 Decision 5).
pub const DEFAULT_HARD_WIRED_GB: f64 = 200.0;
/// Proactive idle-sidecar eviction threshold when co-resident L1 KV expands (ADR 0005 §4).
pub const DEFAULT_PROACTIVE_EVICT_WIRED_GB: f64 = 175.0;
/// Default `ominix-node` heartbeat polling interval (2 s per ADR 0005 Decision 3).
pub const DEFAULT_HEARTBEAT_INTERVAL_MS: u64 = 2_000;
/// Default idle-eviction / maintenance sweep interval.
pub const DEFAULT_EVICT_SWEEP_INTERVAL_MS: u64 = 5_000;
/// Default bounded admission queue capacity per model during cold load / saturation.
pub const DEFAULT_PENDING_QUEUE_CAPACITY: usize = 64;
/// Default maximum time a request waits in the admission queue while a worker boots.
pub const DEFAULT_LOAD_WAIT_TIMEOUT_SECS: u64 = 60;
/// Default queue/concurrency threshold (`Q_scale`) to trigger replica scale-out.
pub const DEFAULT_SCALE_OUT_QUEUE_DEPTH: usize = 4;
/// Default sustained pressure window (`10 s` per ADR 0005 Decision 3) before scaling out.
pub const DEFAULT_SCALE_OUT_SUSTAIN_MS: u64 = 10_000;
/// Default Mode A contention-aware deferral sleep step for batch/background tasks.
pub const DEFAULT_CONTENTION_DEFER_MS: u64 = 150;
/// Default Mode A maximum total contention deferral window (bounded to prevent starvation).
pub const DEFAULT_CONTENTION_MAX_DEFER_MS: u64 = 2_000;
/// Default Mode A contention-aware deferral poll step for heavy 4-Mac video tasks (`magi-2`, `minimax-h3`).
pub const DEFAULT_VIDEO_CONTENTION_DEFER_MS: u64 = 1_000;
/// Default Mode A maximum contention deferral window for heavy 4-Mac video tasks (`600 s` = 10 min)
/// so batch video jobs wait for active DeepSeek TP=4 turns to drain instead of launching after 2 s.
pub const DEFAULT_VIDEO_CONTENTION_MAX_DEFER_MS: u64 = 600_000;

/// Cluster operating topology mode (ADR 0005 Decision 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ClusterMode {
    /// Mode A: Elastic Sidecars (default) — pinned distributed LLM across all nodes
    /// plus dynamic TP=1 sidecar models in spare RAM, with contention-aware deferral
    /// for batch/background OASP tasks while the primary distributed LLM is active.
    #[default]
    #[serde(alias = "elastic_sidecars", alias = "ModeA", alias = "mode-a")]
    ModeA,
    /// Mode B: Elastic Topology Rebalancing — dedicated elastic nodes run without
    /// GPU/RDMA contention against the primary LLM (zero deferral on elastic nodes).
    #[serde(alias = "elastic_rebalance", alias = "ModeB", alias = "mode-b")]
    ModeB,
}

impl ClusterMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ModeA => "mode_a",
            Self::ModeB => "mode_b",
        }
    }

    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mode_a" | "mode-a" | "a" | "elastic_sidecars" => Some(Self::ModeA),
            "mode_b" | "mode-b" | "b" | "elastic_rebalance" => Some(Self::ModeB),
            _ => None,
        }
    }
}

/// Top-level ADR 0005 cluster configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterConfig {
    #[serde(default)]
    pub mode: ClusterMode,
    #[serde(default = "default_soft_wired_gb")]
    pub soft_wired_gb: f64,
    #[serde(default = "default_hard_wired_gb")]
    pub hard_wired_gb: f64,
    #[serde(default = "default_proactive_evict_wired_gb")]
    pub proactive_evict_wired_gb: f64,
    #[serde(default = "default_heartbeat_interval_ms")]
    pub heartbeat_interval_ms: u64,
    #[serde(default = "default_evict_sweep_interval_ms")]
    pub evict_sweep_interval_ms: u64,
    #[serde(default = "default_pending_queue_capacity")]
    pub pending_queue_capacity: usize,
    #[serde(default = "default_load_wait_timeout_secs")]
    pub load_wait_timeout_secs: u64,
    #[serde(default = "default_scale_out_queue_depth")]
    pub scale_out_queue_depth: usize,
    #[serde(default = "default_scale_out_sustain_ms")]
    pub scale_out_sustain_ms: u64,
    #[serde(default = "default_contention_defer_ms")]
    pub contention_defer_ms: u64,
    #[serde(default = "default_contention_max_defer_ms")]
    pub contention_max_defer_ms: u64,
    #[serde(default = "default_video_contention_defer_ms")]
    pub video_contention_defer_ms: u64,
    #[serde(default = "default_video_contention_max_defer_ms")]
    pub video_contention_max_defer_ms: u64,
    /// Optional default model ID when an incoming request omits `model`.
    #[serde(default)]
    pub default_model: Option<String>,
    /// When `true`, ONLY models explicitly enabled (`enabled: true`) in this config
    /// file are exposed in `/v1/models` and permitted for inference across all routes.
    #[serde(default)]
    pub strict_models: bool,
    #[serde(default)]
    pub nodes: Vec<NodeConfig>,
    #[serde(default)]
    pub models: Vec<ModelPolicy>,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            mode: ClusterMode::ModeA,
            soft_wired_gb: DEFAULT_SOFT_WIRED_GB,
            hard_wired_gb: DEFAULT_HARD_WIRED_GB,
            proactive_evict_wired_gb: DEFAULT_PROACTIVE_EVICT_WIRED_GB,
            heartbeat_interval_ms: DEFAULT_HEARTBEAT_INTERVAL_MS,
            evict_sweep_interval_ms: DEFAULT_EVICT_SWEEP_INTERVAL_MS,
            pending_queue_capacity: DEFAULT_PENDING_QUEUE_CAPACITY,
            load_wait_timeout_secs: DEFAULT_LOAD_WAIT_TIMEOUT_SECS,
            scale_out_queue_depth: DEFAULT_SCALE_OUT_QUEUE_DEPTH,
            scale_out_sustain_ms: DEFAULT_SCALE_OUT_SUSTAIN_MS,
            contention_defer_ms: DEFAULT_CONTENTION_DEFER_MS,
            contention_max_defer_ms: DEFAULT_CONTENTION_MAX_DEFER_MS,
            video_contention_defer_ms: DEFAULT_VIDEO_CONTENTION_DEFER_MS,
            video_contention_max_defer_ms: DEFAULT_VIDEO_CONTENTION_MAX_DEFER_MS,
            default_model: None,
            strict_models: false,
            nodes: Vec::new(),
            models: Vec::new(),
        }
    }
}

/// Configuration for a single Mac Studio node managed by `ominix-node`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    pub node_id: String,
    /// Base URL of the per-node `ominix-node` HTTP daemon (e.g. `http://ms004:8090`).
    pub agent_url: String,
    /// Host/IP that `OminiX-API` uses to reach model workers spawned on this node.
    /// Defaults to the hostname extracted from `agent_url`.
    #[serde(default)]
    pub worker_host: Option<String>,
    #[serde(default = "default_total_mem_gb")]
    pub total_mem_gb: f64,
    #[serde(default)]
    pub soft_wired_gb: Option<f64>,
    #[serde(default)]
    pub hard_wired_gb: Option<f64>,
    #[serde(default = "default_port_range_start")]
    pub port_range_start: u16,
    #[serde(default = "default_port_range_end")]
    pub port_range_end: u16,
    #[serde(default)]
    pub token: Option<String>,
    #[serde(default)]
    pub roles: Vec<String>,
    /// True for dedicated elastic nodes (Mode B) that do not share a GPU with
    /// a pinned distributed LLM rank.
    #[serde(default)]
    pub dedicated_elastic: bool,
    /// Optional placement headroom penalty in GiB (e.g., for `ms001` which already
    /// runs `OminiX-API` + local ASR/TTS so elastic LLMs prefer `ms004`/`ms003`).
    #[serde(default)]
    pub preference_penalty_gb: f64,
}

impl NodeConfig {
    /// Resolve the host/IP used to connect to workers spawned on this node.
    pub fn resolved_worker_host(&self) -> String {
        if let Some(ref h) = self.worker_host {
            let trimmed = h.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        if let Ok(url) = reqwest::Url::parse(&self.agent_url) {
            if let Some(host) = url.host_str() {
                return host.to_string();
            }
        }
        "127.0.0.1".to_string()
    }

    pub fn effective_soft_wired_gb(&self, cluster: &ClusterConfig) -> f64 {
        self.soft_wired_gb.unwrap_or(cluster.soft_wired_gb)
    }

    pub fn effective_hard_wired_gb(&self, cluster: &ClusterConfig) -> f64 {
        self.hard_wired_gb.unwrap_or(cluster.hard_wired_gb)
    }
}

/// Pre-existing externally managed upstream (e.g., pinned `dsv41-serve` on `127.0.0.1:8013`).
/// Static upstreams are never started or stopped by `ominix-node`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticUpstream {
    pub replica_id: String,
    pub base_url: String,
    pub node_id: String,
    #[serde(default)]
    pub token: Option<String>,
    #[serde(default)]
    pub max_slots: Option<usize>,
}

/// Per-model placement, residency, scaling, and launch policy (ADR 0005 Decision 2 & 3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPolicy {
    pub model_id: String,
    /// Toggle whether this model is enabled (`true` by default). Setting `"enabled": false`
    /// hides it from `/v1/models` and rejects requests for it without deleting its config block.
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default = "default_modality")]
    pub modality: String,
    /// Optional explicit endpoint list advertised in `/v1/models` (defaults by modality if empty).
    #[serde(default)]
    pub endpoints: Vec<String>,
    /// Pinned models are never evicted by idle TTL or memory pressure.
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub min_replicas: usize,
    #[serde(default = "default_max_replicas")]
    pub max_replicas: usize,
    #[serde(default = "default_idle_ttl_secs")]
    pub idle_ttl_secs: u64,
    #[serde(default = "default_min_resident_secs")]
    pub min_resident_secs: u64,
    #[serde(default = "default_est_wired_gb")]
    pub est_wired_gb: f64,
    #[serde(default = "default_tp_size")]
    pub tp_size: usize,
    /// Command template executed by `ominix-node` to spawn an isolated worker process.
    /// Supports `{port}`, `{model_id}`, `{host}`, and `{node_id}` placeholders.
    #[serde(default)]
    pub launch_cmd: Vec<String>,
    #[serde(default)]
    pub launch_env: HashMap<String, String>,
    #[serde(default = "default_health_path")]
    pub health_path: String,
    #[serde(default = "default_startup_timeout_secs")]
    pub startup_timeout_secs: u64,
    #[serde(default = "default_max_slots")]
    pub max_slots: usize,
    #[serde(default)]
    pub scale_out_queue_depth: Option<usize>,
    #[serde(default)]
    pub scale_out_sustain_ms: Option<u64>,
    #[serde(default)]
    pub preferred_nodes: Vec<String>,
    /// Hard node allowlist: when non-empty, dynamic placement ONLY considers these `node_id`s.
    #[serde(default)]
    pub allowed_nodes: Vec<String>,
    #[serde(default)]
    pub static_upstreams: Vec<StaticUpstream>,
    /// Marks a distributed/primary LLM (e.g. `DeepSeek-V4.1-Flash` TP=4) whose active
    /// slots trigger Mode A contention-aware deferral for co-resident batch/background tasks.
    #[serde(default)]
    pub is_primary_distributed: bool,
    /// True if served locally via `OminiX-API`'s in-process `inference_tx` (e.g. ASR/TTS).
    #[serde(default)]
    pub local_in_process: bool,
    #[serde(default)]
    pub max_model_len: Option<u64>,
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    /// Supported accelerator architectures (`ascend | mlx | cuda | cpu`). Empty = any/default.
    #[serde(default)]
    pub supported_arch: Vec<String>,
    /// Latency / QoS class override (`realtime | interactive | batch`).
    #[serde(default)]
    pub latency_class: Option<String>,
    /// Optional LMKDN KV-Cache profile identifier (e.g. `"dsv41-mla-swa-nvfp4"`).
    #[serde(default)]
    pub kdn_profile_id: Option<String>,
    /// Explicit vision capability flag (also inferred dynamically from `/health` & `/v1/models`).
    #[serde(default)]
    pub vision: bool,
}

impl ModelPolicy {
    pub fn matches_model(&self, requested: &str) -> bool {
        self.model_id == requested || self.aliases.iter().any(|a| a == requested)
    }

    pub fn is_primary_llm(&self) -> bool {
        self.is_primary_distributed || self.tp_size > 1
    }

    pub fn effective_scale_out_queue_depth(&self, cluster: &ClusterConfig) -> usize {
        self.scale_out_queue_depth
            .unwrap_or(cluster.scale_out_queue_depth)
    }

    pub fn effective_scale_out_sustain_ms(&self, cluster: &ClusterConfig) -> u64 {
        self.scale_out_sustain_ms
            .unwrap_or(cluster.scale_out_sustain_ms)
    }

    pub fn endpoints_for_modality(&self) -> Vec<String> {
        if !self.endpoints.is_empty() {
            return self.endpoints.clone();
        }
        let defaults: &[&str] = match self.modality.as_str() {
            "asr" => &["/v1/audio/asr/qwen3", "/v1/audio/transcriptions"],
            "qwen3_tts" => {
                if self.model_id.to_ascii_lowercase().contains("base") {
                    &["/v1/audio/tts/clone"]
                } else {
                    &["/v1/audio/tts/qwen3"]
                }
            }
            "tts" => &["/v1/audio/speech", "/v1/oasp/ws"],
            "realtime_h3" | "h3" => &["/v1/realtime", "/v1/oasp/ws"],
            "ocr" => &["/v1/chat/completions", "/v1/vlm/completions", "/v1/files", "/v1/oasp/ws"],
            "image" | "image_gen" => &["/v1/images/generations"],
            "embed" | "embedding" => &["/v1/embeddings"],
            "vlm" => &[
                "/v1/chat/completions",
                "/v1/responses",
                "/v1/files",
                "/v1/oasp/ws",
            ],
            _ => &["/v1/chat/completions", "/v1/responses", "/v1/oasp/ws"],
        };
        defaults.iter().map(|s| (*s).to_string()).collect()
    }
}

impl ClusterConfig {
    /// Load cluster configuration from `OMINIX_CLUSTER_CONFIG` (inline JSON or
    /// JSON/TOML file path) and apply optional environment overrides.
    pub fn from_env() -> eyre::Result<Option<Self>> {
        let raw = match std::env::var("OMINIX_CLUSTER_CONFIG") {
            Ok(v) if !v.trim().is_empty() => v.trim().to_string(),
            _ => return Ok(None),
        };
        let mut cfg = Self::parse_path_or_inline(&raw)?;
        cfg.apply_env_overrides();
        cfg.validate().map_err(|e| eyre::eyre!(e))?;
        Ok(Some(cfg))
    }

    pub fn parse_path_or_inline(spec: &str) -> eyre::Result<Self> {
        let trimmed = spec.trim();
        if trimmed.starts_with('{') {
            return Ok(serde_json::from_str(trimmed)?);
        }
        let path = Path::new(trimmed);
        let content = std::fs::read_to_string(path).map_err(|e| {
            eyre::eyre!(
                "failed to read OMINIX_CLUSTER_CONFIG file '{}': {e}",
                path.display()
            )
        })?;
        Self::parse_content(&content, path.extension().and_then(|s| s.to_str()))
    }

    pub fn parse_content(content: &str, ext_hint: Option<&str>) -> eyre::Result<Self> {
        let ext = ext_hint.map(|e| e.to_ascii_lowercase());
        if ext.as_deref() == Some("toml") {
            return Ok(toml::from_str(content)?);
        }
        if ext.as_deref() == Some("json") || content.trim_start().starts_with('{') {
            return Ok(serde_json::from_str(content)?);
        }
        serde_json::from_str(content)
            .or_else(|json_err| {
                toml::from_str(content).map_err(|toml_err| {
                    eyre::eyre!(
                        "failed to parse cluster config as JSON ({json_err}) or TOML ({toml_err})"
                    )
                })
            })
    }

    pub fn apply_env_overrides(&mut self) {
        if let Ok(mode_str) = std::env::var("OMINIX_CLUSTER_MODE") {
            if let Some(m) = ClusterMode::parse_str(&mode_str) {
                self.mode = m;
            }
        }
        if let Ok(v) = std::env::var("OMINIX_CLUSTER_SOFT_WIRED_GB") {
            if let Ok(n) = v.trim().parse::<f64>() {
                self.soft_wired_gb = n;
            }
        }
        if let Ok(v) = std::env::var("OMINIX_CLUSTER_HARD_WIRED_GB") {
            if let Ok(n) = v.trim().parse::<f64>() {
                self.hard_wired_gb = n;
            }
        }
        if let Ok(v) = std::env::var("OMINIX_CLUSTER_POLL_INTERVAL_MS") {
            if let Ok(n) = v.trim().parse::<u64>() {
                self.heartbeat_interval_ms = n.max(100);
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.soft_wired_gb <= 0.0 || self.hard_wired_gb <= 0.0 {
            return Err("soft_wired_gb and hard_wired_gb must be positive".to_string());
        }
        if self.soft_wired_gb > self.hard_wired_gb {
            return Err(format!(
                "soft_wired_gb ({}) must be <= hard_wired_gb ({})",
                self.soft_wired_gb, self.hard_wired_gb
            ));
        }
        if self.pending_queue_capacity == 0 {
            return Err("pending_queue_capacity must be >= 1".to_string());
        }

        let mut node_ids = BTreeSet::new();
        for n in &self.nodes {
            if n.node_id.trim().is_empty() {
                return Err("node_id must not be empty".to_string());
            }
            if !node_ids.insert(n.node_id.clone()) {
                return Err(format!("duplicate node_id '{}'", n.node_id));
            }
            if n.port_range_start == 0 || n.port_range_start > n.port_range_end {
                return Err(format!(
                    "node '{}' has invalid port range {}..={}",
                    n.node_id, n.port_range_start, n.port_range_end
                ));
            }
            let soft = n.effective_soft_wired_gb(self);
            let hard = n.effective_hard_wired_gb(self);
            if soft > hard {
                return Err(format!(
                    "node '{}' soft_wired_gb ({soft}) > hard_wired_gb ({hard})",
                    n.node_id
                ));
            }
        }

        let mut model_ids = BTreeSet::new();
        for m in &self.models {
            if m.model_id.trim().is_empty() {
                return Err("model_id must not be empty".to_string());
            }
            if !model_ids.insert(m.model_id.clone()) {
                return Err(format!("duplicate model_id '{}'", m.model_id));
            }
            if !m.enabled {
                continue;
            }
            if m.max_replicas == 0 && m.static_upstreams.is_empty() && !m.local_in_process {
                return Err(format!(
                    "model '{}' has max_replicas=0 and no static_upstreams",
                    m.model_id
                ));
            }
            if m.min_replicas > m.max_replicas && m.static_upstreams.is_empty() {
                return Err(format!(
                    "model '{}' min_replicas ({}) > max_replicas ({})",
                    m.model_id, m.min_replicas, m.max_replicas
                ));
            }
            if m.tp_size == 0 {
                return Err(format!("model '{}' tp_size must be >= 1", m.model_id));
            }
            if m.static_upstreams.is_empty() && !m.local_in_process && m.launch_cmd.is_empty() {
                return Err(format!(
                    "dynamic model '{}' requires a non-empty launch_cmd",
                    m.model_id
                ));
            }
        }
        Ok(())
    }

    /// Find an **enabled** model policy matching `model_name` (canonical ID or alias).
    pub fn find_model_policy(&self, model_name: &str) -> Option<&ModelPolicy> {
        self.models
            .iter()
            .find(|m| m.enabled && m.matches_model(model_name))
    }

    /// Find any model policy (enabled or disabled) matching `model_name`.
    pub fn find_any_model_policy(&self, model_name: &str) -> Option<&ModelPolicy> {
        self.models.iter().find(|m| m.matches_model(model_name))
    }

    /// True if `model_name` is permitted by this config:
    /// - If explicitly declared in `models[]`, returns `policy.enabled`.
    /// - Otherwise returns `!self.strict_models`.
    pub fn is_model_allowed(&self, model_name: &str) -> bool {
        if let Some(p) = self.find_any_model_policy(model_name) {
            return p.enabled;
        }
        !self.strict_models
    }
}

fn default_true() -> bool {
    true
}

fn default_soft_wired_gb() -> f64 {
    DEFAULT_SOFT_WIRED_GB
}
fn default_hard_wired_gb() -> f64 {
    DEFAULT_HARD_WIRED_GB
}
fn default_proactive_evict_wired_gb() -> f64 {
    DEFAULT_PROACTIVE_EVICT_WIRED_GB
}
fn default_heartbeat_interval_ms() -> u64 {
    DEFAULT_HEARTBEAT_INTERVAL_MS
}
fn default_evict_sweep_interval_ms() -> u64 {
    DEFAULT_EVICT_SWEEP_INTERVAL_MS
}
fn default_pending_queue_capacity() -> usize {
    DEFAULT_PENDING_QUEUE_CAPACITY
}
fn default_load_wait_timeout_secs() -> u64 {
    DEFAULT_LOAD_WAIT_TIMEOUT_SECS
}
fn default_scale_out_queue_depth() -> usize {
    DEFAULT_SCALE_OUT_QUEUE_DEPTH
}
fn default_scale_out_sustain_ms() -> u64 {
    DEFAULT_SCALE_OUT_SUSTAIN_MS
}
fn default_contention_defer_ms() -> u64 {
    DEFAULT_CONTENTION_DEFER_MS
}
fn default_contention_max_defer_ms() -> u64 {
    DEFAULT_CONTENTION_MAX_DEFER_MS
}
fn default_video_contention_defer_ms() -> u64 {
    DEFAULT_VIDEO_CONTENTION_DEFER_MS
}
fn default_video_contention_max_defer_ms() -> u64 {
    DEFAULT_VIDEO_CONTENTION_MAX_DEFER_MS
}
fn default_total_mem_gb() -> f64 {
    256.0
}
fn default_port_range_start() -> u16 {
    8014
}
fn default_port_range_end() -> u16 {
    8080
}
fn default_modality() -> String {
    "llm".to_string()
}
fn default_max_replicas() -> usize {
    1
}
fn default_idle_ttl_secs() -> u64 {
    600
}
fn default_min_resident_secs() -> u64 {
    120
}
fn default_est_wired_gb() -> f64 {
    24.0
}
fn default_tp_size() -> usize {
    1
}
fn default_health_path() -> String {
    "/health".to_string()
}
fn default_startup_timeout_secs() -> u64 {
    60
}
fn default_max_slots() -> usize {
    8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_and_toml_cluster_configs_and_validates() {
        let json_cfg = r#"{
            "mode": "mode_a",
            "soft_wired_gb": 185.0,
            "hard_wired_gb": 200.0,
            "nodes": [
                {"node_id": "ms001", "agent_url": "http://10.145.201.210:8090", "preference_penalty_gb": 15.0},
                {"node_id": "ms004", "agent_url": "http://10.145.201.214:8090"}
            ],
            "models": [
                {
                    "model_id": "DeepSeek-V4.1-Flash",
                    "pinned": true,
                    "min_replicas": 1,
                    "max_replicas": 1,
                    "est_wired_gb": 115.0,
                    "tp_size": 4,
                    "static_upstreams": [
                        {"replica_id": "ds4f-tp4-0", "base_url": "http://127.0.0.1:8013", "node_id": "ms001"}
                    ]
                },
                {
                    "model_id": "Qwen4-35B-A3B-oQ4e-mtp",
                    "aliases": ["qwen4-35b"],
                    "pinned": false,
                    "min_replicas": 0,
                    "max_replicas": 2,
                    "idle_ttl_secs": 600,
                    "min_resident_secs": 120,
                    "est_wired_gb": 24.0,
                    "tp_size": 1,
                    "launch_cmd": ["qwen4-serve", "--port", "{port}"]
                }
            ]
        }"#;
        let parsed = ClusterConfig::parse_content(json_cfg, Some("json")).unwrap();
        parsed.validate().unwrap();
        assert_eq!(parsed.mode, ClusterMode::ModeA);
        assert_eq!(parsed.nodes.len(), 2);
        assert_eq!(parsed.nodes[1].resolved_worker_host(), "10.145.201.214");
        assert!(parsed.find_model_policy("qwen4-35b").is_some());
        assert!(parsed
            .find_model_policy("DeepSeek-V4.1-Flash")
            .unwrap()
            .is_primary_llm());

        let toml_cfg = r#"
mode = "mode_b"
soft_wired_gb = 185.0
hard_wired_gb = 200.0

[[nodes]]
node_id = "ms003"
agent_url = "http://ms003:8090"
dedicated_elastic = true

[[models]]
model_id = "Qwen4-35B-A3B"
pinned = false
min_replicas = 0
max_replicas = 2
idle_ttl_secs = 300
min_resident_secs = 120
est_wired_gb = 25.0
tp_size = 1
launch_cmd = ["qwen4-serve", "--port", "{port}"]
"#;
        let parsed_toml = ClusterConfig::parse_content(toml_cfg, Some("toml")).unwrap();
        parsed_toml.validate().unwrap();
        assert_eq!(parsed_toml.mode, ClusterMode::ModeB);
        assert!(parsed_toml.nodes[0].dedicated_elastic);
        assert_eq!(parsed_toml.models[0].idle_ttl_secs, 300);
    }

    #[test]
    fn rejects_invalid_guardrail_and_missing_launch_cmd() {
        let mut cfg = ClusterConfig::default();
        cfg.soft_wired_gb = 210.0;
        cfg.hard_wired_gb = 200.0;
        assert!(cfg.validate().is_err());

        let mut cfg2 = ClusterConfig::default();
        cfg2.models.push(ModelPolicy {
            model_id: "broken-dynamic".into(),
            enabled: true,
            aliases: vec![],
            modality: "llm".into(),
            endpoints: vec![],
            pinned: false,
            min_replicas: 0,
            max_replicas: 1,
            idle_ttl_secs: 60,
            min_resident_secs: 10,
            est_wired_gb: 20.0,
            tp_size: 1,
            launch_cmd: vec![],
            launch_env: HashMap::new(),
            health_path: "/health".into(),
            startup_timeout_secs: 30,
            max_slots: 4,
            scale_out_queue_depth: None,
            scale_out_sustain_ms: None,
            preferred_nodes: vec![],
            allowed_nodes: vec![],
            static_upstreams: vec![],
            is_primary_distributed: false,
            local_in_process: false,
            max_model_len: None,
            max_output_tokens: None,
            supported_arch: vec![],
            latency_class: None,
            kdn_profile_id: None,
            vision: false,
        });
        assert!(cfg2.validate().is_err());
    }

    #[test]
    fn enabled_flag_and_strict_models_gate_models_cleanly() {
        let json_cfg = r#"{
            "strict_models": true,
            "models": [
                {
                    "model_id": "DeepSeek-V4.1-Flash",
                    "enabled": true,
                    "aliases": ["deepseek-flash"],
                    "modality": "vlm",
                    "static_upstreams": [{"replica_id": "ds0", "base_url": "http://127.0.0.1:8013", "node_id": "ms001"}]
                },
                {
                    "model_id": "Qwen3.5-27B",
                    "enabled": false,
                    "aliases": ["qwen3.8-27b"],
                    "modality": "llm"
                },
                {
                    "model_id": "qwen3-asr",
                    "enabled": true,
                    "modality": "asr",
                    "local_in_process": true
                },
                {
                    "model_id": "qwen3-tts-base",
                    "enabled": false,
                    "modality": "qwen3_tts",
                    "local_in_process": true
                }
            ]
        }"#;
        let cfg = ClusterConfig::parse_content(json_cfg, Some("json")).unwrap();
        // Disabled model without launch_cmd still validates cleanly.
        cfg.validate().unwrap();
        assert!(cfg.find_model_policy("deepseek-flash").is_some());
        assert!(cfg.find_model_policy("Qwen3.5-27B").is_none());
        assert!(cfg.find_model_policy("qwen3.8-27b").is_none());
        assert!(cfg.is_model_allowed("DeepSeek-V4.1-Flash"));
        assert!(cfg.is_model_allowed("qwen3-asr"));
        assert!(!cfg.is_model_allowed("Qwen3.5-27B"));
        assert!(!cfg.is_model_allowed("qwen3.8-27b"));
        assert!(!cfg.is_model_allowed("qwen3-tts-base"));
        // Strict mode rejects undeclared legacy models.
        assert!(!cfg.is_model_allowed("gpt-sovits"));
        assert!(!cfg.is_model_allowed("glm-4.7-flash"));
    }
}

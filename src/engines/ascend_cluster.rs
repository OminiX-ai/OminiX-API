//! Huawei Ascend 8x910B / 2x8x910B (`OminiX-ds4f-ascend` pure-Rust CANN 9.3 &
//! `vLLM-Ascend`) cluster router, mode manager, and native `OASP/1.0-draft` adapter.
//!
//! Modeled after `OminiX-ds4f-cluster`'s low-latency vs. high-throughput serving
//! architecture and prefix-cache locality design, adapted for Atlas 800T A2
//! (`8x910B1` single-node and `2x8x910B1` dual-node RoCE/HCCS) running either
//! `OminiX-ds4f-ascend` (`dsv41-ascend-serve`, pure Rust + CANN 9.3) or `vLLM-Ascend`.
//!
//! Configuration environment variables (`OMINIX_DS4F_ASCEND_*` aliases auto-select
//! backend `ominix-ds4f-ascend`):
//! - `OMINIX_DS4F_ASCEND_UPSTREAMS` / `OMINIX_DS4F_ASCEND_URL` / `OMINIX_ASCEND_UPSTREAMS` /
//!   `OMINIX_ASCEND_UPSTREAM_URL` — comma-separated backend base URLs
//!   (e.g. `http://127.0.0.1:8000` or `http://172.16.0.87:8000,http://172.16.0.88:8000`).
//! - `OMINIX_ASCEND_BACKEND` — `ominix-ds4f-ascend` | `ascend-vllm` (auto-detected from
//!   `OMINIX_DS4F_ASCEND_*`, `ominix-ascend-ctl.sh`, or upstream `owned_by: ominix-ascend-rust`).
//! - `OMINIX_DS4F_ASCEND_TOPOLOGY` / `OMINIX_ASCEND_CLUSTER_TOPOLOGY` — `8x910b` | `2x8x910b`.
//! - `OMINIX_DS4F_ASCEND_MODE` / `OMINIX_ASCEND_MODE` — `perf` | `throughput` | `throughput-max` |
//!   `2node-colocated` | `2node-pd`.
//! - `OMINIX_DS4F_ASCEND_MODELS` / `OMINIX_ASCEND_MODELS` — optional comma-separated model allowlist
//!   (use with `OMINIX_RESPONSES_UPSTREAM_MODELS` for Option C dual-backend Ascend + DS4F-MLX routing).
//! - `OMINIX_DS4F_ASCEND_MODEL` / `OMINIX_ASCEND_MODEL` — optional default model ID.
//! - `OMINIX_DS4F_ASCEND_TOKEN` / `OMINIX_ASCEND_UPSTREAM_TOKEN` / `*_TOKEN_FILE` — Bearer token.
//! - `OMINIX_DS4F_ASCEND_CTL_SCRIPT` / `OMINIX_ASCEND_CTL_SCRIPT` — path to `ominix-ascend-ctl.sh`
//!   enabling live `POST /v1/ascend/mode` switching.
//! - `OMINIX_DS4F_ASCEND_MAX_SLOTS` / `OMINIX_ASCEND_MAX_SLOTS` — concurrency slot override.
//! - `OMINIX_ASCEND_ENGRAM_CPU_OFFLOAD` — `true` (default) / `false`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{Mutex, RwLock};
use tokio_stream::StreamExt;

use crate::chip::AscendHardware;
use crate::handlers::oasp::{ContextRecord, OASP_PROTOCOL_VERSION};
use crate::state::AppState;
use crate::types::{
    next_call_seq, next_response_id, responses_input_to_messages, responses_tools_to_chat,
    select_semantic_checkpoint, ChatMessage, FunctionCall, MessageContent, ResponseAnchor, Tool,
    ToolCall,
};

const MAX_AFFINITY_ENTRIES: usize = 16_384;
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn now_unix_s() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn estimate_messages_tokens(messages: &[ChatMessage]) -> u32 {
    let chars: usize = messages
        .iter()
        .map(|m| {
            m.content
                .as_ref()
                .map(|c| c.as_text().len())
                .unwrap_or(0)
                + m.reasoning_content.as_ref().map(|r| r.len()).unwrap_or(0)
                + m.tool_calls
                    .as_ref()
                    .map(|tcs| {
                        tcs.iter()
                            .map(|t| t.function.name.len() + t.function.arguments.len())
                            .sum()
                    })
                    .unwrap_or(0)
        })
        .sum();
    (chars / 4).max(1) as u32
}

/// Runtime backend engine serving the Ascend 8x910B / 2x8x910B cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AscendBackendKind {
    /// Pure-Rust + Ascend C (`dav-c220-vec`) CANN 9.3 engine (`OminiX-ds4f-ascend` / `dsv41-ascend-serve`).
    #[serde(rename = "ominix-ds4f-ascend")]
    OminiXDs4fAscend,
    /// Legacy Python `vLLM-Ascend` container runtime.
    #[serde(rename = "ascend-vllm")]
    AscendVllm,
}

impl AscendBackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OminiXDs4fAscend => "ominix-ds4f-ascend",
            Self::AscendVllm => "ascend-vllm",
        }
    }

    pub fn owned_by(self) -> &'static str {
        match self {
            Self::OminiXDs4fAscend => "ominix-ds4f-ascend",
            Self::AscendVllm => "ominix-ascend-vllm",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ominix-ds4f-ascend"
            | "ds4f-ascend"
            | "ominix-ascend"
            | "ominix-ascend-rust"
            | "pure-rust"
            | "rust" => Some(Self::OminiXDs4fAscend),
            "ascend-vllm" | "vllm-ascend" | "vllm" => Some(Self::AscendVllm),
            _ => None,
        }
    }
}

fn env_first(keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Supported Huawei Ascend Atlas 800T A2 cluster topologies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AscendTopology {
    /// Single Atlas 800T A2 server: 8x Ascend 910B1 (512 GiB HBM, HCCS full-mesh).
    #[serde(rename = "8x910b")]
    Single8x910B,
    /// Dual Atlas 800T A2 nodes: 2x 8x Ascend 910B1 (1024 GiB HBM, HCCS + RoCE).
    #[serde(rename = "2x8x910b")]
    Dual2x8x910B,
}

impl AscendTopology {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Single8x910B => "8x910b",
            Self::Dual2x8x910B => "2x8x910b",
        }
    }

    pub fn expected_npus(self) -> usize {
        match self {
            Self::Single8x910B => 8,
            Self::Dual2x8x910B => 16,
        }
    }

    pub fn expected_nodes(self) -> usize {
        match self {
            Self::Single8x910B => 1,
            Self::Dual2x8x910B => 2,
        }
    }

    pub fn interconnect(self) -> &'static str {
        match self {
            Self::Single8x910B => "HCCS full-mesh (intra-node)",
            Self::Dual2x8x910B => "HCCS intra-node + 200GbE RoCE inter-node",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "8x910b" | "1x8x910b" | "single" | "single-node" | "a2-8" => Some(Self::Single8x910B),
            "2x8x910b" | "16x910b" | "dual" | "dual-node" | "2node" | "a2-16" => {
                Some(Self::Dual2x8x910B)
            }
            _ => None,
        }
    }
}

/// Operating modes matching `dsv41-ctl.sh` and `OminiX-ds4f-cluster`'s
/// low-latency vs. high-throughput trade-off profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AscendClusterMode {
    /// Single-node 8x910B1 low-latency baseline: DP1 / TP8 / EP8 + DSpark MTP=5.
    #[serde(rename = "perf")]
    Perf,
    /// Single-node 8x910B1 balanced high-throughput baseline: DP2 / TP4 / EP8.
    #[serde(rename = "throughput")]
    Throughput,
    /// Single-node 8x910B1 max-batch high-throughput baseline: DP8 / TP1 / EP8.
    #[serde(rename = "throughput-max")]
    ThroughputMax,
    /// Dual-node 2x8x910B1 colocated serving: DP2 / TP8 / EP16 across 16 NPUs.
    #[serde(rename = "2node-colocated")]
    TwoNodeColocated,
    /// Dual-node 2x8x910B1 Prefill/Decode disaggregated (1P1D) with KV transfer.
    #[serde(rename = "2node-pd")]
    TwoNodePd,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModeSpec {
    pub mode: &'static str,
    pub profile: &'static str,
    pub topology: &'static str,
    pub dp_size: u32,
    pub tp_size: u32,
    pub ep_size: u32,
    pub npus_required: u32,
    pub nodes_required: u32,
    pub default_max_slots: usize,
    pub description: &'static str,
}

impl AscendClusterMode {
    pub const ALL: &'static [Self] = &[
        Self::Perf,
        Self::Throughput,
        Self::ThroughputMax,
        Self::TwoNodeColocated,
        Self::TwoNodePd,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Perf => "perf",
            Self::Throughput => "throughput",
            Self::ThroughputMax => "throughput-max",
            Self::TwoNodeColocated => "2node-colocated",
            Self::TwoNodePd => "2node-pd",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "perf" | "performance" | "low-latency" | "low_latency" | "speed" | "tp8" => {
                Some(Self::Perf)
            }
            "throughput" | "high-throughput" | "high_throughput" | "dp2tp4" => {
                Some(Self::Throughput)
            }
            "throughput-max" | "throughput_max" | "max-throughput" | "dp8tp1" => {
                Some(Self::ThroughputMax)
            }
            "2node-colocated" | "2node_colocated" | "dual-colocated" | "ep16" => {
                Some(Self::TwoNodeColocated)
            }
            "2node-pd" | "2node_pd" | "1p1d" | "pd" | "disaggregated" => Some(Self::TwoNodePd),
            _ => None,
        }
    }

    pub fn spec(self) -> ModeSpec {
        match self {
            Self::Perf => ModeSpec {
                mode: "perf",
                profile: "low_latency",
                topology: "8x910b",
                dp_size: 1,
                tp_size: 8,
                ep_size: 8,
                npus_required: 8,
                nodes_required: 1,
                default_max_slots: 16,
                description: "High-speed single-node baseline (DP1/TP8/EP8, DSpark MTP=5, FULL_DECODE_ONLY ACLGraph)",
            },
            Self::Throughput => ModeSpec {
                mode: "throughput",
                profile: "high_throughput",
                topology: "8x910b",
                dp_size: 2,
                tp_size: 4,
                ep_size: 8,
                npus_required: 8,
                nodes_required: 1,
                default_max_slots: 64,
                description: "Balanced high-throughput single-node baseline (DP2/TP4/EP8, 2x KV cache replicas)",
            },
            Self::ThroughputMax => ModeSpec {
                mode: "throughput-max",
                profile: "high_throughput_max",
                topology: "8x910b",
                dp_size: 8,
                tp_size: 1,
                ep_size: 8,
                npus_required: 8,
                nodes_required: 1,
                default_max_slots: 128,
                description: "Peak batch-throughput single-node mode (DP8/TP1/EP8, 8x MLA DP replicas)",
            },
            Self::TwoNodeColocated => ModeSpec {
                mode: "2node-colocated",
                profile: "low_latency_2node",
                topology: "2x8x910b",
                dp_size: 2,
                tp_size: 8,
                ep_size: 16,
                npus_required: 16,
                nodes_required: 2,
                default_max_slots: 64,
                description: "Dual-node 2x8x910B colocated EP16 (DP2/TP8/EP16 across 16 NPUs over RoCE)",
            },
            Self::TwoNodePd => ModeSpec {
                mode: "2node-pd",
                profile: "disaggregated_pd",
                topology: "2x8x910b",
                dp_size: 2,
                tp_size: 4,
                ep_size: 8,
                npus_required: 16,
                nodes_required: 2,
                default_max_slots: 96,
                description: "Dual-node 2x8x910B disaggregated 1P1D (Node0 Prefill DP1/TP8 + Node1 Decode DP2/TP4)",
            },
        }
    }

    pub fn is_dual_node(self) -> bool {
        matches!(self, Self::TwoNodeColocated | Self::TwoNodePd)
    }
}

/// Parsed subset of vLLM-Ascend Prometheus `/metrics`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct VllmMetrics {
    pub reachable: bool,
    pub num_requests_running: u64,
    pub num_requests_waiting: u64,
    pub kv_cache_usage_ratio: f64,
    pub prefix_cache_hits_total: f64,
    pub prefix_cache_queries_total: f64,
    pub prefix_cache_hit_rate: f64,
}

impl VllmMetrics {
    /// Parse Prometheus text format emitted by vLLM / vLLM-Ascend `/metrics`.
    pub fn parse_prometheus(body: &str) -> Self {
        let mut running = 0.0f64;
        let mut waiting = 0.0f64;
        let mut kv_sum = 0.0f64;
        let mut kv_samples = 0u64;
        let mut hits = 0.0f64;
        let mut queries = 0.0f64;

        for raw_line in body.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(metric_full) = parts.next() else {
                continue;
            };
            let Some(val_str) = parts.next() else {
                continue;
            };
            let Ok(val) = val_str.parse::<f64>() else {
                continue;
            };
            if !val.is_finite() {
                continue;
            }
            let metric_name = metric_full
                .split_once('{')
                .map(|(name, _)| name)
                .unwrap_or(metric_full);

            match metric_name {
                "vllm:num_requests_running" => running += val,
                "vllm:num_requests_waiting" => waiting += val,
                "vllm:kv_cache_usage_perc" | "vllm:gpu_cache_usage_perc" => {
                    kv_sum += val;
                    kv_samples += 1;
                }
                "vllm:prefix_cache_hits_total"
                | "vllm:prefix_cache_hits"
                | "vllm:gpu_prefix_cache_hits_total" => hits += val,
                "vllm:prefix_cache_queries_total"
                | "vllm:prefix_cache_queries"
                | "vllm:gpu_prefix_cache_queries_total" => queries += val,
                _ => {}
            }
        }

        let kv_ratio = if kv_samples > 0 {
            (kv_sum / kv_samples as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let hit_rate = if queries > 0.0 {
            (hits / queries).clamp(0.0, 1.0)
        } else {
            0.0
        };

        Self {
            reachable: true,
            num_requests_running: running.max(0.0).round() as u64,
            num_requests_waiting: waiting.max(0.0).round() as u64,
            kv_cache_usage_ratio: kv_ratio,
            prefix_cache_hits_total: hits,
            prefix_cache_queries_total: queries,
            prefix_cache_hit_rate: hit_rate,
        }
    }
}

/// One upstream `vLLM-Ascend` replica endpoint (single 8x910B server or one node/role of 2x8x910B).
pub struct AscendReplica {
    pub id: String,
    pub base_url: String,
    pub role: String,
    pub in_flight: Arc<AtomicUsize>,
    pub total_requests: Arc<AtomicU64>,
}

impl AscendReplica {
    fn api_root(&self) -> &str {
        self.base_url
            .strip_suffix("/v1/chat/completions")
            .or_else(|| self.base_url.strip_suffix("/v1/responses"))
            .or_else(|| self.base_url.strip_suffix("/v1"))
            .unwrap_or(&self.base_url)
            .trim_end_matches('/')
    }
}

struct ReplicaInflightGuard(Arc<AtomicUsize>);
impl ReplicaInflightGuard {
    fn acquire(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(counter))
    }
}
impl Drop for ReplicaInflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Multi-replica Ascend `8x910b` / `2x8x910b` cluster router & OASP/1.0 adapter.
pub struct AscendClusterRouter {
    client: reqwest::Client,
    replicas: Vec<Arc<AscendReplica>>,
    backend: AscendBackendKind,
    backend_explicit: bool,
    topology: AscendTopology,
    active_mode: RwLock<AscendClusterMode>,
    mode_switch_lock: Mutex<()>,
    token: Option<String>,
    allowed_models: Option<BTreeSet<String>>,
    configured_default_model: Option<String>,
    discovered_model: RwLock<Option<String>>,
    ctl_script: Option<PathBuf>,
    max_slots_override: Option<usize>,
    engram_cpu_offload: bool,
    max_model_len: u64,
    max_output_tokens: u64,
    /// Sticky session affinity: `ctx_id` / `previous_response_id` / `session_id` -> replica idx.
    affinity: RwLock<HashMap<String, usize>>,
    /// Native engine OASP context mapping: gateway `ctx_id` / `anchor_id` -> `(replica_idx, engine_ctx_id)`.
    engine_ctx_ids: RwLock<HashMap<String, (usize, String)>>,
    rr_cursor: AtomicUsize,
}

impl AscendClusterRouter {
    /// Load from environment if `OMINIX_DS4F_ASCEND_UPSTREAMS`, `OMINIX_DS4F_ASCEND_URL`,
    /// `OMINIX_ASCEND_UPSTREAMS`, or `OMINIX_ASCEND_UPSTREAM_URL` is set.
    pub fn from_env() -> eyre::Result<Option<Self>> {
        let ds4f_alias_used =
            env_first(&["OMINIX_DS4F_ASCEND_UPSTREAMS", "OMINIX_DS4F_ASCEND_URL"]).is_some();
        let raw_urls = env_first(&[
            "OMINIX_DS4F_ASCEND_UPSTREAMS",
            "OMINIX_DS4F_ASCEND_URL",
            "OMINIX_ASCEND_UPSTREAMS",
            "OMINIX_ASCEND_UPSTREAM_URL",
        ]);
        let Some(raw_urls) = raw_urls else {
            return Ok(None);
        };

        let urls: Vec<String> = raw_urls
            .split(',')
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if urls.is_empty() {
            return Ok(None);
        }

        let explicit_mode = env_first(&["OMINIX_DS4F_ASCEND_MODE", "OMINIX_ASCEND_MODE"])
            .map(|s| {
                AscendClusterMode::parse(&s).ok_or_else(|| {
                    eyre::eyre!(
                        "Invalid OMINIX_ASCEND_MODE {:?}; expected one of: perf, throughput, throughput-max, 2node-colocated, 2node-pd",
                        s
                    )
                })
            })
            .transpose()?;

        let explicit_topology = env_first(&[
            "OMINIX_DS4F_ASCEND_TOPOLOGY",
            "OMINIX_ASCEND_CLUSTER_TOPOLOGY",
        ])
        .map(|s| {
            AscendTopology::parse(&s).ok_or_else(|| {
                eyre::eyre!(
                    "Invalid OMINIX_ASCEND_CLUSTER_TOPOLOGY {:?}; expected 8x910b or 2x8x910b",
                    s
                )
            })
        })
        .transpose()?;

        let topology = explicit_topology.unwrap_or_else(|| {
            if urls.len() >= 2 || explicit_mode.is_some_and(AscendClusterMode::is_dual_node) {
                AscendTopology::Dual2x8x910B
            } else {
                AscendTopology::Single8x910B
            }
        });
        let active_mode = explicit_mode.unwrap_or(match topology {
            AscendTopology::Single8x910B => AscendClusterMode::Perf,
            AscendTopology::Dual2x8x910B => AscendClusterMode::TwoNodeColocated,
        });

        let token = env_first(&["OMINIX_DS4F_ASCEND_TOKEN", "OMINIX_ASCEND_UPSTREAM_TOKEN"])
            .or_else(|| {
                env_first(&[
                    "OMINIX_DS4F_ASCEND_TOKEN_FILE",
                    "OMINIX_ASCEND_UPSTREAM_TOKEN_FILE",
                ])
                .and_then(|p| std::fs::read_to_string(p).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            });

        let allowed_models = env_first(&["OMINIX_DS4F_ASCEND_MODELS", "OMINIX_ASCEND_MODELS"])
            .map(|raw| {
                raw.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect::<BTreeSet<_>>()
            })
            .filter(|set| !set.is_empty());

        let configured_default_model =
            env_first(&["OMINIX_DS4F_ASCEND_MODEL", "OMINIX_ASCEND_MODEL"]);

        let ctl_script =
            env_first(&["OMINIX_DS4F_ASCEND_CTL_SCRIPT", "OMINIX_ASCEND_CTL_SCRIPT"])
                .map(PathBuf::from);

        let explicit_backend = env_first(&["OMINIX_ASCEND_BACKEND"])
            .map(|s| {
                AscendBackendKind::parse(&s).ok_or_else(|| {
                    eyre::eyre!(
                        "Invalid OMINIX_ASCEND_BACKEND {:?}; expected ominix-ds4f-ascend or ascend-vllm",
                        s
                    )
                })
            })
            .transpose()?;
        let ctl_looks_rust = ctl_script
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .is_some_and(|name| {
                let lower = name.to_ascii_lowercase();
                lower.contains("ominix-ascend") || lower.contains("ds4f-ascend")
            });
        let backend_explicit = explicit_backend.is_some();
        let backend = explicit_backend.unwrap_or(if ds4f_alias_used || ctl_looks_rust {
            AscendBackendKind::OminiXDs4fAscend
        } else {
            AscendBackendKind::AscendVllm
        });

        let max_slots_override =
            env_first(&["OMINIX_DS4F_ASCEND_MAX_SLOTS", "OMINIX_ASCEND_MAX_SLOTS"])
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n >= 1);

        let engram_cpu_offload = std::env::var("OMINIX_ASCEND_ENGRAM_CPU_OFFLOAD")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(true);

        let timeout_secs = std::env::var("OMINIX_ASCEND_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1_800);

        let max_model_len = std::env::var("OMINIX_MAX_MODEL_LEN")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(131_072);

        let max_output_tokens = std::env::var("OMINIX_MAX_OUTPUT_TOKENS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(65_536);

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(timeout_secs))
            .no_proxy()
            .build()?;

        let replicas: Vec<Arc<AscendReplica>> = urls
            .into_iter()
            .enumerate()
            .map(|(idx, base_url)| {
                let role = if active_mode == AscendClusterMode::TwoNodePd {
                    if idx == 0 { "prefill" } else { "decode" }
                } else {
                    "colocated"
                }
                .to_string();
                Arc::new(AscendReplica {
                    id: format!("ascend-{}-{idx}", topology.as_str()),
                    base_url,
                    role,
                    in_flight: Arc::new(AtomicUsize::new(0)),
                    total_requests: Arc::new(AtomicU64::new(0)),
                })
            })
            .collect();

        Ok(Some(Self {
            client,
            replicas,
            backend,
            backend_explicit,
            topology,
            active_mode: RwLock::new(active_mode),
            mode_switch_lock: Mutex::new(()),
            token,
            allowed_models,
            configured_default_model,
            discovered_model: RwLock::new(None),
            ctl_script,
            max_slots_override,
            engram_cpu_offload,
            max_model_len,
            max_output_tokens,
            affinity: RwLock::new(HashMap::new()),
            engine_ctx_ids: RwLock::new(HashMap::new()),
            rr_cursor: AtomicUsize::new(0),
        }))
    }

    /// Construct a router programmatically (primarily for unit & integration tests).
    #[cfg(test)]
    pub fn for_test(
        urls: Vec<String>,
        topology: AscendTopology,
        mode: AscendClusterMode,
        default_model: Option<String>,
    ) -> Self {
        Self::for_test_with_backend(
            urls,
            AscendBackendKind::AscendVllm,
            topology,
            mode,
            default_model,
            None,
        )
    }

    #[cfg(test)]
    pub fn for_test_with_backend(
        urls: Vec<String>,
        backend: AscendBackendKind,
        topology: AscendTopology,
        mode: AscendClusterMode,
        default_model: Option<String>,
        allowed_models: Option<BTreeSet<String>>,
    ) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(60))
            .no_proxy()
            .build()
            .expect("reqwest client");
        let replicas = urls
            .into_iter()
            .enumerate()
            .map(|(idx, base_url)| {
                Arc::new(AscendReplica {
                    id: format!("ascend-{}-{idx}", topology.as_str()),
                    base_url,
                    role: "colocated".to_string(),
                    in_flight: Arc::new(AtomicUsize::new(0)),
                    total_requests: Arc::new(AtomicU64::new(0)),
                })
            })
            .collect();
        Self {
            client,
            replicas,
            backend,
            backend_explicit: true,
            topology,
            active_mode: RwLock::new(mode),
            mode_switch_lock: Mutex::new(()),
            token: None,
            allowed_models,
            configured_default_model: default_model,
            discovered_model: RwLock::new(None),
            ctl_script: None,
            max_slots_override: None,
            engram_cpu_offload: true,
            max_model_len: 131_072,
            max_output_tokens: 65_536,
            affinity: RwLock::new(HashMap::new()),
            engine_ctx_ids: RwLock::new(HashMap::new()),
            rr_cursor: AtomicUsize::new(0),
        }
    }

    pub fn backend_kind(&self) -> AscendBackendKind {
        self.backend
    }

    pub fn backend_str(&self) -> &'static str {
        self.backend.as_str()
    }

    pub fn topology(&self) -> AscendTopology {
        self.topology
    }

    pub async fn active_mode(&self) -> AscendClusterMode {
        *self.active_mode.read().await
    }

    pub fn replica_urls(&self) -> Vec<String> {
        self.replicas.iter().map(|r| r.base_url.clone()).collect()
    }

    pub fn routes_model(&self, model: &str) -> bool {
        if model.is_empty() || model == "default" {
            return true;
        }
        match &self.allowed_models {
            Some(set) => set.contains(model),
            None => true,
        }
    }

    pub async fn max_slots_per_replica(&self) -> usize {
        if let Some(n) = self.max_slots_override {
            return n;
        }
        self.active_mode().await.spec().default_max_slots
    }

    /// Select a sticky replica by affinity key (e.g. `ctx_id`, `previous_response_id`,
    /// `prompt_cache_key`, or `x-session-id`), falling back to least-loaded round-robin.
    pub async fn select_replica(&self, affinity_key: Option<&str>) -> (usize, Arc<AscendReplica>) {
        if self.replicas.len() == 1 {
            return (0, Arc::clone(&self.replicas[0]));
        }
        if let Some(key) = affinity_key.filter(|k| !k.is_empty()) {
            if let Some(&idx) = self.affinity.read().await.get(key) {
                if let Some(rep) = self.replicas.get(idx) {
                    return (idx, Arc::clone(rep));
                }
            }
        }

        // Least in-flight with round-robin tie-breaking across replicas.
        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % self.replicas.len();
        let mut best_idx = start;
        let mut best_load = usize::MAX;
        for offset in 0..self.replicas.len() {
            let idx = (start + offset) % self.replicas.len();
            let load = self.replicas[idx].in_flight.load(Ordering::Relaxed);
            if load < best_load {
                best_load = load;
                best_idx = idx;
            }
        }

        if let Some(key) = affinity_key.filter(|k| !k.is_empty()) {
            self.bind_affinity(key, best_idx).await;
        }
        (best_idx, Arc::clone(&self.replicas[best_idx]))
    }

    pub async fn bind_affinity(&self, key: &str, replica_idx: usize) {
        if key.is_empty() || replica_idx >= self.replicas.len() {
            return;
        }
        let mut map = self.affinity.write().await;
        if map.len() >= MAX_AFFINITY_ENTRIES && !map.contains_key(key) {
            map.clear();
        }
        map.insert(key.to_string(), replica_idx);
    }

    pub fn replica_index_by_id(&self, replica_id: &str) -> Option<usize> {
        self.replicas.iter().position(|r| r.id == replica_id)
    }

    fn apply_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(tok) => req.header(AUTHORIZATION, format!("Bearer {tok}")),
            None => req,
        }
    }

    /// Probe `/health` on one replica.
    pub async fn probe_replica_health(&self, replica: &AscendReplica) -> bool {
        let url = format!("{}/health", replica.api_root());
        let req = self.apply_auth(self.client.get(url).timeout(PROBE_TIMEOUT));
        req.send().await.is_ok_and(|r| r.status().is_success())
    }

    /// Scrape live Prometheus `/metrics` from one vLLM-Ascend replica.
    pub async fn scrape_replica_metrics(&self, replica: &AscendReplica) -> VllmMetrics {
        let url = format!("{}/metrics", replica.api_root());
        let req = self.apply_auth(self.client.get(url).timeout(PROBE_TIMEOUT));
        let Ok(resp) = req.send().await else {
            return VllmMetrics::default();
        };
        if !resp.status().is_success() {
            return VllmMetrics::default();
        }
        match resp.text().await {
            Ok(body) => VllmMetrics::parse_prometheus(&body),
            Err(_) => VllmMetrics::default(),
        }
    }

    /// Fetch `/v1/models` from the first healthy replica and cache the primary model ID.
    pub async fn fetch_upstream_models(&self) -> Option<Value> {
        for rep in &self.replicas {
            let url = format!("{}/v1/models", rep.api_root());
            let req = self.apply_auth(self.client.get(url).timeout(Duration::from_secs(5)));
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        if let Some(first_id) = val
                            .pointer("/data/0/id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            *self.discovered_model.write().await = Some(first_id.to_string());
                        }
                        return Some(val);
                    }
                }
            }
        }
        None
    }

    /// Resolve a requested model name (`""` or `"default"` -> configured or discovered model).
    pub async fn resolve_model(&self, requested: &str) -> String {
        if !requested.is_empty() && requested != "default" {
            return requested.to_string();
        }
        if let Some(ref m) = self.configured_default_model {
            return m.clone();
        }
        if let Some(ref m) = *self.discovered_model.read().await {
            return m.clone();
        }
        let _ = self.fetch_upstream_models().await;
        if let Some(ref m) = *self.discovered_model.read().await {
            return m.clone();
        }
        "DeepSeek-V4.1-Flash".to_string()
    }

    /// Check overall cluster readiness (`GET /readyz`).
    pub async fn readiness_summary(&self) -> (bool, Value) {
        let mut replica_states = Vec::with_capacity(self.replicas.len());
        let mut healthy_count = 0usize;
        for rep in &self.replicas {
            let ok = self.probe_replica_health(rep).await;
            if ok {
                healthy_count += 1;
            }
            replica_states.push(json!({
                "id": rep.id,
                "url": rep.base_url,
                "role": rep.role,
                "healthy": ok,
                "in_flight": rep.in_flight.load(Ordering::Relaxed),
            }));
        }
        let mode = self.active_mode().await;
        let ready = healthy_count > 0;
        let summary = json!({
            "configured": true,
            "ready": ready,
            "backend": self.backend.as_str(),
            "topology": self.topology.as_str(),
            "mode": mode.as_str(),
            "healthy_replicas": healthy_count,
            "total_replicas": self.replicas.len(),
            "replicas": replica_states,
        });
        (ready, summary)
    }

    /// Build enriched `/v1/models` entries + `machine` metadata block (mirroring `OminiX-ds4f-cluster`).
    pub async fn models_and_machine(&self) -> (Vec<Value>, Value) {
        let mode = self.active_mode().await;
        let spec = mode.spec();
        let hw = tokio::task::spawn_blocking(AscendHardware::detect)
            .await
            .ok()
            .flatten();

        let mut effective_backend = self.backend;
        let mut models = Vec::new();
        let mut seen = HashSet::new();
        if let Some(val) = self.fetch_upstream_models().await {
            if let Some(items) = val.get("data").and_then(Value::as_array) {
                for item in items {
                    let mut obj = item.clone();
                    if let Some(id) = obj.get("id").and_then(Value::as_str) {
                        if let Some(ref allowed) = self.allowed_models {
                            if !allowed.contains(id) {
                                continue;
                            }
                        }
                        seen.insert(id.to_string());
                    }
                    if !self.backend_explicit
                        && obj
                            .get("owned_by")
                            .and_then(Value::as_str)
                            .is_some_and(|o| o.contains("ominix-ascend") || o.contains("ds4f-ascend"))
                    {
                        effective_backend = AscendBackendKind::OminiXDs4fAscend;
                    }
                    if let Some(map) = obj.as_object_mut() {
                        let upstream_len = map
                            .get("max_model_len")
                            .and_then(Value::as_u64)
                            .unwrap_or(self.max_model_len);
                        map.entry("max_model_len").or_insert_with(|| json!(upstream_len));
                        map.entry("context_length").or_insert_with(|| json!(upstream_len));
                        map.entry("max_output_tokens")
                            .or_insert_with(|| json!(self.max_output_tokens));
                        map.insert("backend".to_string(), json!(effective_backend.as_str()));
                        map.insert("topology".to_string(), json!(self.topology.as_str()));
                        map.insert("mode".to_string(), json!(mode.as_str()));
                        map.insert("loaded".to_string(), json!(true));
                        map.entry("endpoints").or_insert_with(|| {
                            json!([
                                "/v1/chat/completions",
                                "/v1/responses",
                                "/v1/oasp/ws",
                                "/v1/ascend/cluster"
                            ])
                        });
                    }
                    models.push(obj);
                }
            }
        }

        // Also expose configured default model alias if explicitly set and not already listed.
        if let Some(ref alias) = self.configured_default_model {
            let allowed_ok = self
                .allowed_models
                .as_ref()
                .map_or(true, |set| set.contains(alias));
            if allowed_ok && !seen.contains(alias) {
                models.push(json!({
                    "id": alias,
                    "object": "model",
                    "created": now_unix_s(),
                    "owned_by": effective_backend.owned_by(),
                    "backend": effective_backend.as_str(),
                    "topology": self.topology.as_str(),
                    "mode": mode.as_str(),
                    "loaded": !seen.is_empty(),
                    "max_model_len": self.max_model_len,
                    "context_length": self.max_model_len,
                    "max_output_tokens": self.max_output_tokens,
                    "endpoints": ["/v1/chat/completions", "/v1/responses", "/v1/oasp/ws"],
                }));
            }
        }

        let machine = json!({
            "joined": !models.is_empty(),
            "backend": effective_backend.as_str(),
            "topology": self.topology.as_str(),
            "mode": mode.as_str(),
            "profile": spec.profile,
            "parallelism": {
                "dp": spec.dp_size,
                "tp": spec.tp_size,
                "ep": spec.ep_size,
            },
            "interconnect": self.topology.interconnect(),
            "engram_cpu_offload": self.engram_cpu_offload,
            "expected_nodes": self.topology.expected_nodes(),
            "expected_npus": self.topology.expected_npus(),
            "local_npu_chip": hw.as_ref().map(|h| h.chip_name.as_str()).unwrap_or("910B1"),
            "local_npu_count": hw.as_ref().map(|h| h.card_count).unwrap_or(0),
            "local_hbm_total_mb": hw.as_ref().map(|h| h.total_hbm_mb).unwrap_or(0),
            "local_hbm_used_mb": hw.as_ref().map(|h| h.used_hbm_mb).unwrap_or(0),
        });

        (models, machine)
    }

    /// Build live ADR 0003 `engine/state` JSON + `GET /v1/oasp/state` payload from
    /// vLLM-Ascend `/metrics` and `npu-smi`.
    pub async fn build_oasp_engine_state(&self, state: &AppState) -> Value {
        let mode = self.active_mode().await;
        let spec = mode.spec();
        let max_slots = self.max_slots_per_replica().await;
        let primary_model = self.resolve_model("default").await;
        let ctx_count = state.oasp_runtime.contexts.read().await.len();
        let stored_responses = state.response_store.read().await.len();
        let hw = tokio::task::spawn_blocking(AscendHardware::detect)
            .await
            .ok()
            .flatten();

        let mut replicas_json = Vec::with_capacity(self.replicas.len());
        let mut total_active = 0u64;
        let mut total_waiting = 0u64;
        let mut total_max_slots = 0u64;

        for rep in &self.replicas {
            let m = self.scrape_replica_metrics(rep).await;
            let local_inflight = rep.in_flight.load(Ordering::Relaxed) as u64;
            let active = m.num_requests_running.max(local_inflight);
            total_active += active;
            total_waiting += m.num_requests_waiting;
            total_max_slots += max_slots as u64;

            let base_ttft = match mode {
                AscendClusterMode::Perf | AscendClusterMode::TwoNodeColocated => 55u64,
                AscendClusterMode::TwoNodePd => 45u64,
                AscendClusterMode::Throughput => 90u64,
                AscendClusterMode::ThroughputMax => 140u64,
            };
            let queue_penalty = m.num_requests_waiting.saturating_mul(40);

            replicas_json.push(json!({
                "id": rep.id,
                "url": rep.base_url,
                "role": rep.role,
                "backend": self.backend.as_str(),
                "topology": self.topology.as_str(),
                "mode": mode.as_str(),
                "models": [primary_model],
                "context_window": self.max_model_len,
                "active_slots": active,
                "max_slots": max_slots,
                "waiting_count": m.num_requests_waiting,
                "prefill_queue_tokens": 0,
                "starvation_policy": "wrr_floor",
                "preemption_mode": "pause_in_slot",
                "estimated_ttft_ms": {
                    "interactive": base_ttft + queue_penalty,
                    "control": base_ttft + queue_penalty,
                    "agent": base_ttft + 40 + queue_penalty,
                    "batch": base_ttft + 150 + queue_penalty,
                    "background": base_ttft + 250 + queue_penalty,
                },
                "kv_occupancy": {
                    "l1_ratio": m.kv_cache_usage_ratio,
                    "hbm_usage_ratio": hw.as_ref().map(AscendHardware::hbm_usage_ratio).unwrap_or(0.0),
                    "hbm_used_mb": hw.as_ref().map(|h| h.used_hbm_mb).unwrap_or(0),
                    "hbm_total_mb": hw.as_ref().map(|h| h.total_hbm_mb).unwrap_or(0),
                    "engram_cpu_offload": self.engram_cpu_offload,
                },
                "counters": {
                    "requests_total": rep.total_requests.load(Ordering::Relaxed),
                    "prefix_cache_hits_total": m.prefix_cache_hits_total,
                    "prefix_cache_queries_total": m.prefix_cache_queries_total,
                    "prefix_cache_hit_rate": m.prefix_cache_hit_rate,
                },
                "stored_contexts": ctx_count,
                "stored_responses": stored_responses,
                "reachable": m.reachable,
                "overload": active >= max_slots as u64,
            }));
        }

        json!({
            "protocol": OASP_PROTOCOL_VERSION,
            "ts_ms": now_ms(),
            "engine_epoch_id": state.oasp_runtime.engine_epoch_id,
            "backend": self.backend.as_str(),
            "topology": self.topology.as_str(),
            "mode": mode.as_str(),
            "profile": spec.profile,
            "model": primary_model,
            "active_slots": total_active,
            "max_slots": total_max_slots,
            "waiting_count": total_waiting,
            "replicas": replicas_json,
            "ascend_hardware": hw,
        })
    }

    /// Detailed status JSON for `GET /v1/ascend/cluster`.
    pub async fn cluster_status(&self, state: &AppState) -> Value {
        let mode = self.active_mode().await;
        let oasp_snap = self.build_oasp_engine_state(state).await;
        let available_modes: Vec<ModeSpec> =
            AscendClusterMode::ALL.iter().map(|m| m.spec()).collect();
        json!({
            "status": "ok",
            "backend": self.backend.as_str(),
            "protocol": OASP_PROTOCOL_VERSION,
            "topology": self.topology.as_str(),
            "interconnect": self.topology.interconnect(),
            "expected_nodes": self.topology.expected_nodes(),
            "expected_npus": self.topology.expected_npus(),
            "engram_cpu_offload": self.engram_cpu_offload,
            "active_mode": mode.spec(),
            "available_modes": available_modes,
            "ctl_script_configured": self.ctl_script.is_some(),
            "ctl_script": self.ctl_script.as_ref().map(|p| p.display().to_string()),
            "engine_state": oasp_snap,
        })
    }

    /// Switch Ascend serving mode (`POST /v1/ascend/mode`), optionally invoking
    /// `OMINIX_ASCEND_CTL_SCRIPT switch <mode>` to reconfigure the live `vLLM-Ascend` container.
    pub async fn switch_mode(
        &self,
        target: AscendClusterMode,
        apply_script: bool,
    ) -> Result<Value, (u16, String)> {
        let _guard = self.mode_switch_lock.lock().await;
        let prev = self.active_mode().await;

        let mut script_output: Option<String> = None;
        if apply_script {
            if let Some(ref script) = self.ctl_script {
                let script_path = script.clone();
                let mode_arg = target.as_str().to_string();
                let out = tokio::process::Command::new(&script_path)
                    .arg("switch")
                    .arg(&mode_arg)
                    .output()
                    .await
                    .map_err(|e| {
                        (
                            500,
                            format!(
                                "failed to invoke Ascend ctl script {}: {e}",
                                script_path.display()
                            ),
                        )
                    })?;
                let combined = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                if !out.status.success() {
                    return Err((
                        502,
                        format!(
                            "Ascend mode switch to '{}' failed (exit {:?}): {}",
                            mode_arg,
                            out.status.code(),
                            combined.trim()
                        ),
                    ));
                }
                script_output = Some(combined.trim().to_string());
            }
        }

        *self.active_mode.write().await = target;
        // Clear cached model discovery and session affinity after topology/engine restart.
        if apply_script && self.ctl_script.is_some() {
            *self.discovered_model.write().await = None;
            self.affinity.write().await.clear();
            self.engine_ctx_ids.write().await.clear();
            let _ = self.fetch_upstream_models().await;
        }

        Ok(json!({
            "ok": true,
            "previous_mode": prev.as_str(),
            "active_mode": target.spec(),
            "applied_via_ctl_script": apply_script && self.ctl_script.is_some(),
            "script_output": script_output,
        }))
    }

    /// Sticky-routed lossless proxy for `POST /v1/chat/completions`.
    pub async fn post_chat_completions(
        &self,
        raw_body: Vec<u8>,
        accept: Option<&str>,
        affinity_key: Option<&str>,
    ) -> Result<(String, reqwest::Response), (u16, String)> {
        let (_, replica) = self.select_replica(affinity_key).await;
        replica.total_requests.fetch_add(1, Ordering::Relaxed);
        let url = format!("{}/v1/chat/completions", replica.api_root());
        let mut req = self
            .client
            .post(url)
            .header(CONTENT_TYPE, "application/json")
            .body(raw_body);
        if let Some(acc) = accept {
            req = req.header(ACCEPT, acc);
        }
        req = self.apply_auth(req);
        let resp = req.send().await.map_err(|e| {
            (
                502,
                format!("Ascend vLLM replica {} /v1/chat/completions failed: {e}", replica.id),
            )
        })?;
        Ok((replica.id.clone(), resp))
    }

    async fn bind_engine_ctx(&self, key: &str, replica_idx: usize, engine_ctx_id: String) {
        let mut map = self.engine_ctx_ids.write().await;
        if map.len() >= 4096 && !map.contains_key(key) {
            map.clear();
        }
        map.insert(key.to_string(), (replica_idx, engine_ctx_id));
    }

    async fn lookup_engine_ctx(&self, key: &str) -> Option<(usize, String)> {
        self.engine_ctx_ids.read().await.get(key).cloned()
    }

    /// Pin an active OASP context's KV blocks directly in `OminiX-ds4f-ascend` NPU HBM (`PrefixBlockManager`).
    pub async fn pin_engine_ctx(&self, key: &str, ttl_ms: u64) -> bool {
        if self.backend != AscendBackendKind::OminiXDs4fAscend {
            return false;
        }
        let Some((rep_idx, engine_ctx_id)) = self.lookup_engine_ctx(key).await else {
            return false;
        };
        let Some(replica) = self.replicas.get(rep_idx) else {
            return false;
        };
        let url = format!("{}/v1/oasp/pin", replica.api_root());
        let payload = json!({
            "ctx_id": engine_ctx_id,
            "ttl_ms": ttl_ms.clamp(1_000, 600_000),
        });
        let req = self.apply_auth(
            self.client
                .post(url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(10))
                .json(&payload),
        );
        matches!(req.send().await, Ok(r) if r.status().is_success())
    }

    /// Unpin (and optionally drop) an OASP context's KV blocks in `OminiX-ds4f-ascend` NPU HBM.
    pub async fn unpin_engine_ctx(&self, key: &str, drop_ctx: bool) -> bool {
        let entry = if drop_ctx {
            self.engine_ctx_ids.write().await.remove(key)
        } else {
            self.lookup_engine_ctx(key).await
        };
        if self.backend != AscendBackendKind::OminiXDs4fAscend {
            return false;
        }
        let Some((rep_idx, engine_ctx_id)) = entry else {
            return false;
        };
        let Some(replica) = self.replicas.get(rep_idx) else {
            return false;
        };
        let url = format!("{}/v1/oasp/unpin", replica.api_root());
        let payload = json!({
            "ctx_id": engine_ctx_id,
            "drop": drop_ctx,
        });
        let req = self.apply_auth(
            self.client
                .post(url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(10))
                .json(&payload),
        );
        matches!(req.send().await, Ok(r) if r.status().is_success())
    }

    /// Forward an OASP `task.reprioritize` or `group.straggler_boost` update to the
    /// native pure-Rust Ascend engine (`POST /v1/oasp/reprioritize`).
    pub async fn reprioritize_task(
        &self,
        replica_id: Option<&str>,
        task_id: &str,
        priority: u8,
        class: Option<&str>,
    ) -> bool {
        if self.backend != AscendBackendKind::OminiXDs4fAscend {
            return false;
        }
        let targets: Vec<Arc<AscendReplica>> = match replica_id.and_then(|rid| self.replica_index_by_id(rid)) {
            Some(idx) => vec![Arc::clone(&self.replicas[idx])],
            None => self.replicas.clone(),
        };
        let mut payload = json!({
            "id": task_id,
            "task_id": task_id,
            "priority": priority,
        });
        if let Some(c) = class {
            payload["class"] = json!(c);
        }
        let mut any_ok = false;
        for replica in targets {
            let url = format!("{}/v1/oasp/reprioritize", replica.api_root());
            let req = self.apply_auth(
                self.client
                    .post(url)
                    .header(CONTENT_TYPE, "application/json")
                    .timeout(Duration::from_secs(3))
                    .json(&payload),
            );
            if matches!(req.send().await, Ok(r) if r.status().is_success()) {
                any_ok = true;
            }
        }
        any_ok
    }

    /// List semantic anchors directly from native OASP Ascend engines (`GET /v1/oasp/anchors`).
    pub async fn list_engine_anchors(&self, ctx_id: Option<&str>) -> Vec<Value> {
        if self.backend != AscendBackendKind::OminiXDs4fAscend {
            return Vec::new();
        }
        let mut out = Vec::new();
        for replica in &self.replicas {
            let url = match ctx_id {
                Some(cid) => format!("{}/v1/oasp/anchors?ctx_id={cid}", replica.api_root()),
                None => format!("{}/v1/oasp/anchors", replica.api_root()),
            };
            let req = self.apply_auth(self.client.get(url).timeout(Duration::from_secs(5)));
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(v) = resp.json::<Value>().await {
                        if let Some(arr) = v.get("anchors").and_then(Value::as_array) {
                            out.extend(arr.iter().cloned());
                        }
                    }
                }
            }
        }
        out
    }

    /// Forward `POST /v1/oasp/anchor/prefetch` to native OASP Ascend engines.
    pub async fn prefetch_engine_anchor(
        &self,
        boundary_id: Option<&str>,
        ctx_id: Option<&str>,
        pin_ttl_ms: Option<u64>,
    ) -> Option<Value> {
        if self.backend != AscendBackendKind::OminiXDs4fAscend {
            return None;
        }
        let mut payload = json!({});
        if let Some(bid) = boundary_id {
            payload["boundary_id"] = json!(bid);
        }
        if let Some(cid) = ctx_id {
            let mapped = self
                .lookup_engine_ctx(cid)
                .await
                .map(|(_, ecid)| ecid)
                .unwrap_or_else(|| cid.to_string());
            payload["ctx_id"] = json!(mapped);
        }
        if let Some(ttl) = pin_ttl_ms {
            payload["pin_ttl_ms"] = json!(ttl);
        }
        for replica in &self.replicas {
            let url = format!("{}/v1/oasp/anchor/prefetch", replica.api_root());
            let req = self.apply_auth(
                self.client
                    .post(url)
                    .header(CONTENT_TYPE, "application/json")
                    .timeout(Duration::from_secs(30))
                    .json(&payload),
            );
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        return Some(val);
                    }
                }
            }
        }
        None
    }

    /// Forward `POST /v1/oasp/anchor/drop` to native OASP Ascend engines.
    pub async fn drop_engine_anchor(&self, boundary_id: &str, unpin: bool) -> bool {
        if self.backend != AscendBackendKind::OminiXDs4fAscend {
            return false;
        }
        let payload = json!({
            "boundary_id": boundary_id,
            "unpin": unpin,
        });
        let mut any_deleted = false;
        for replica in &self.replicas {
            let url = format!("{}/v1/oasp/anchor/drop", replica.api_root());
            let req = self.apply_auth(
                self.client
                    .post(url)
                    .header(CONTENT_TYPE, "application/json")
                    .timeout(Duration::from_secs(5))
                    .json(&payload),
            );
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        if val.get("deleted").and_then(Value::as_bool).unwrap_or(false) {
                            any_deleted = true;
                        }
                    }
                }
            }
        }
        any_deleted
    }

    /// Prefix warmup for OASP `ctx.fork(warm="eager")`.
    /// - On `OminiX-ds4f-ascend`: calls native prefill-only `POST /v1/oasp/warm` (`max_tokens=0`,
    ///   exact `chat_template_kwargs`, optional native HBM KV pin, zero wasted decode step).
    /// - On `vLLM-Ascend`: falls back to `POST /v1/chat/completions` (`max_tokens=1`) preserving
    ///   the request's `chat_template_kwargs` so the warmed prefix matches `task.submit`.
    #[allow(clippy::too_many_arguments)]
    pub async fn warm_prefix_on_replica(
        &self,
        replica_idx: usize,
        model: &str,
        messages: &[ChatMessage],
        delta_messages: Option<&[ChatMessage]>,
        parent_engine_ctx_id: Option<&str>,
        out_engine_ctx_id: Option<&str>,
        tools: Option<&[Tool]>,
        chat_template_kwargs: Option<&Value>,
        pin_ttl_ms: Option<u64>,
        x_ominix_cache: Option<&Value>,
    ) -> Option<(u64, u64, Option<String>, Option<Value>)> {
        let replica = self.replicas.get(replica_idx)?;
        if messages.is_empty() {
            return None;
        }
        let resolved_model = self.resolve_model(model).await;
        let _guard = ReplicaInflightGuard::acquire(&replica.in_flight);
        replica.total_requests.fetch_add(1, Ordering::Relaxed);

        if self.backend == AscendBackendKind::OminiXDs4fAscend {
            let mut payload = json!({
                "model": resolved_model,
            });
            if let Some(cid) = out_engine_ctx_id {
                payload["ctx_id"] = json!(cid);
            }
            if let (Some(pid), Some(dmsgs)) = (parent_engine_ctx_id, delta_messages) {
                payload["parent_ctx_id"] = json!(pid);
                payload["delta_messages"] = json!(dmsgs);
                payload["messages"] = json!(messages);
            } else {
                payload["messages"] = json!(messages);
            }
            if let Some(t) = tools.filter(|t| !t.is_empty()) {
                payload["tools"] = json!(t);
            }
            if let Some(kw) = chat_template_kwargs {
                payload["chat_template_kwargs"] = kw.clone();
            }
            if let Some(ttl) = pin_ttl_ms {
                payload["pin_ttl_ms"] = json!(ttl);
            }
            if let Some(xc) = x_ominix_cache {
                payload["x_ominix_cache"] = xc.clone();
            }
            let url = format!("{}/v1/oasp/warm", replica.api_root());
            let req = self.apply_auth(
                self.client
                    .post(url)
                    .header(CONTENT_TYPE, "application/json")
                    .timeout(Duration::from_secs(120))
                    .json(&payload),
            );
            let resp = req.send().await.ok()?;
            if !resp.status().is_success() {
                return None;
            }
            let val: Value = resp.json().await.ok()?;
            let prompt_tokens = val.get("prompt_tokens").and_then(Value::as_u64)?;
            let cached_tokens = val.get("cached_tokens").and_then(Value::as_u64).unwrap_or(0);
            let ctx_out = val
                .get("ctx_id")
                .and_then(Value::as_str)
                .map(String::from);
            let cp_out = val.get("semantic_checkpoint").cloned();
            return Some((prompt_tokens, cached_tokens, ctx_out, cp_out));
        }

        let mut payload = json!({
            "model": resolved_model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": false,
        });
        if let Some(kw) = chat_template_kwargs {
            payload["chat_template_kwargs"] = kw.clone();
        }
        if let Some(t) = tools.filter(|t| !t.is_empty()) {
            payload["tools"] = json!(t);
        }

        let url = format!("{}/v1/chat/completions", replica.api_root());
        let req = self.apply_auth(
            self.client
                .post(url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(120))
                .json(&payload),
        );
        let resp = req.send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let val: Value = resp.json().await.ok()?;
        let prompt_tokens = val.pointer("/usage/prompt_tokens").and_then(Value::as_u64)?;
        let cached_tokens = val
            .pointer("/usage/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Some((prompt_tokens, cached_tokens, None, None))
    }

    /// Native OASP `ctx.fork` implementation backed by `ResponseStore` + native `OminiX-ds4f-ascend`
    /// prefill-only APC warmup / KV pinning (or vLLM-Ascend fallback).
    pub async fn execute_oasp_ctx_fork(
        &self,
        state: &AppState,
        parent_anchor_id: Option<&str>,
        parent_replica_id: Option<&str>,
        body: &Value,
        warm: &str,
    ) -> Result<(String, Option<String>, u64, u64, String, Value), (i32, String)> {
        let prev_anchor = if let Some(prev_id) = parent_anchor_id {
            match state.response_store.write().await.get(prev_id) {
                Some(a) => Some(a),
                None => {
                    return Err((-32010, format!("parent anchor '{prev_id}' not found")));
                }
            }
        } else {
            None
        };

        let instructions = body.get("instructions").and_then(Value::as_str);
        let delta_msgs = responses_input_to_messages(
            body.get("input"),
            if prev_anchor.is_some() { None } else { instructions },
        )
        .map_err(|e| (-32602, e))?;

        let mut messages = prev_anchor
            .as_ref()
            .map(|a| a.messages.clone())
            .unwrap_or_default();
        messages.extend(delta_msgs.iter().cloned());

        let requested_model = body
            .get("model")
            .and_then(Value::as_str)
            .or_else(|| prev_anchor.as_ref().map(|a| a.model.as_str()))
            .unwrap_or("default");
        let model = self.resolve_model(requested_model).await;
        let tools = responses_tools_to_chat(body.get("tools"))
            .or_else(|| prev_anchor.as_ref().and_then(|a| a.tools.clone()));
        let temperature = body
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .or_else(|| prev_anchor.as_ref().and_then(|a| a.temperature));
        let pin_ttl_ms = body
            .pointer("/x_ominix_cache/pin_ttl_ms")
            .and_then(Value::as_u64);
        let chat_template_kwargs = build_chat_template_kwargs(body);

        let (rep_idx, replica) = if let Some(pid) = parent_replica_id {
            if let Some(idx) = self.replica_index_by_id(pid) {
                (idx, Arc::clone(&self.replicas[idx]))
            } else {
                self.select_replica(parent_anchor_id).await
            }
        } else {
            self.select_replica(parent_anchor_id).await
        };

        let parent_engine_ctx = match parent_anchor_id {
            Some(pid) => self
                .lookup_engine_ctx(pid)
                .await
                .filter(|(idx, _)| *idx == rep_idx)
                .map(|(_, cid)| cid),
            None => None,
        };
        let anchor_id = next_response_id();

        let est_tokens = estimate_messages_tokens(&messages) as u64;
        let prev_est = prev_anchor
            .as_ref()
            .map(|a| a.estimated_tokens as u64)
            .unwrap_or(0);

        let mut warmed_engine_ctx: Option<String> = None;
        let mut engine_semantic_cp: Option<Value> = None;
        let (token_count, cached_tokens, tier) = if warm == "none" {
            (est_tokens, prev_est.min(est_tokens), "cold".to_string())
        } else if warm == "eager" && !messages.is_empty() {
            match self
                .warm_prefix_on_replica(
                    rep_idx,
                    &model,
                    &messages,
                    Some(&delta_msgs),
                    parent_engine_ctx.as_deref(),
                    Some(&anchor_id),
                    tools.as_deref(),
                    chat_template_kwargs.as_ref(),
                    pin_ttl_ms,
                    body.get("x_ominix_cache"),
                )
                .await
            {
                Some((pt, ct, ecid, ecp)) => {
                    warmed_engine_ctx = ecid;
                    engine_semantic_cp = ecp;
                    (pt, ct, "l1".to_string())
                }
                None => (est_tokens, prev_est.min(est_tokens), "l1".to_string()),
            }
        } else {
            (
                est_tokens,
                prev_est.min(est_tokens),
                if prev_est > 0 { "l1" } else { "cold" }.to_string(),
            )
        };

        self.bind_affinity(&anchor_id, rep_idx).await;
        if let Some(ecid) = warmed_engine_ctx {
            self.bind_engine_ctx(&anchor_id, rep_idx, ecid).await;
        }
        {
            let mut st = state.response_store.write().await;
            st.insert(ResponseAnchor {
                id: anchor_id.clone(),
                model,
                messages,
                tools,
                temperature,
                estimated_tokens: token_count as u32,
                last_used: 0,
                pinned_until: None,
            });
            if let Some(ttl) = pin_ttl_ms {
                st.pin(&anchor_id, ttl);
            }
        }

        let cp = engine_semantic_cp
            .filter(|v| v.is_object())
            .or_else(|| select_semantic_checkpoint(body, token_count as u32, cached_tokens as u32))
            .unwrap_or(Value::Null);

        Ok((
            replica.id.clone(),
            Some(anchor_id),
            token_count,
            cached_tokens,
            tier,
            cp,
        ))
    }

    /// Execute a stateful `POST /v1/responses` turn (non-streaming JSON or SSE-ready events)
    /// against a sticky vLLM-Ascend replica.
    pub async fn execute_responses_turn(
        &self,
        state: &AppState,
        body: &Value,
    ) -> Result<(Value, Vec<(String, String, String, String)>), (u16, String)> {
        let prepared = self.prepare_chat_turn(state, body, None).await?;
        let resp_id = next_response_id();
        let created_at = now_unix_s();

        if prepared.warm_only {
            let est = estimate_messages_tokens(&prepared.messages);
            let cached = prepared.cached_est.min(est);
            if prepared.store && !prepared.retention_none {
                let mut st = state.response_store.write().await;
                st.insert(ResponseAnchor {
                    id: resp_id.clone(),
                    model: prepared.model.clone(),
                    messages: prepared.messages.clone(),
                    tools: prepared.tools.clone(),
                    temperature: prepared.temperature,
                    estimated_tokens: est,
                    last_used: 0,
                    pinned_until: None,
                });
                if let Some(ttl) = prepared.pin_ttl_ms {
                    st.pin(&resp_id, ttl);
                }
            }
            let mut engine_cp: Option<Value> = None;
            if let Some((_, _, ecid, ecp)) = self
                .warm_prefix_on_replica(
                    prepared.replica_idx,
                    &prepared.model,
                    &prepared.messages,
                    Some(&prepared.delta_messages),
                    None,
                    Some(&resp_id),
                    prepared.tools.as_deref(),
                    prepared.chat_payload.get("chat_template_kwargs"),
                    prepared.pin_ttl_ms,
                    body.get("x_ominix_cache"),
                )
                .await
            {
                if let Some(id) = ecid {
                    self.bind_engine_ctx(&resp_id, prepared.replica_idx, id)
                        .await;
                }
                engine_cp = ecp;
            }
            let mut usage = json!({
                "input_tokens": est,
                "output_tokens": 0,
                "total_tokens": est,
                "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": est.saturating_sub(cached)},
                "output_tokens_details": {"reasoning_tokens": 0},
                "kv_tier": "l1",
            });
            if let Some(cp) = engine_cp
                .filter(|v| v.is_object())
                .or_else(|| select_semantic_checkpoint(body, est, cached))
            {
                usage["semantic_checkpoint"] = cp;
            }
            return Ok((
                json!({
                    "id": resp_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": "completed",
                    "model": prepared.model,
                    "output": [],
                    "usage": usage,
                }),
                Vec::new(),
            ));
        }

        let replica = Arc::clone(&self.replicas[prepared.replica_idx]);
        let _rep_guard = ReplicaInflightGuard::acquire(&replica.in_flight);
        replica.total_requests.fetch_add(1, Ordering::Relaxed);
        let active_guard = ReplicaInflightGuard::acquire(&state.active_responses);

        let mut payload = prepared.chat_payload.clone();
        payload["stream"] = json!(false);
        if let Some(obj) = payload.as_object_mut() {
            obj.remove("stream_options");
        }

        let url = format!("{}/v1/chat/completions", replica.api_root());
        let send_res = self
            .apply_auth(
                self.client
                    .post(url)
                    .header(CONTENT_TYPE, "application/json")
                    .json(&payload),
            )
            .send()
            .await;
        drop(active_guard);

        let resp = send_res.map_err(|e| (502, format!("Ascend vLLM request failed: {e}")))?;
        if !resp.status().is_success() {
            let sc = resp.status().as_u16();
            let txt = resp.text().await.unwrap_or_default();
            return Err((sc, txt));
        }
        let val: Value = resp
            .json()
            .await
            .map_err(|e| (502, format!("invalid JSON from Ascend vLLM: {e}")))?;

        let choice = val.pointer("/choices/0");
        let msg = choice.and_then(|c| c.get("message"));
        let finish_reason = choice
            .and_then(|c| c.get("finish_reason"))
            .and_then(Value::as_str)
            .unwrap_or("stop");
        let text = msg
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let reasoning = msg
            .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        let mut tool_calls: Vec<ToolCall> = Vec::new();
        if let Some(tcs) = msg.and_then(|m| m.get("tool_calls")).and_then(Value::as_array) {
            for tc in tcs {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_{}", next_call_seq()));
                let name = tc
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let args = tc
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}")
                    .to_string();
                tool_calls.push(ToolCall {
                    id,
                    call_type: "function".to_string(),
                    function: FunctionCall {
                        name,
                        arguments: args,
                    },
                });
            }
        }

        let input_tokens = val
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(estimate_messages_tokens(&prepared.messages) as u64) as u32;
        let output_tokens = val
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let total_tokens = val
            .pointer("/usage/total_tokens")
            .and_then(Value::as_u64)
            .unwrap_or((input_tokens + output_tokens) as u64) as u32;
        let cached_tokens = val
            .pointer("/usage/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let reasoning_tokens = val
            .pointer("/usage/completion_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;

        let (output, assistant_msg, emitted_calls, status) =
            build_responses_output_items(&resp_id, &reasoning, &text, &tool_calls, finish_reason);

        if prepared.store && !prepared.retention_none && status == "completed" {
            let mut saved_msgs = prepared.messages;
            if let Some(amsg) = assistant_msg {
                saved_msgs.push(amsg);
            }
            self.bind_affinity(&resp_id, prepared.replica_idx).await;
            let mut st = state.response_store.write().await;
            st.insert(ResponseAnchor {
                id: resp_id.clone(),
                model: prepared.model.clone(),
                messages: saved_msgs,
                tools: prepared.tools,
                temperature: prepared.temperature,
                estimated_tokens: total_tokens,
                last_used: 0,
                pinned_until: None,
            });
            if let Some(ttl) = prepared.pin_ttl_ms {
                st.pin(&resp_id, ttl);
            }
        }

        let mut usage = json!({
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "kv_tier": if cached_tokens > 0 { "l1" } else { "cold" },
        });
        if let Some(cp) = select_semantic_checkpoint(body, input_tokens, cached_tokens) {
            usage["semantic_checkpoint"] = cp;
        }

        let resp_obj = json!({
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": status,
            "model": prepared.model,
            "output": output,
            "usage": usage,
        });
        Ok((resp_obj, emitted_calls))
    }

    /// True token-by-token streaming OASP `task.submit` executor backed by vLLM-Ascend
    /// `POST /v1/chat/completions` (`stream: true`, `stream_options: {"include_usage": true}`).
    #[allow(clippy::too_many_arguments)]
    pub async fn run_oasp_task_streaming(
        &self,
        state: &AppState,
        task_id: &str,
        owner_principal: String,
        parent_ctx_id: Option<String>,
        preferred_replica_id: Option<&str>,
        cache_write: bool,
        body: Value,
        t_submit: Instant,
    ) {
        let prepared = match self
            .prepare_chat_turn(state, &body, preferred_replica_id)
            .await
        {
            Ok(p) => p,
            Err((status, msg)) => {
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({"type": "task.failed", "status": status, "message": msg}),
                    )
                    .await;
                state
                    .oasp_runtime
                    .on_task_terminal(state, task_id, "failed")
                    .await;
                return;
            }
        };

        let replica = Arc::clone(&self.replicas[prepared.replica_idx]);
        let _rep_guard = ReplicaInflightGuard::acquire(&replica.in_flight);
        replica.total_requests.fetch_add(1, Ordering::Relaxed);
        let active_guard = ReplicaInflightGuard::acquire(&state.active_responses);

        let resp_id = next_response_id();
        let use_native_oasp = self.backend == AscendBackendKind::OminiXDs4fAscend;

        let resp_res = if use_native_oasp {
            let parent_engine_ctx = match prepared
                .prev_anchor_id
                .as_deref()
                .or(parent_ctx_id.as_deref())
            {
                Some(pid) => self
                    .lookup_engine_ctx(pid)
                    .await
                    .filter(|(idx, _)| *idx == prepared.replica_idx)
                    .map(|(_, cid)| cid),
                None => None,
            };
            let url = format!("{}/v1/oasp/chat", replica.api_root());
            let mut native_payload = prepared.chat_payload.clone();
            native_payload["ctx_id"] = json!(&resp_id);
            native_payload["task_id"] = json!(task_id);
            if let Some(sched) = body.get("x_ominix_schedule") {
                native_payload["x_ominix_schedule"] = sched.clone();
            }
            if let Some(xc) = body.get("x_ominix_cache") {
                native_payload["x_ominix_cache"] = xc.clone();
            }
            native_payload["pin_on_tool_calls_ttl_ms"] = json!(60_000u64);
            if let Some(ttl) = prepared.pin_ttl_ms {
                native_payload["pin_ttl_ms"] = json!(ttl);
            }
            if let Some(ref pec) = parent_engine_ctx {
                // Zero-retransmission delta continuation: only send new delta messages to engine!
                if let Some(obj) = native_payload.as_object_mut() {
                    obj.remove("messages");
                }
                native_payload["parent_ctx_id"] = json!(pec);
                native_payload["delta_messages"] = json!(&prepared.delta_messages);
            }
            let first_res = self
                .apply_auth(
                    self.client
                        .post(&url)
                        .header(CONTENT_TYPE, "application/json")
                        .header(ACCEPT, "text/event-stream")
                        .json(&native_payload),
                )
                .send()
                .await;
            match first_res {
                Ok(r) if r.status().as_u16() == 409 && parent_engine_ctx.is_some() => {
                    // Engine restarted or evicted context store -> transparent full-history retry!
                    let mut fallback = prepared.chat_payload.clone();
                    fallback["ctx_id"] = json!(&resp_id);
                    fallback["task_id"] = json!(task_id);
                    if let Some(sched) = body.get("x_ominix_schedule") {
                        fallback["x_ominix_schedule"] = sched.clone();
                    }
                    if let Some(xc) = body.get("x_ominix_cache") {
                        fallback["x_ominix_cache"] = xc.clone();
                    }
                    fallback["pin_on_tool_calls_ttl_ms"] = json!(60_000u64);
                    if let Some(ttl) = prepared.pin_ttl_ms {
                        fallback["pin_ttl_ms"] = json!(ttl);
                    }
                    self.apply_auth(
                        self.client
                            .post(&url)
                            .header(CONTENT_TYPE, "application/json")
                            .header(ACCEPT, "text/event-stream")
                            .json(&fallback),
                    )
                    .send()
                    .await
                }
                other => other,
            }
        } else {
            let url = format!("{}/v1/chat/completions", replica.api_root());
            self.apply_auth(
                self.client
                    .post(url)
                    .header(CONTENT_TYPE, "application/json")
                    .header(ACCEPT, "text/event-stream")
                    .json(&prepared.chat_payload),
            )
            .send()
            .await
        };

        let up_resp = match resp_res {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                let status = r.status().as_u16();
                let raw_msg = r.text().await.unwrap_or_default();
                let (err_code, err_msg) = parse_upstream_error(&raw_msg);
                let rpc_code: i32 = match err_code.as_deref() {
                    // Canonical OASP-SPEC-1.0-DRAFT §13 `context_window_exceeded` (-32022)
                    Some("context_length_exceeded" | "context_window_exceeded") => -32022,
                    _ => -32000,
                };
                drop(active_guard);
                let mut ev = json!({
                    "type": "task.failed",
                    "status": status,
                    "code": rpc_code,
                    "message": err_msg,
                });
                if let Some(code) = err_code {
                    ev["error_code"] = json!(&code);
                    ev["reason"] = json!(code);
                }
                state.oasp_runtime.emit_task_event(task_id, ev).await;
                state
                    .oasp_runtime
                    .on_task_terminal(state, task_id, "failed")
                    .await;
                return;
            }
            Err(e) => {
                drop(active_guard);
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({"type": "task.failed", "status": 502, "message": format!("Ascend vLLM stream failed: {e}")}),
                    )
                    .await;
                state
                    .oasp_runtime
                    .on_task_terminal(state, task_id, "failed")
                    .await;
                return;
            }
        };

        let returned_engine_ctx_id = up_resp
            .headers()
            .get("x-ominix-ctx-id")
            .and_then(|v| v.to_str().ok())
            .map(String::from);

        let mut stream = up_resp.bytes_stream();
        let mut buf = String::new();
        let mut first_token_ms: Option<u64> = None;
        let mut acc_text = String::new();
        let mut acc_reasoning = String::new();
        let mut finish_reason = "stop".to_string();
        let mut usage_val: Option<Value> = None;

        // Track streamed OpenAI tool_calls by delta index:
        // index -> (item_id, call_id, name, args_acc, started_emitted)
        let mut tool_acc: HashMap<usize, (String, String, String, String, bool)> = HashMap::new();
        let mut tool_order: Vec<usize> = Vec::new();
        let mut stream_err: Option<String> = None;

        while let Some(chunk) = stream.next().await {
            let bytes = match chunk {
                Ok(b) => b,
                Err(e) => {
                    stream_err = Some(format!("Ascend vLLM stream error: {e}"));
                    break;
                }
            };
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim().to_string();
                buf.drain(..=pos);
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                if data == "[DONE]" {
                    continue;
                }
                let Ok(ev) = serde_json::from_str::<Value>(data) else {
                    continue;
                };

                if let Some(u) = ev.get("usage").filter(|u| u.is_object()) {
                    usage_val = Some(u.clone());
                }

                let Some(choice) = ev.pointer("/choices/0") else {
                    continue;
                };
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                    if !fr.is_empty() {
                        finish_reason = fr.to_string();
                    }
                }
                let Some(delta) = choice.get("delta") else {
                    continue;
                };

                // 1. Reasoning delta (`reasoning_content` or `reasoning`)
                if let Some(rd) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(t_submit.elapsed().as_millis() as u64);
                    }
                    acc_reasoning.push_str(rd);
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({"type": "task.delta", "kind": "reasoning", "delta": rd}),
                        )
                        .await;
                }

                // 2. Content text delta
                if let Some(td) = delta
                    .get("content")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(t_submit.elapsed().as_millis() as u64);
                    }
                    acc_text.push_str(td);
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({"type": "task.delta", "kind": "text", "delta": td}),
                        )
                        .await;
                }

                // 3. Tool calls delta
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if first_token_ms.is_none() {
                            first_token_ms = Some(t_submit.elapsed().as_millis() as u64);
                        }
                        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let entry = tool_acc.entry(idx).or_insert_with(|| {
                            tool_order.push(idx);
                            let seq = next_call_seq();
                            (
                                format!("fc_{seq}"),
                                format!("call_{seq}"),
                                String::new(),
                                String::new(),
                                false,
                            )
                        });
                        if let Some(cid) = tc
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            entry.1 = cid.to_string();
                        }
                        if let Some(name) = tc
                            .pointer("/function/name")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            entry.2.push_str(name);
                        }
                        let args_delta = tc
                            .pointer("/function/arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if !entry.4 && !entry.2.is_empty() {
                            entry.4 = true;
                            let item_id = entry.0.clone();
                            let call_id = entry.1.clone();
                            let name = entry.2.clone();
                            state
                                .oasp_runtime
                                .emit_task_event(
                                    task_id,
                                    json!({
                                        "type": "task.delta",
                                        "kind": "tool_call_start",
                                        "item": {
                                            "type": "function_call",
                                            "id": item_id,
                                            "call_id": call_id,
                                            "name": name,
                                            "arguments": "",
                                            "status": "in_progress"
                                        }
                                    }),
                                )
                                .await;
                        }
                        if !args_delta.is_empty() {
                            entry.3.push_str(args_delta);
                            if entry.4 {
                                let item_id = entry.0.clone();
                                state
                                    .oasp_runtime
                                    .emit_task_event(
                                        task_id,
                                        json!({
                                            "type": "task.delta",
                                            "kind": "tool_call_args",
                                            "item_id": item_id,
                                            "delta": args_delta,
                                        }),
                                    )
                                    .await;
                            }
                        }
                    }
                }
            }
        }

        drop(active_guard);

        if let Some(err_msg) = stream_err {
            state
                .oasp_runtime
                .emit_task_event(task_id, json!({"type": "task.failed", "message": err_msg}))
                .await;
            state
                .oasp_runtime
                .on_task_terminal(state, task_id, "failed")
                .await;
            return;
        }

        // Collect finalized tool calls in emission order.
        let mut final_tool_calls = Vec::new();
        for idx in tool_order {
            if let Some((_, call_id, name, args, _)) = tool_acc.remove(&idx) {
                if !name.is_empty() {
                    final_tool_calls.push(ToolCall {
                        id: call_id,
                        call_type: "function".to_string(),
                        function: FunctionCall {
                            name,
                            arguments: args,
                        },
                    });
                }
            }
        }

        let (output, assistant_msg, _, status) = build_responses_output_items(
            &resp_id,
            &acc_reasoning,
            &acc_text,
            &final_tool_calls,
            &finish_reason,
        );

        let est_prompt = estimate_messages_tokens(&prepared.messages) as u64;
        let input_tokens = usage_val
            .as_ref()
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(est_prompt);
        let output_tokens = usage_val
            .as_ref()
            .and_then(|u| u.get("completion_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or_else(|| ((acc_text.len() + acc_reasoning.len()) / 4).max(1) as u64);
        let total_tokens = usage_val
            .as_ref()
            .and_then(|u| u.get("total_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(input_tokens.saturating_add(output_tokens));
        let cached_tokens = usage_val
            .as_ref()
            .and_then(|u| u.pointer("/prompt_tokens_details/cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let reasoning_tokens = usage_val
            .as_ref()
            .and_then(|u| u.pointer("/completion_tokens_details/reasoning_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);

        let kv_tier = if cached_tokens > 0 { "l1" } else { "cold" };
        let mut usage_out = json!({
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "input_tokens_details": {
                "cached_tokens": cached_tokens,
                "cache_write_tokens": 0,
            },
            "output_tokens_details": {
                "reasoning_tokens": reasoning_tokens,
            },
            "kv_tier": kv_tier,
        });
        if let Some(engine_cp) = usage_val
            .as_ref()
            .and_then(|u| u.get("semantic_checkpoint"))
            .filter(|v| v.is_object())
            .cloned()
        {
            usage_out["semantic_checkpoint"] = engine_cp;
        } else if let Some(cp) =
            select_semantic_checkpoint(&body, input_tokens as u32, cached_tokens as u32)
        {
            usage_out["semantic_checkpoint"] = cp;
        }
        let task_anchors: Vec<Value> = usage_out
            .pointer("/semantic_checkpoint/anchors")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        // Persist ResponseAnchor + child ContextRecord for zero-retransmission continuation!
        let output_ctx_id = if cache_write && status == "completed" {
            let mut saved_msgs = prepared.messages;
            if let Some(amsg) = assistant_msg {
                saved_msgs.push(amsg);
            }
            self.bind_affinity(&resp_id, prepared.replica_idx).await;
            {
                let mut st = state.response_store.write().await;
                st.insert(ResponseAnchor {
                    id: resp_id.clone(),
                    model: prepared.model.clone(),
                    messages: saved_msgs,
                    tools: prepared.tools,
                    temperature: prepared.temperature,
                    estimated_tokens: total_tokens as u32,
                    last_used: 0,
                    pinned_until: None,
                });
                if let Some(ttl) = prepared.pin_ttl_ms {
                    st.pin(&resp_id, ttl);
                }
            }

            let cid = format!("ctx_{}", next_call_seq());
            self.bind_affinity(&cid, prepared.replica_idx).await;
            if use_native_oasp {
                let ecid = returned_engine_ctx_id.unwrap_or_else(|| resp_id.clone());
                self.bind_engine_ctx(&resp_id, prepared.replica_idx, ecid.clone())
                    .await;
                self.bind_engine_ctx(&cid, prepared.replica_idx, ecid).await;
            }
            let mut contexts = state.oasp_runtime.contexts.write().await;
            if let Some(ref pid) = parent_ctx_id {
                if let Some(p) = contexts.get_mut(pid) {
                    p.children.push(cid.clone());
                }
            }
            contexts.insert(
                cid.clone(),
                ContextRecord {
                    ctx_id: cid.clone(),
                    parent_ctx_id,
                    owner_principal,
                    shared_with: HashSet::new(),
                    anchor_id: Some(resp_id),
                    model: prepared.model,
                    token_count: total_tokens,
                    tier: "l1".to_string(),
                    replica_id: replica.id.clone(),
                    pinned_until_ms: None,
                    created_at_ms: now_ms(),
                    children: Vec::new(),
                    anchors: task_anchors.clone(),
                },
            );
            drop(contexts);
            state
                .oasp_runtime
                .register_anchors(&cid, &task_anchors)
                .await;
            Some(cid)
        } else {
            None
        };

        let total_ms = t_submit.elapsed().as_millis() as u64;
        let ttft_ms = first_token_ms.unwrap_or(total_ms);
        let decode_ms = total_ms.saturating_sub(ttft_ms);
        let tok_per_s = if decode_ms > 0 && output_tokens > 0 {
            ((output_tokens as f64) / (decode_ms as f64 / 1000.0) * 10.0).round() / 10.0
        } else {
            0.0
        };

        state
            .oasp_runtime
            .emit_task_event(
                task_id,
                json!({
                    "type": "task.completed",
                    "status": status,
                    "output_ctx_id": output_ctx_id,
                    "output": output,
                    "usage": usage_out,
                    "timing": {
                        "ttft_ms": ttft_ms,
                        "total_ms": total_ms,
                        "decode_ms": decode_ms,
                        "tok_per_s": tok_per_s,
                    }
                }),
            )
            .await;
        state
            .oasp_runtime
            .on_task_terminal(state, task_id, "completed")
            .await;
    }

    async fn prepare_chat_turn(
        &self,
        state: &AppState,
        body: &Value,
        preferred_replica_id: Option<&str>,
    ) -> Result<PreparedTurn, (u16, String)> {
        let prev_id_opt = body
            .get("previous_response_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let prev_anchor = if let Some(prev_id) = prev_id_opt {
            match state.response_store.write().await.get(prev_id) {
                Some(a) => Some(a),
                None => {
                    return Err((404, format!("previous_response_id '{prev_id}' not found")));
                }
            }
        } else {
            None
        };

        let instructions = body.get("instructions").and_then(Value::as_str);
        let delta_msgs = responses_input_to_messages(
            body.get("input"),
            if prev_anchor.is_some() { None } else { instructions },
        )
        .map_err(|e| (400, e))?;

        let mut messages = prev_anchor
            .as_ref()
            .map(|a| a.messages.clone())
            .unwrap_or_default();
        messages.extend(delta_msgs.iter().cloned());
        if messages.is_empty() {
            return Err((400, "input is required".to_string()));
        }

        let req_model = body
            .get("model")
            .and_then(Value::as_str)
            .or_else(|| prev_anchor.as_ref().map(|a| a.model.as_str()))
            .unwrap_or("default");
        let model = self.resolve_model(req_model).await;

        let tools = responses_tools_to_chat(body.get("tools"))
            .or_else(|| prev_anchor.as_ref().and_then(|a| a.tools.clone()));
        let temperature = body
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .or_else(|| prev_anchor.as_ref().and_then(|a| a.temperature));
        let max_tokens = body
            .get("max_output_tokens")
            .or_else(|| body.get("max_tokens"))
            .and_then(Value::as_u64);
        let top_p = body.get("top_p").and_then(Value::as_f64);
        let seed = body.get("seed").and_then(Value::as_u64);
        let stop = body.get("stop").cloned();
        let tool_choice = body.get("tool_choice").cloned();

        let (replica_idx, _) = if let Some(rid) = preferred_replica_id {
            if let Some(idx) = self.replica_index_by_id(rid) {
                (idx, Arc::clone(&self.replicas[idx]))
            } else {
                self.select_replica(prev_id_opt).await
            }
        } else {
            let affinity_key = prev_id_opt
                .or_else(|| body.get("prompt_cache_key").and_then(Value::as_str));
            self.select_replica(affinity_key).await
        };

        let mut chat_payload = json!({
            "model": model,
            "messages": messages,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if let Some(t) = temperature {
            chat_payload["temperature"] = json!(t);
        }
        if let Some(mt) = max_tokens {
            chat_payload["max_tokens"] = json!(mt);
        }
        if let Some(tp) = top_p {
            chat_payload["top_p"] = json!(tp);
        }
        if let Some(s) = seed {
            chat_payload["seed"] = json!(s);
        }
        if let Some(st) = stop {
            chat_payload["stop"] = st;
        }
        if let Some(ref ts) = tools {
            chat_payload["tools"] = json!(ts);
        }
        if let Some(tc) = tool_choice {
            chat_payload["tool_choice"] = tc;
        }
        if let Some(kw) = build_chat_template_kwargs(body) {
            chat_payload["chat_template_kwargs"] = kw;
        }

        let warm_only = body.get("generate").and_then(Value::as_bool) == Some(false);
        let store = body.get("store").and_then(Value::as_bool).unwrap_or(true);
        let retention_none = body
            .pointer("/x_ominix_cache/cache_retention")
            .and_then(Value::as_str)
            == Some("none");
        let pin_ttl_ms = body
            .pointer("/x_ominix_cache/pin_ttl_ms")
            .and_then(Value::as_u64);
        let cached_est = prev_anchor.as_ref().map(|a| a.estimated_tokens).unwrap_or(0);

        Ok(PreparedTurn {
            replica_idx,
            model,
            prev_anchor_id: prev_id_opt.map(String::from),
            delta_messages: delta_msgs,
            messages,
            tools,
            temperature,
            chat_payload,
            warm_only,
            store,
            retention_none,
            pin_ttl_ms,
            cached_est,
        })
    }
}

/// Extract structured `(error.code, error.message)` from an upstream JSON error body,
/// normalizing context-length overflow errors to `"context_length_exceeded"` so OASP clients
/// trigger semantic compaction instead of misclassifying as `provider_unavailable`.
fn parse_upstream_error(raw_msg: &str) -> (Option<String>, String) {
    let parsed_err = serde_json::from_str::<Value>(raw_msg).ok();
    let err_code = parsed_err
        .as_ref()
        .and_then(|v| v.pointer("/error/code").and_then(Value::as_str))
        .map(String::from)
        .or_else(|| {
            let low = raw_msg.to_ascii_lowercase();
            if low.contains("context_length")
                || low.contains("maximum context length")
                || low.contains("invalid prompt length")
            {
                Some("context_length_exceeded".to_string())
            } else {
                None
            }
        });
    let err_msg = parsed_err
        .as_ref()
        .and_then(|v| v.pointer("/error/message").and_then(Value::as_str))
        .map(|m| {
            if let Some(ref code) = err_code {
                if !m.contains(code) {
                    format!("{m} ({code})")
                } else {
                    m.to_string()
                }
            } else {
                m.to_string()
            }
        })
        .unwrap_or_else(|| raw_msg.to_string());
    (err_code, err_msg)
}

/// Map OASP `reasoning.effort` -> DeepSeek-V4.1-Flash / vLLM `chat_template_kwargs`.
fn build_chat_template_kwargs(body: &Value) -> Option<Value> {
    let effort_val = body.pointer("/reasoning/effort")?;
    if let Some(n) = effort_val.as_u64() {
        if (1..=100).contains(&n) {
            return Some(json!({"thinking": true, "reasoning_effort": n}));
        }
    } else if let Some(effort) = effort_val.as_str() {
        match effort.to_ascii_lowercase().as_str() {
            "none" | "off" => {
                return Some(json!({"thinking": false, "reasoning_effort": "none"}));
            }
            "medium" => {
                return Some(json!({"thinking": true, "reasoning_effort": 50}));
            }
            eff @ ("low" | "high" | "xhigh" | "max") => {
                return Some(json!({"thinking": true, "reasoning_effort": eff}));
            }
            _ => {}
        }
    }
    None
}

struct PreparedTurn {
    replica_idx: usize,
    model: String,
    prev_anchor_id: Option<String>,
    delta_messages: Vec<ChatMessage>,
    messages: Vec<ChatMessage>,
    tools: Option<Vec<Tool>>,
    temperature: Option<f32>,
    chat_payload: Value,
    warm_only: bool,
    store: bool,
    retention_none: bool,
    pin_ttl_ms: Option<u64>,
    cached_est: u32,
}

/// Build canonical OpenAI Responses `output` items + assistant `ChatMessage` for continuation.
fn build_responses_output_items(
    resp_id: &str,
    reasoning: &str,
    text: &str,
    tool_calls: &[ToolCall],
    finish_reason: &str,
) -> (
    Vec<Value>,
    Option<ChatMessage>,
    Vec<(String, String, String, String)>,
    &'static str,
) {
    let mut output = Vec::new();
    let mut emitted_calls = Vec::new();

    if !reasoning.is_empty() {
        output.push(json!({
            "id": format!("rs_{resp_id}"),
            "type": "reasoning",
            "status": "completed",
            "content": [{"type": "reasoning_text", "text": reasoning}],
        }));
    }

    if !text.is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "id": format!("msg_{resp_id}"),
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text}],
        }));
    }

    for (idx, tc) in tool_calls.iter().enumerate() {
        let item_id = format!("fc_{resp_id}_{idx}");
        output.push(json!({
            "id": item_id,
            "type": "function_call",
            "call_id": tc.id,
            "name": tc.function.name,
            "arguments": tc.function.arguments,
            "status": "completed",
        }));
        emitted_calls.push((
            item_id,
            tc.id.clone(),
            tc.function.name.clone(),
            tc.function.arguments.clone(),
        ));
    }

    let assistant_msg = if !reasoning.is_empty() || !text.is_empty() || !tool_calls.is_empty() {
        Some(ChatMessage {
            role: "assistant".to_string(),
            content: (!text.is_empty()).then(|| MessageContent::Text(text.to_string())),
            reasoning_content: (!reasoning.is_empty()).then(|| reasoning.to_string()),
            tool_calls: (!tool_calls.is_empty()).then(|| tool_calls.to_vec()),
            tool_call_id: None,
        })
    } else {
        None
    };

    let status = if finish_reason == "length" {
        "incomplete"
    } else {
        "completed"
    };
    (output, assistant_msg, emitted_calls, status)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_topologies_and_modes() {
        assert_eq!(
            AscendTopology::parse("8x910b"),
            Some(AscendTopology::Single8x910B)
        );
        assert_eq!(
            AscendTopology::parse("2x8x910b"),
            Some(AscendTopology::Dual2x8x910B)
        );
        assert_eq!(AscendTopology::Single8x910B.expected_npus(), 8);
        assert_eq!(AscendTopology::Dual2x8x910B.expected_npus(), 16);

        assert_eq!(AscendClusterMode::parse("perf"), Some(AscendClusterMode::Perf));
        assert_eq!(
            AscendClusterMode::parse("throughput"),
            Some(AscendClusterMode::Throughput)
        );
        assert_eq!(
            AscendClusterMode::parse("throughput-max"),
            Some(AscendClusterMode::ThroughputMax)
        );
        assert_eq!(
            AscendClusterMode::parse("2node-colocated"),
            Some(AscendClusterMode::TwoNodeColocated)
        );
        assert_eq!(
            AscendClusterMode::parse("2node-pd"),
            Some(AscendClusterMode::TwoNodePd)
        );

        assert_eq!(AscendClusterMode::Perf.spec().tp_size, 8);
        assert_eq!(AscendClusterMode::Perf.spec().dp_size, 1);
        assert_eq!(AscendClusterMode::Throughput.spec().dp_size, 2);
        assert_eq!(AscendClusterMode::Throughput.spec().tp_size, 4);
        assert_eq!(AscendClusterMode::TwoNodeColocated.spec().ep_size, 16);
        assert!(AscendClusterMode::TwoNodePd.is_dual_node());
    }

    #[test]
    fn parses_vllm_prometheus_metrics() {
        let prom = r#"
# HELP vllm:num_requests_running Number of requests currently running on GPU.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="dsv41"} 3.0
vllm:num_requests_running{engine="1",model_name="dsv41"} 2.0
vllm:num_requests_waiting{engine="0",model_name="dsv41"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="dsv41"} 0.40
vllm:kv_cache_usage_perc{engine="1",model_name="dsv41"} 0.60
vllm:prefix_cache_hits_total{engine="0"} 8000.0
vllm:prefix_cache_queries_total{engine="0"} 10000.0
"#;
        let m = VllmMetrics::parse_prometheus(prom);
        assert!(m.reachable);
        assert_eq!(m.num_requests_running, 5);
        assert_eq!(m.num_requests_waiting, 1);
        assert!((m.kv_cache_usage_ratio - 0.50).abs() < 1e-6);
        assert!((m.prefix_cache_hit_rate - 0.80).abs() < 1e-6);
    }

    #[tokio::test]
    async fn sticky_affinity_routes_consistently_across_2x8x910b_replicas() {
        let router = AscendClusterRouter::for_test(
            vec![
                "http://172.16.0.87:8000".to_string(),
                "http://172.16.0.88:8000".to_string(),
            ],
            AscendTopology::Dual2x8x910B,
            AscendClusterMode::TwoNodeColocated,
            Some("DeepSeek-V4.1-Flash".to_string()),
        );
        let (idx_a, rep_a) = router.select_replica(Some("ctx_session_1")).await;
        let (idx_a2, rep_a2) = router.select_replica(Some("ctx_session_1")).await;
        assert_eq!(idx_a, idx_a2);
        assert_eq!(rep_a.id, rep_a2.id);

        // New session load-balances to the other replica
        let (idx_b, rep_b) = router.select_replica(Some("ctx_session_2")).await;
        assert_ne!(idx_a, idx_b);
        assert_ne!(rep_a.id, rep_b.id);
        assert!(rep_a.id.starts_with("ascend-2x8x910b-"));
    }

    #[tokio::test]
    async fn end_to_end_oasp_streaming_tool_call_and_apc_warmup_against_mock_vllm() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use tokio::sync::{broadcast, mpsc};

        // Spawn a lightweight mock vLLM-Ascend HTTP server supporting /health, /metrics,
        // /v1/models, and streaming /v1/chat/completions (reasoning + text + tool_calls + usage).
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let mut header_end = None;
                    let mut content_len = 0usize;
                    while let Ok(n) = sock.read(&mut tmp).await {
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&tmp[..n]);
                        if header_end.is_none() {
                            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = Some(pos + 4);
                                let hdrs = String::from_utf8_lossy(&raw[..pos]);
                                for line in hdrs.lines() {
                                    if let Some((k, v)) = line.split_once(':') {
                                        if k.eq_ignore_ascii_case("content-length") {
                                            content_len = v.trim().parse().unwrap_or(0);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(hend) = header_end {
                            if raw.len() >= hend + content_len {
                                break;
                            }
                        }
                    }
                    let hend = header_end.unwrap_or(raw.len());
                    let head = String::from_utf8_lossy(&raw[..hend]);
                    let first_line = head.lines().next().unwrap_or("");
                    let body_bytes = &raw[hend..];

                    if first_line.starts_with("GET /health") {
                        let _ = sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}").await;
                    } else if first_line.starts_with("GET /metrics") {
                        let m = "vllm:num_requests_running 2\nvllm:num_requests_waiting 0\nvllm:kv_cache_usage_perc 0.25\nvllm:prefix_cache_hits_total 900\nvllm:prefix_cache_queries_total 1000\n";
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{m}", m.len());
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if first_line.starts_with("GET /v1/models") {
                        let j = r#"{"object":"list","data":[{"id":"dsv41","object":"model","max_model_len":131072}]}"#;
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{j}", j.len());
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if first_line.starts_with("POST /v1/chat/completions") {
                        let req_json: Value = serde_json::from_slice(body_bytes).unwrap_or_default();
                        let stream = req_json.get("stream").and_then(Value::as_bool).unwrap_or(false);
                        if !stream {
                            // Eager prefix warmup (max_tokens: 1)
                            let j = r#"{"id":"cmpl-warm","choices":[{"index":0,"message":{"role":"assistant","content":"."},"finish_reason":"length"}],"usage":{"prompt_tokens":128,"completion_tokens":1,"total_tokens":129,"prompt_tokens_details":{"cached_tokens":64}}}"#;
                            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{j}", j.len());
                            let _ = sock.write_all(resp.as_bytes()).await;
                        } else {
                            // Verify medium reasoning effort was mapped cleanly to integer 50
                            if let Some(eff) = req_json.pointer("/chat_template_kwargs/reasoning_effort") {
                                assert!(eff != "medium", "medium must be mapped to integer 50 for deepseek_v41");
                            }
                            let sse = concat!(
                                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"checking code\"}}]}\n\n",
                                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Running tool.\"}}]}\n\n",
                                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_42\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
                                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"a.py\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":200,\"completion_tokens\":24,\"total_tokens\":224,\"prompt_tokens_details\":{\"cached_tokens\":128},\"completion_tokens_details\":{\"reasoning_tokens\":8}}}\n\n",
                                "data: [DONE]\n\n"
                            );
                            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{sse}", sse.len());
                            let _ = sock.write_all(resp.as_bytes()).await;
                        }
                    }
                });
            }
        });

        let cluster = Arc::new(AscendClusterRouter::for_test(
            vec![format!("http://{addr}")],
            AscendTopology::Single8x910B,
            AscendClusterMode::Perf,
            Some("dsv41".to_string()),
        ));
        let (inference_tx, _irx) = mpsc::channel(4);
        let (training_tx, _trx) = mpsc::channel(1);
        let (progress_tx, _) = broadcast::channel(1);
        let (download_tx, _drx) = mpsc::channel(1);
        let (download_progress_tx, _) = broadcast::channel(1);
        let state = AppState {
            inference_tx,
            training_tx,
            progress_tx,
            cancel_flag: Default::default(),
            download_tx,
            download_progress_tx,
            download_cancel_flags: Default::default(),
            server_config: Arc::new(crate::server_config::ServerConfig::default()),
            sglang_router: None,
            ascend_cluster: Some(Arc::clone(&cluster)),
            ascend_config: None,
            ascend_tts_backend: None,
            response_store: Arc::new(RwLock::new(crate::types::ResponseStore::default())),
            responses_upstream: None,
            active_responses: Arc::new(AtomicUsize::new(0)),
            oasp_runtime: Arc::new(crate::handlers::oasp::OaspRuntime::default()),
            cluster: None,
            model_catalog: Arc::new(crate::backend::ModelCatalog::new()),
            kdn_router: Arc::new(crate::backend::KdnRouter::new()),
            topology_registry: Arc::new(crate::cluster::ClusterTopologyRegistry::default()),
            ops: Arc::new(crate::ops::OpsEngine::default()),
        };

        // 1. Live engine/state scrapes mock vLLM /metrics
        let eng = cluster.build_oasp_engine_state(&state).await;
        assert_eq!(eng["backend"], "ascend-vllm");
        assert_eq!(eng["topology"], "8x910b");
        assert_eq!(eng["mode"], "perf");
        assert_eq!(eng["replicas"][0]["active_slots"], 2);
        assert_eq!(eng["replicas"][0]["counters"]["prefix_cache_hit_rate"], 0.9);

        // 2. OASP ctx.fork(warm="eager") warms APC and stores anchor
        let principal = crate::handlers::oasp::PrincipalContext::local_default();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut push_h = None;
        let fork_req = json!({
            "jsonrpc": "2.0", "id": 1, "method": "ctx.fork",
            "params": {
                "model": "dsv41",
                "instructions": "You are an Ascend agent.",
                "items": [{"role": "user", "content": "Shared repo context"}],
                "warm": "eager"
            }
        });
        crate::handlers::oasp::handle_oasp_frame(&fork_req.to_string(), &state, &principal, &tx, &mut push_h).await;
        let fork_resp: Value = serde_json::from_str(&tokio::time::timeout(Duration::from_secs(3), rx.recv()).await.unwrap().unwrap()).unwrap();
        let ctx_id = fork_resp["result"]["ctx_id"].as_str().unwrap().to_string();
        assert_eq!(fork_resp["result"]["token_count"], 128);
        assert_eq!(fork_resp["result"]["cached_tokens"], 64);
        assert_eq!(fork_resp["result"]["replica_id"], "ascend-8x910b-0");

        // 3. OASP task.submit streams reasoning + text + tool_call_start + tool_call_args + task.completed
        let submit_req = json!({
            "jsonrpc": "2.0", "id": 2, "method": "task.submit",
            "params": {
                "model": "dsv41",
                "ctx_id": ctx_id,
                "delta": [{"role": "user", "content": "Read a.py"}],
                "generation": {"max_output_tokens": 128, "reasoning_effort": "medium"},
                "cache": {"write": true}
            }
        });
        crate::handlers::oasp::handle_oasp_frame(&submit_req.to_string(), &state, &principal, &tx, &mut push_h).await;
        let mut events = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(300), rx.recv()).await {
                let v: Value = serde_json::from_str(&raw).unwrap();
                let is_done = v.pointer("/params/type").and_then(Value::as_str) == Some("task.completed");
                events.push(v);
                if is_done {
                    break;
                }
            }
        }
        assert!(events.iter().any(|e| e.pointer("/params/kind") == Some(&json!("reasoning"))));
        assert!(events.iter().any(|e| e.pointer("/params/kind") == Some(&json!("text"))));
        assert!(events.iter().any(|e| e.pointer("/params/kind") == Some(&json!("tool_call_start"))));
        assert!(events.iter().any(|e| e.pointer("/params/kind") == Some(&json!("tool_call_args"))));
        let done = events
            .iter()
            .find(|e| e.pointer("/params/type") == Some(&json!("task.completed")))
            .expect("task.completed emitted");
        assert_eq!(done["params"]["usage"]["input_tokens_details"]["cached_tokens"], 128);
        let out_ctx = done["params"]["output_ctx_id"].as_str().unwrap();
        assert!(out_ctx.starts_with("ctx_"));

        // 4. Mode switch metadata update (perf -> throughput -> 2node-colocated)
        let sw = cluster.switch_mode(AscendClusterMode::Throughput, false).await.unwrap();
        assert_eq!(sw["previous_mode"], "perf");
        assert_eq!(sw["active_mode"]["mode"], "throughput");
        assert_eq!(cluster.max_slots_per_replica().await, 64);

        server.abort();
    }

    #[test]
    fn parses_ds4f_ascend_backend_and_dual_model_allowlist() {
        assert_eq!(
            AscendBackendKind::parse("ominix-ds4f-ascend"),
            Some(AscendBackendKind::OminiXDs4fAscend)
        );
        assert_eq!(
            AscendBackendKind::parse("ds4f-ascend"),
            Some(AscendBackendKind::OminiXDs4fAscend)
        );
        assert_eq!(
            AscendBackendKind::parse("pure-rust"),
            Some(AscendBackendKind::OminiXDs4fAscend)
        );
        assert_eq!(
            AscendBackendKind::parse("ascend-vllm"),
            Some(AscendBackendKind::AscendVllm)
        );

        let allowed = BTreeSet::from(["dsv41-ascend".to_string()]);
        let router = AscendClusterRouter::for_test_with_backend(
            vec!["http://127.0.0.1:8000".to_string()],
            AscendBackendKind::OminiXDs4fAscend,
            AscendTopology::Single8x910B,
            AscendClusterMode::Throughput,
            Some("dsv41-ascend".to_string()),
            Some(allowed),
        );
        assert_eq!(router.backend_str(), "ominix-ds4f-ascend");
        assert_eq!(router.backend_kind().owned_by(), "ominix-ds4f-ascend");
        assert!(router.routes_model("dsv41-ascend"));
        // Option C: DS4F-MLX model falls through to ResponsesUpstream
        assert!(!router.routes_model("dsv41-mlx"));
    }

    #[test]
    fn parses_upstream_context_length_exceeded_error_cleanly() {
        let std_json = r#"{"error":{"message":"This model's maximum context length is 79744 tokens. However, you requested 84896 tokens.","type":"invalid_request_error","code":"context_length_exceeded"}}"#;
        let (code, msg) = parse_upstream_error(std_json);
        assert_eq!(code.as_deref(), Some("context_length_exceeded"));
        assert!(msg.contains("maximum context length is 79744"));
        assert!(msg.contains("context_length_exceeded"));

        let legacy_json = r#"{"error":{"message":"Invalid prompt length 79850 (max 79744)"}}"#;
        let (code2, msg2) = parse_upstream_error(legacy_json);
        assert_eq!(code2.as_deref(), Some("context_length_exceeded"));
        assert!(msg2.contains("context_length_exceeded"));
    }

    #[tokio::test]
    async fn ascend_reprioritize_and_abort_safe_active_responses_guard() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use tokio::sync::{broadcast, mpsc};

        let captured_reprio: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_chat: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let reprio_bg = Arc::clone(&captured_reprio);
        let chat_bg = Arc::clone(&captured_chat);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let reprio_c = Arc::clone(&reprio_bg);
                let chat_c = Arc::clone(&chat_bg);
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let mut header_end = None;
                    let mut content_len = 0usize;
                    while let Ok(n) = sock.read(&mut tmp).await {
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&tmp[..n]);
                        if header_end.is_none() {
                            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = Some(pos + 4);
                                let hdrs = String::from_utf8_lossy(&raw[..pos]);
                                for line in hdrs.lines() {
                                    if let Some((k, v)) = line.split_once(':') {
                                        if k.eq_ignore_ascii_case("content-length") {
                                            content_len = v.trim().parse().unwrap_or(0);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(hend) = header_end {
                            if raw.len() >= hend + content_len {
                                break;
                            }
                        }
                    }
                    let hend = header_end.unwrap_or(raw.len());
                    let head = String::from_utf8_lossy(&raw[..hend]);
                    let first_line = head.lines().next().unwrap_or("");
                    let body_val: Value =
                        serde_json::from_slice(&raw[hend..]).unwrap_or(Value::Null);

                    if first_line.starts_with("POST /v1/oasp/reprioritize") {
                        reprio_c.lock().await.push(body_val);
                        let j = r#"{"ok":true,"updated":true}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{j}",
                            j.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if first_line.starts_with("POST /v1/oasp/chat") {
                        chat_c.lock().await.push(body_val);
                        // Stall so caller can abort mid-flight and verify zero counter leak
                        tokio::time::sleep(Duration::from_secs(30)).await;
                    }
                });
            }
        });

        let cluster = Arc::new(AscendClusterRouter::for_test_with_backend(
            vec![format!("http://{addr}")],
            AscendBackendKind::OminiXDs4fAscend,
            AscendTopology::Single8x910B,
            AscendClusterMode::Perf,
            Some("glm-5.3".to_string()),
            None,
        ));

        // 1. Reprioritize forwards to /v1/oasp/reprioritize on native Ascend backend
        let ok = cluster
            .reprioritize_task(Some("ascend-0"), "tsk_straggler_1", 210, Some("interactive"))
            .await;
        assert!(ok);
        let reprio = captured_reprio.lock().await;
        assert_eq!(reprio.len(), 1);
        assert_eq!(reprio[0]["task_id"], "tsk_straggler_1");
        assert_eq!(reprio[0]["priority"], 210);
        assert_eq!(reprio[0]["class"], "interactive");

        // 2. Aborting run_oasp_task_streaming mid-flight cleans up BOTH in_flight and active_responses
        let (inference_tx, _irx) = mpsc::channel(4);
        let (training_tx, _trx) = mpsc::channel(1);
        let (progress_tx, _) = broadcast::channel(1);
        let (download_tx, _drx) = mpsc::channel(1);
        let (download_progress_tx, _) = broadcast::channel(1);
        let state = Arc::new(AppState {
            inference_tx,
            training_tx,
            progress_tx,
            cancel_flag: Default::default(),
            download_tx,
            download_progress_tx,
            download_cancel_flags: Default::default(),
            server_config: Arc::new(crate::server_config::ServerConfig::default()),
            sglang_router: None,
            ascend_cluster: Some(Arc::clone(&cluster)),
            ascend_config: None,
            ascend_tts_backend: None,
            response_store: Arc::new(RwLock::new(crate::types::ResponseStore::default())),
            responses_upstream: None,
            active_responses: Arc::new(AtomicUsize::new(0)),
            oasp_runtime: Arc::new(crate::handlers::oasp::OaspRuntime::default()),
            cluster: None,
            model_catalog: Arc::new(crate::backend::ModelCatalog::new()),
            kdn_router: Arc::new(crate::backend::KdnRouter::new()),
            topology_registry: Arc::new(crate::cluster::ClusterTopologyRegistry::default()),
            ops: Arc::new(crate::ops::OpsEngine::default()),
        });

        let c_bg = Arc::clone(&cluster);
        let st_bg = Arc::clone(&state);
        let h = tokio::spawn(async move {
            c_bg.run_oasp_task_streaming(
                &st_bg,
                "tsk_abort_1",
                "tenant:test".to_string(),
                None,
                Some("ascend-0"),
                true,
                json!({
                    "model": "glm-5.3",
                    "input": [{"role": "user", "content": "hi"}],
                    "x_ominix_schedule": {"class": "agent", "priority": 128, "task_id": "tsk_abort_1"}
                }),
                Instant::now(),
            )
            .await;
        });

        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(state.active_responses.load(Ordering::Relaxed), 1);
        assert_eq!(cluster.replicas[0].in_flight.load(Ordering::Relaxed), 1);

        h.abort();
        let _ = h.await;

        assert_eq!(state.active_responses.load(Ordering::Relaxed), 0);
        assert_eq!(cluster.replicas[0].in_flight.load(Ordering::Relaxed), 0);
        let chats = captured_chat.lock().await;
        assert_eq!(chats.len(), 1);
        assert_eq!(chats[0]["task_id"], "tsk_abort_1");
        assert_eq!(chats[0]["x_ominix_schedule"]["priority"], 128);

        server.abort();
    }
}

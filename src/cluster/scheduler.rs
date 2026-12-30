//! Cluster Placement & Dynamic Load/Evict Scheduler (ADR 0005 Phase 1 + Phase 2).
//!
//! Responsibilities:
//! - Periodic `ominix-node` heartbeat polling (`wired_gb`, `free_reclaimable_gb`, worker health)
//! - 185 GiB soft / 200 GiB hard wired-memory guardrails + proactive 175 GiB pressure eviction
//! - Singleflight request-triggered lazy loading with bounded pending admission queue (zero 404/503)
//! - Prefix-affinity + least-loaded replica selection (`router.rs`)
//! - Demand-driven replica scale-out (`replicas < max_replicas` when sustained demand > `Q_scale`)
//! - OASP `ctx.pin` & priority-aware LRU/TTL idle eviction with `min_resident_secs` hysteresis
//! - Mode A contention-aware deferral for `batch` / `background` tasks during primary LLM decode
//! - Control-plane telemetry (`GET /v1/cluster/state`) & dynamic rebalancing (`POST /v1/cluster/rebalance`)

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{watch, RwLock};

use crate::backend::{fnv1a_64, select_replica_with_pin, ReplicaRouteView};

use super::node_agent::{
    NodeAgentClient, NodeStatus, StartWorkerRequest, StopWorkerRequest, WorkerInfo,
};
use super::policy::{ClusterConfig, ClusterMode, ModelPolicy, NodeConfig};

static REPLICA_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Priority threshold at or above which requests (`interactive`=220, `control`=190)
/// may preempt pinned-context or young idle replicas if Tiers 1 & 2 cannot free room.
const PREEMPTION_PRIORITY_THRESHOLD: u8 = 190;

/// Priority threshold below which tasks (`batch`=80, `background`=20) are subject to
/// Mode A contention-aware deferral while a primary distributed LLM is decoding.
const DEFERRABLE_PRIORITY_THRESHOLD: u8 = 110;

// ============================================================================
// Public Request / Event / Error / Lease Types
// ============================================================================

/// Scheduling metadata supplied when acquiring a model replica.
#[derive(Debug, Clone)]
pub struct AcquireOptions {
    pub prefix_key: Option<String>,
    pub preferred_replica_id: Option<String>,
    /// When true, `preferred_replica_id` MUST be selected even under load skew
    /// (required for stateful OASP/Responses `previous_response_id` continuations).
    pub strict_replica_pin: bool,
    pub schedule_class: String,
    pub priority: u8,
}

impl Default for AcquireOptions {
    fn default() -> Self {
        Self {
            prefix_key: None,
            preferred_replica_id: None,
            strict_replica_pin: false,
            schedule_class: "interactive".to_string(),
            priority: 220,
        }
    }
}

/// Lifecycle notifications emitted during admission (wired to OASP `task.queued`).
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AdmissionStatus {
    LoadingModel {
        model_id: String,
        node_id: Option<String>,
        queue_position: usize,
    },
    ContentionDeferred {
        model_id: String,
        node_id: String,
        primary_active_slots: usize,
        defer_ms: u64,
    },
    ReplicaSelected {
        model_id: String,
        replica_id: String,
        node_id: String,
        base_url: String,
        prefix_affinity_hit: bool,
    },
}

pub type AdmissionEventCallback = Arc<dyn Fn(AdmissionStatus) + Send + Sync>;

/// Typed cluster scheduling error mapped cleanly to HTTP / OASP status codes.
#[derive(Debug, Clone, thiserror::Error)]
pub enum ClusterError {
    #[error("unknown cluster model '{0}'")]
    UnknownModel(String),
    #[error(
        "wired memory guardrail exceeded for model '{model_id}' (needs {est_wired_gb:.1} GiB, max available headroom {max_headroom_gb:.1} GiB under soft={soft_wired_gb:.1}/hard={hard_wired_gb:.1} GiB)"
    )]
    WiredMemoryCapExceeded {
        model_id: String,
        est_wired_gb: f64,
        max_headroom_gb: f64,
        soft_wired_gb: f64,
        hard_wired_gb: f64,
    },
    #[error("admission queue full for model '{model_id}' (capacity={capacity})")]
    AdmissionQueueFull { model_id: String, capacity: usize },
    #[error("timed out waiting {timeout_secs}s for model '{model_id}' to load")]
    LoadTimeout { model_id: String, timeout_secs: u64 },
    #[error("no reachable cluster node available for model '{0}'")]
    NodeUnavailable(String),
    #[error("failed to start worker for '{model_id}' on node '{node_id}': {message}")]
    WorkerStartFailed {
        model_id: String,
        node_id: String,
        message: String,
    },
}

impl ClusterError {
    pub fn http_status(&self) -> u16 {
        match self {
            Self::UnknownModel(_) => 404,
            Self::WiredMemoryCapExceeded { .. } => 507,
            Self::AdmissionQueueFull { .. } => 429,
            Self::LoadTimeout { .. } => 504,
            Self::NodeUnavailable(_) => 503,
            Self::WorkerStartFailed { .. } => 502,
        }
    }

    pub fn error_code(&self) -> &'static str {
        match self {
            Self::UnknownModel(_) => "model_not_found",
            Self::WiredMemoryCapExceeded { .. } => "wired_memory_cap_exceeded",
            Self::AdmissionQueueFull { .. } => "admission_queue_full",
            Self::LoadTimeout { .. } => "model_load_timeout",
            Self::NodeUnavailable(_) => "cluster_node_unavailable",
            Self::WorkerStartFailed { .. } => "worker_start_failed",
        }
    }
}

/// RAII lease on an active model replica. Increments `active_slots` on acquire and
/// atomically decrements `active_slots` + refreshes `last_used_ms` on drop.
pub struct ReplicaLease {
    pub replica_id: String,
    pub model_id: String,
    pub node_id: String,
    pub base_url: String,
    pub token: Option<String>,
    pub prefix_affinity_hit: bool,
    active_slots: Arc<AtomicUsize>,
    last_used_ms: Arc<AtomicU64>,
    client: reqwest::Client,
}

impl ReplicaLease {
    pub fn api_root(&self) -> String {
        let trimmed = self.base_url.trim_end_matches('/');
        if let Some(root) = trimmed.strip_suffix("/v1/responses") {
            root.to_string()
        } else if let Some(root) = trimmed.strip_suffix("/v1") {
            root.to_string()
        } else {
            trimmed.to_string()
        }
    }

    /// Forward raw OpenAI `/v1/chat/completions` JSON payload (supports JSON & SSE streaming).
    pub async fn post_chat_completions(
        &self,
        raw_body: Vec<u8>,
        accept: Option<&str>,
    ) -> Result<reqwest::Response, (u16, String)> {
        let url = format!("{}/v1/chat/completions", self.api_root());
        let mut req = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/json")
            .body(raw_body);
        if let Some(acc) = accept {
            req = req.header(ACCEPT, acc);
        }
        if let Some(ref tok) = self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        req.send()
            .await
            .map_err(|e| (502, format!("cluster upstream {url} failed: {e}")))
    }

    /// Build a `ResponsesUpstream` pointing directly at this leased replica.
    pub fn responses_upstream(&self) -> crate::handlers::responses::ResponsesUpstream {
        crate::handlers::responses::ResponsesUpstream::with_client(
            self.client.clone(),
            self.base_url.clone(),
            self.token.clone(),
        )
    }
}

impl Drop for ReplicaLease {
    fn drop(&mut self) {
        self.active_slots.fetch_sub(1, Ordering::AcqRel);
        self.last_used_ms.store(now_ms(), Ordering::Release);
    }
}

/// Request body for `POST /v1/cluster/rebalance`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RebalanceRequest {
    #[serde(default)]
    pub mode: Option<ClusterMode>,
    /// `"sweep" | "evict_idle" | "evict_model" | "preload" | "scale"`
    #[serde(default)]
    pub action: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub target_replicas: Option<usize>,
    #[serde(default)]
    pub force: Option<bool>,
    #[serde(default)]
    pub dedicated_elastic_nodes: Option<Vec<String>>,
}

/// Summary returned by `POST /v1/cluster/rebalance`.
#[derive(Debug, Clone, Serialize)]
pub struct RebalanceReport {
    pub ok: bool,
    pub mode: String,
    pub action: String,
    pub evicted_replicas: Vec<String>,
    pub started_replicas: Vec<String>,
    pub notes: Vec<String>,
}

/// Entry used by `GET /v1/models` and `oasp/hello` to advertise loaded + cold cluster models.
#[derive(Debug, Clone, Serialize)]
pub struct ClusterModelAdvertisement {
    pub model_id: String,
    pub modality: String,
    /// `"loaded" | "loading" | "cold"`
    pub state: String,
    pub replicas: usize,
    pub max_replicas: usize,
    pub pinned: bool,
    pub est_wired_gb: f64,
    pub tp_size: usize,
    pub endpoints: Vec<String>,
    pub max_model_len: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub local_in_process: bool,
    /// True if configured as VLM/OCR, marked `vision: true` in policy, or dynamically
    /// discovered with `"vision": true` via live replica `/health` or `/v1/models`.
    pub vision: bool,
    /// Live parallel topology discovered via `/health` (arbitrary `DP × TP / EP / nnodes`).
    pub topology: Option<crate::backend::ParallelTopology>,
}

// ============================================================================
// Internal Scheduler State
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplicaState {
    Ready,
    Evicting,
}

#[derive(Clone, Debug, Default)]
struct KvDirectorySnapshot {
    epoch: u64,
    count: usize,
    ram_entries: usize,
    disk_entries: usize,
    max_tokens: usize,
    /// `kv_hash -> warm_score` (`tokens * 2 + tier_bonus`, where L1.5 RAM > L2 NVMe).
    entry_scores: HashMap<String, u64>,
}

struct ReplicaRecord {
    replica_id: String,
    model_id: String,
    node_id: String,
    worker_id: Option<String>,
    base_url: String,
    port: u16,
    token: Option<String>,
    is_static: bool,
    state: ReplicaState,
    est_wired_gb: f64,
    max_slots: usize,
    active_slots: Arc<AtomicUsize>,
    remote_active_slots: usize,
    started_at_ms: u64,
    last_used_ms: Arc<AtomicU64>,
    prefix_hits: u64,
    kv_dir: Option<KvDirectorySnapshot>,
    healthy: bool,
    consecutive_failures: u32,
    discovered_vision: bool,
    discovered_max_model_len: Option<u64>,
    discovered_max_output_tokens: Option<u64>,
    discovered_topology: Option<crate::backend::ParallelTopology>,
}

struct NodeRuntimeState {
    config: NodeConfig,
    last_status: Option<NodeStatus>,
    last_heartbeat_ms: u64,
    reachable: bool,
    consecutive_poll_failures: u32,
    /// False when a node is cordoned, draining, or marked offline by dynamic lifecycle ops.
    schedulable: bool,
    /// Accelerator architecture reported by node hardware fingerprint (`mlx | ascend | cuda | cpu`).
    arch: String,
    /// Model IDs verified on this node's local NVMe/disk (placement locality preference).
    disk_models: HashSet<String>,
    /// Optimistically reserved wired GiB while a worker spawn is in flight on this node.
    reserved_wired_gb: f64,
}

impl NodeRuntimeState {
    fn current_wired_gb(&self) -> f64 {
        self.last_status
            .as_ref()
            .map(|s| s.wired_gb)
            .unwrap_or(0.0)
    }

    fn effective_wired_gb(&self) -> f64 {
        self.current_wired_gb() + self.reserved_wired_gb
    }

    fn free_reclaimable_gb(&self) -> f64 {
        self.last_status
            .as_ref()
            .map(|s| s.free_reclaimable_gb)
            .unwrap_or(self.config.total_mem_gb)
    }
}

#[derive(Clone, Debug)]
enum LoadOutcome {
    Pending,
    Ready,
    Failed(ClusterError),
}

struct PendingModelLoad {
    rx: watch::Receiver<LoadOutcome>,
    waiters: usize,
    target_node: Option<String>,
}

#[derive(Default)]
struct ScaleOutTracker {
    pressure_since: Option<Instant>,
    in_flight: bool,
    timer_armed: bool,
}

#[derive(Default, Clone, Serialize)]
pub struct ClusterMetrics {
    pub total_loads: u64,
    pub total_evictions: u64,
    pub total_scale_outs: u64,
    pub total_contention_deferrals: u64,
    pub total_wired_cap_rejections: u64,
    pub total_prefix_affinity_hits: u64,
    pub total_requests_routed: u64,
}

struct SchedulerState {
    config: ClusterConfig,
    nodes: HashMap<String, NodeRuntimeState>,
    replicas: HashMap<String, ReplicaRecord>,
    pending_loads: HashMap<String, PendingModelLoad>,
    scale_trackers: HashMap<String, ScaleOutTracker>,
    /// Active OASP `ctx.pin` leases: `ctx_id -> (replica_id, pinned_until_ms)`.
    pinned_ctxs: HashMap<String, (String, u64)>,
    /// Observed warm prefix ownership verified against `/v1/oasp/kv/directory` epochs:
    /// `(model_id, prefix_hash) -> (replica_id, kv_epoch, updated_ms)`.
    prefix_owners: HashMap<(String, u64), (String, u64, u64)>,
    metrics: ClusterMetrics,
    /// Optional synthetic override for primary distributed active slots (useful for tests/telemetry).
    primary_active_override: Option<usize>,
}

impl SchedulerState {
    fn new(config: ClusterConfig) -> Self {
        let mut nodes = HashMap::new();
        for n in &config.nodes {
            nodes.insert(
                n.node_id.clone(),
                NodeRuntimeState {
                    config: n.clone(),
                    last_status: None,
                    last_heartbeat_ms: 0,
                    reachable: true,
                    consecutive_poll_failures: 0,
                    schedulable: true,
                    arch: "mlx".to_string(),
                    disk_models: HashSet::new(),
                    reserved_wired_gb: 0.0,
                },
            );
        }

        let mut replicas = HashMap::new();
        let now = now_ms();
        for model in config.models.iter().filter(|m| m.enabled) {
            for su in &model.static_upstreams {
                let port = reqwest::Url::parse(&su.base_url)
                    .ok()
                    .and_then(|u| u.port_or_known_default())
                    .unwrap_or(80);
                replicas.insert(
                    su.replica_id.clone(),
                    ReplicaRecord {
                        replica_id: su.replica_id.clone(),
                        model_id: model.model_id.clone(),
                        node_id: su.node_id.clone(),
                        worker_id: None,
                        base_url: su.base_url.trim_end_matches('/').to_string(),
                        port,
                        token: su.token.clone(),
                        is_static: true,
                        state: ReplicaState::Ready,
                        est_wired_gb: model.est_wired_gb,
                        max_slots: su.max_slots.unwrap_or(model.max_slots).max(1),
                        active_slots: Arc::new(AtomicUsize::new(0)),
                        remote_active_slots: 0,
                        started_at_ms: now,
                        last_used_ms: Arc::new(AtomicU64::new(now)),
                        prefix_hits: 0,
                        kv_dir: None,
                        healthy: true,
                        consecutive_failures: 0,
                        discovered_vision: model.vision || matches!(model.modality.as_str(), "vlm" | "ocr"),
                        discovered_max_model_len: model.max_model_len,
                        discovered_max_output_tokens: model.max_output_tokens,
                        discovered_topology: None,
                    },
                );
            }
        }

        Self {
            config,
            nodes,
            replicas,
            pending_loads: HashMap::new(),
            scale_trackers: HashMap::new(),
            pinned_ctxs: HashMap::new(),
            prefix_owners: HashMap::new(),
            metrics: ClusterMetrics::default(),
            primary_active_override: None,
        }
    }

    fn prune_expired_pins(&mut self, now: u64) {
        self.pinned_ctxs.retain(|_, (_, until)| *until > now);
    }

    fn live_pin_count(&self, replica_id: &str, now: u64) -> usize {
        self.pinned_ctxs
            .values()
            .filter(|(rid, until)| rid == replica_id && *until > now)
            .count()
    }

    fn ready_replica_count(&self, model_id: &str) -> usize {
        self.replicas
            .values()
            .filter(|r| r.model_id == model_id && r.state == ReplicaState::Ready && r.healthy)
            .count()
    }

    fn resolve_remote_model_id(&self, requested: &str) -> Option<String> {
        let target = if requested.is_empty() {
            self.config.default_model.as_deref()?
        } else {
            requested
        };
        self.config
            .find_model_policy(target)
            .filter(|p| !p.local_in_process)
            .map(|p| p.model_id.clone())
    }

    fn primary_distributed_active_slots(&self) -> usize {
        if let Some(ov) = self.primary_active_override {
            return ov;
        }
        let mut total = 0usize;
        for r in self.replicas.values() {
            if r.state != ReplicaState::Ready {
                continue;
            }
            let is_primary = self
                .config
                .find_model_policy(&r.model_id)
                .is_some_and(ModelPolicy::is_primary_llm);
            if is_primary {
                let local = r.active_slots.load(Ordering::Acquire);
                total = total.saturating_add(local.max(r.remote_active_slots));
            }
        }
        total
    }

    /// Adopt any live `ready` workers reported by `ominix-node` that are not yet tracked
    /// in `self.replicas` (e.g. surviving across an `ominix-api` hot-reload).
    fn adopt_reported_workers(&mut self, node_id: &str, workers: &[WorkerInfo], now: u64) {
        let Some(worker_host) = self
            .nodes
            .get(node_id)
            .map(|n| n.config.resolved_worker_host())
        else {
            return;
        };

        for w in workers {
            if !w.state.eq_ignore_ascii_case("ready") {
                continue;
            }
            let Some(policy) = self.config.find_model_policy(&w.model_id).cloned() else {
                continue;
            };
            if !policy.enabled || policy.local_in_process {
                continue;
            }
            let already_tracked = self.replicas.values().any(|r| {
                r.node_id == node_id
                    && (r.worker_id.as_deref() == Some(w.worker_id.as_str()) || r.port == w.port)
            });
            if already_tracked {
                continue;
            }
            let model_replica_count = self
                .replicas
                .values()
                .filter(|r| r.model_id == policy.model_id && r.state != ReplicaState::Evicting)
                .count();
            if policy.max_replicas > 0 && model_replica_count >= policy.max_replicas {
                continue;
            }

            let seq = REPLICA_SEQ.fetch_add(1, Ordering::Relaxed);
            let replica_id = format!("{}-{}-{}", policy.model_id, node_id, seq);
            let base_url = format!("http://{}:{}", worker_host, w.port);
            let est_wired_gb = if w.est_wired_gb > 0.0 {
                w.est_wired_gb
            } else {
                policy.est_wired_gb
            };
            self.replicas.insert(
                replica_id.clone(),
                ReplicaRecord {
                    replica_id: replica_id.clone(),
                    model_id: policy.model_id.clone(),
                    node_id: node_id.to_string(),
                    worker_id: Some(w.worker_id.clone()),
                    base_url: base_url.clone(),
                    port: w.port,
                    token: None,
                    is_static: false,
                    state: ReplicaState::Ready,
                    est_wired_gb,
                    max_slots: policy.max_slots.max(1),
                    active_slots: Arc::new(AtomicUsize::new(0)),
                    remote_active_slots: w.active_slots,
                    started_at_ms: if w.started_at_ms > 0 {
                        w.started_at_ms
                    } else {
                        now
                    },
                    last_used_ms: Arc::new(AtomicU64::new(now)),
                    prefix_hits: 0,
                    kv_dir: None,
                    healthy: true,
                    consecutive_failures: 0,
                    discovered_vision: policy.vision
                        || matches!(policy.modality.as_str(), "vlm" | "ocr"),
                    discovered_max_model_len: policy.max_model_len,
                    discovered_max_output_tokens: policy.max_output_tokens,
                    discovered_topology: None,
                },
            );
            tracing::info!(
                model = %policy.model_id,
                replica_id = %replica_id,
                worker_id = %w.worker_id,
                node = %node_id,
                base_url = %base_url,
                "Adopted pre-existing live worker from node heartbeat"
            );
        }
    }
}

struct VictimSpec {
    replica_id: String,
    model_id: String,
    node_id: String,
    agent_url: String,
    token: Option<String>,
    worker_id: Option<String>,
    port: u16,
    est_wired_gb: f64,
}

struct PlacementPlan {
    node_id: String,
    agent_url: String,
    worker_host: String,
    token: Option<String>,
    soft_wired_gb: f64,
    hard_wired_gb: f64,
    victims: Vec<VictimSpec>,
}

// ============================================================================
// ClusterScheduler
// ============================================================================

/// Control-plane cluster scheduler & dynamic model placement engine (ADR 0005).
pub struct ClusterScheduler {
    inner: RwLock<SchedulerState>,
    agent_client: NodeAgentClient,
    upstream_client: reqwest::Client,
    topology_registry: std::sync::RwLock<Option<Arc<super::ClusterTopologyRegistry>>>,
}

impl ClusterScheduler {
    pub fn new(config: ClusterConfig) -> Arc<Self> {
        let timeout_secs = std::env::var("OMINIX_UPSTREAM_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1_800);
        let upstream_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(timeout_secs))
            .no_proxy()
            .build()
            .expect("cluster upstream reqwest client");
        Arc::new(Self {
            inner: RwLock::new(SchedulerState::new(config)),
            agent_client: NodeAgentClient::new(),
            upstream_client,
            topology_registry: std::sync::RwLock::new(None),
        })
    }

    /// Attach the global [`ClusterTopologyRegistry`] so polled node telemetry (`wired_gb`,
    /// `free_reclaimable_gb`, `workers`, `disk_models`, and reachability) mirrors live into
    /// `/v1/ops/topology`, `/v1/ops/telemetry`, and `/metrics`.
    pub fn attach_topology_registry(&self, registry: Arc<super::ClusterTopologyRegistry>) {
        if let Ok(mut guard) = self.topology_registry.write() {
            *guard = Some(registry);
        }
    }

    fn attached_topology_registry(&self) -> Option<Arc<super::ClusterTopologyRegistry>> {
        self.topology_registry
            .read()
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// Spawn background heartbeat poller & idle/proactive eviction maintenance loop.
    pub fn spawn_background_loops(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let sched = Arc::clone(self);
        tokio::spawn(async move {
            // Initial telemetry sync + min_replicas boot.
            sched.refresh_node_telemetry().await;
            let _ = sched.ensure_min_replicas().await;

            let (hb_ms, sweep_ms) = {
                let st = sched.inner.read().await;
                (
                    st.config.heartbeat_interval_ms.max(100),
                    st.config.evict_sweep_interval_ms.max(200),
                )
            };
            let mut hb_tick = tokio::time::interval(Duration::from_millis(hb_ms));
            let mut sweep_tick = tokio::time::interval(Duration::from_millis(sweep_ms));
            hb_tick.tick().await;
            sweep_tick.tick().await;

            loop {
                tokio::select! {
                    _ = hb_tick.tick() => {
                        sched.refresh_node_telemetry().await;
                    }
                    _ = sweep_tick.tick() => {
                        let _ = sched.run_maintenance_sweep(false).await;
                    }
                }
            }
        })
    }

    /// Check whether this cluster scheduler claims a given `model_name` for remote routing.
    /// True when `model_name` resolves to a dynamically managed elastic cluster model
    /// (e.g. `PAT-orchestrator`, `Qwen4-35B-A3B`) rather than the primary static KDN model.
    pub async fn is_elastic_model(&self, model_name: &str) -> bool {
        let st = self.inner.read().await;
        let Some(canonical) = st.resolve_remote_model_id(model_name) else {
            return false;
        };
        st.config
            .models
            .iter()
            .find(|m| m.enabled && m.model_id == canonical)
            .is_some_and(|m| !m.is_primary_distributed && m.static_upstreams.is_empty() && !m.launch_cmd.is_empty())
    }

    pub async fn routes_model(&self, model_name: &str) -> bool {
        self.inner
            .read()
            .await
            .resolve_remote_model_id(model_name)
            .is_some()
    }

    /// True if `model_name` must be rejected on chat/responses routes:
    /// - matches a model explicitly configured with `"enabled": false`, OR
    /// - `strict_models` is `true` and a non-empty `model_name` does not match any enabled model.
    pub async fn is_model_rejected(&self, model_name: &str) -> bool {
        let st = self.inner.read().await;
        if model_name.is_empty() {
            return match st.config.default_model.as_deref() {
                Some(def) => !st.config.is_model_allowed(def),
                None => false,
            };
        }
        !st.config.is_model_allowed(model_name)
    }

    /// True if a local in-process model (e.g., `qwen3-asr`, `qwen3-tts-customvoice`, `qwen3-tts-base`)
    /// is permitted by `cluster.json` (`enabled: true` when declared, or `!strict_models` when undeclared).
    pub async fn is_local_model_allowed(&self, model_name: &str) -> bool {
        self.inner.read().await.config.is_model_allowed(model_name)
    }

    /// Hot-reload cluster config from `OMINIX_CLUSTER_CONFIG` on disk without restarting `ominix-api`.
    pub async fn reload_from_env(&self) -> Result<Value, (u16, String)> {
        let new_cfg = ClusterConfig::from_env()
            .map_err(|e| (400, format!("invalid cluster config: {e}")))?
            .ok_or_else(|| {
                (
                    400,
                    "OMINIX_CLUSTER_CONFIG is not set; nothing to reload".to_string(),
                )
            })?;
        self.reload_config(new_cfg).await
    }

    /// Apply a validated new [`ClusterConfig`] live: updates enabled/disabled models,
    /// stops idle dynamic replicas for newly-disabled models, and updates static upstreams.
    pub async fn reload_config(&self, new_cfg: ClusterConfig) -> Result<Value, (u16, String)> {
        new_cfg.validate().map_err(|e| (400, e))?;
        let now = now_ms();
        let victims: Vec<VictimSpec> = {
            let mut st = self.inner.write().await;

            // Sync nodes (preserve live heartbeat state for existing nodes).
            let mut new_nodes = HashMap::new();
            for nc in &new_cfg.nodes {
                if let Some(mut existing) = st.nodes.remove(&nc.node_id) {
                    existing.config = nc.clone();
                    new_nodes.insert(nc.node_id.clone(), existing);
                } else {
                    new_nodes.insert(
                        nc.node_id.clone(),
                        NodeRuntimeState {
                            config: nc.clone(),
                            last_status: None,
                            last_heartbeat_ms: 0,
                            reachable: false,
                            consecutive_poll_failures: 0,
                            schedulable: true,
                            arch: "mlx".to_string(),
                            disk_models: HashSet::new(),
                            reserved_wired_gb: 0.0,
                        },
                    );
                }
            }
            st.nodes = new_nodes;

            // Stop idle dynamic replicas whose model is now disabled or removed.
            let mut specs = Vec::new();
            let disable_rids: Vec<String> = st
                .replicas
                .values()
                .filter(|r| {
                    !r.is_static
                        && r.state == ReplicaState::Ready
                        && r.active_slots.load(Ordering::Acquire) == 0
                        && new_cfg.find_model_policy(&r.model_id).is_none()
                })
                .map(|r| r.replica_id.clone())
                .collect();
            for rid in disable_rids {
                if let Some(rep) = st.replicas.get_mut(&rid) {
                    let node_id = rep.node_id.clone();
                    let worker_id = rep.worker_id.clone();
                    let port = rep.port;
                    let est_wired_gb = rep.est_wired_gb;
                    let model_id = rep.model_id.clone();
                    rep.state = ReplicaState::Evicting;
                    if let Some(node) = st.nodes.get(&node_id) {
                        specs.push(VictimSpec {
                            replica_id: rid,
                            model_id,
                            node_id,
                            agent_url: node.config.agent_url.clone(),
                            token: node.config.token.clone(),
                            worker_id,
                            port,
                            est_wired_gb,
                        });
                    }
                }
            }

            // Reconcile static upstreams for enabled models.
            let mut desired_static = HashSet::new();
            for model in new_cfg.models.iter().filter(|m| m.enabled) {
                for su in &model.static_upstreams {
                    desired_static.insert(su.replica_id.clone());
                    let port = reqwest::Url::parse(&su.base_url)
                        .ok()
                        .and_then(|u| u.port_or_known_default())
                        .unwrap_or(80);
                    st.replicas.entry(su.replica_id.clone()).or_insert_with(|| ReplicaRecord {
                        replica_id: su.replica_id.clone(),
                        model_id: model.model_id.clone(),
                        node_id: su.node_id.clone(),
                        worker_id: None,
                        base_url: su.base_url.trim_end_matches('/').to_string(),
                        port,
                        token: su.token.clone(),
                        is_static: true,
                        state: ReplicaState::Ready,
                        est_wired_gb: model.est_wired_gb,
                        max_slots: su.max_slots.unwrap_or(model.max_slots).max(1),
                        active_slots: Arc::new(AtomicUsize::new(0)),
                        remote_active_slots: 0,
                        started_at_ms: now,
                        last_used_ms: Arc::new(AtomicU64::new(now)),
                        prefix_hits: 0,
                        kv_dir: None,
                        healthy: true,
                        consecutive_failures: 0,
                        discovered_vision: model.vision || matches!(model.modality.as_str(), "vlm" | "ocr"),
                        discovered_max_model_len: model.max_model_len,
                        discovered_max_output_tokens: model.max_output_tokens,
                        discovered_topology: None,
                    });
                }
            }
            st.replicas
                .retain(|rid, r| !r.is_static || desired_static.contains(rid));

            st.config = new_cfg;
            specs
        };

        let mut evicted = Vec::new();
        for v in &victims {
            if self.stop_victim_worker(v).await.is_ok() {
                evicted.push(v.replica_id.clone());
            }
        }
        self.refresh_node_telemetry().await;
        let started = self.ensure_min_replicas().await;

        let (enabled_models, disabled_models, strict_models) = {
            let st = self.inner.read().await;
            let en: Vec<String> = st
                .config
                .models
                .iter()
                .filter(|m| m.enabled)
                .map(|m| m.model_id.clone())
                .collect();
            let dis: Vec<String> = st
                .config
                .models
                .iter()
                .filter(|m| !m.enabled)
                .map(|m| m.model_id.clone())
                .collect();
            (en, dis, st.config.strict_models)
        };
        Ok(json!({
            "ok": true,
            "strict_models": strict_models,
            "enabled_models": enabled_models,
            "disabled_models": disabled_models,
            "evicted_replicas": evicted,
            "started_replicas": started,
        }))
    }

    /// Register or update a dynamically joined node so it immediately participates in
    /// elastic on-demand placement without restarting `ominix-api` (PRD §1.6).
    pub async fn upsert_dynamic_node(
        &self,
        config: NodeConfig,
        status: Option<NodeStatus>,
        arch: String,
        disk_models: Vec<String>,
    ) {
        let now = now_ms();
        let node_id = config.node_id.clone();
        let reported_workers: Vec<WorkerInfo> = status
            .as_ref()
            .map(|s| s.workers.clone())
            .unwrap_or_default();
        let disk_set: HashSet<String> = disk_models.into_iter().collect();
        let mut st = self.inner.write().await;
        if let Some(existing) = st.nodes.get_mut(&config.node_id) {
            existing.config = config;
            if status.is_some() {
                existing.last_status = status;
            }
            existing.last_heartbeat_ms = now;
            existing.reachable = true;
            existing.schedulable = true;
            existing.arch = arch;
            if !disk_set.is_empty() {
                existing.disk_models = disk_set;
            }
        } else {
            st.nodes.insert(
                config.node_id.clone(),
                NodeRuntimeState {
                    config,
                    last_status: status,
                    last_heartbeat_ms: now,
                    reachable: true,
                    consecutive_poll_failures: 0,
                    schedulable: true,
                    arch,
                    disk_models: disk_set,
                    reserved_wired_gb: 0.0,
                },
            );
        }
        if !reported_workers.is_empty() {
            st.adopt_reported_workers(&node_id, &reported_workers, now);
        }
    }

    /// Update a dynamically joined node's live telemetry from a pushed heartbeat.
    pub async fn record_node_heartbeat_status(&self, node_id: &str, status: NodeStatus) {
        let now = now_ms();
        let reported_workers = status.workers.clone();
        let mut st = self.inner.write().await;
        if let Some(node) = st.nodes.get_mut(node_id) {
            if let Some(ref hw) = status.hardware {
                node.arch = hw.arch.clone();
            }
            if !status.disk_models.is_empty() {
                node.disk_models = status
                    .disk_models
                    .iter()
                    .map(|d| d.model_id.clone())
                    .collect();
            }
            node.last_status = Some(status);
            node.last_heartbeat_ms = now;
            node.reachable = true;
        }
        if !reported_workers.is_empty() {
            st.adopt_reported_workers(node_id, &reported_workers, now);
        }
    }

    /// Mark a node cordoned/unschedulable or schedulable again.
    pub async fn set_node_schedulable(&self, node_id: &str, schedulable: bool) -> bool {
        let mut st = self.inner.write().await;
        if let Some(n) = st.nodes.get_mut(node_id) {
            n.schedulable = schedulable;
            true
        } else {
            false
        }
    }

    /// Gracefully drain all idle dynamic workers on `node_id` (and mark node unschedulable).
    /// Returns `(evicted_replica_ids, remaining_active_slots)`.
    pub async fn drain_node_workers(&self, node_id: &str, force: bool) -> (Vec<String>, usize) {
        let (victims, remaining_active) = {
            let mut st = self.inner.write().await;
            if let Some(n) = st.nodes.get_mut(node_id) {
                n.schedulable = false;
            }
            let mut active_sum = 0usize;
            let mut victim_rids = Vec::new();
            for r in st.replicas.values() {
                if r.node_id != node_id {
                    continue;
                }
                let active = r.active_slots.load(Ordering::Acquire);
                active_sum += active;
                if !r.is_static && r.state == ReplicaState::Ready && (force || active == 0) {
                    victim_rids.push(r.replica_id.clone());
                }
            }
            let mut specs = Vec::new();
            for rid in victim_rids {
                if let Some(rep) = st.replicas.get_mut(&rid) {
                    let worker_id = rep.worker_id.clone();
                    let port = rep.port;
                    let est_wired_gb = rep.est_wired_gb;
                    let model_id = rep.model_id.clone();
                    rep.state = ReplicaState::Evicting;
                    if let Some(node) = st.nodes.get(node_id) {
                        specs.push(VictimSpec {
                            replica_id: rid,
                            model_id,
                            node_id: node_id.to_string(),
                            agent_url: node.config.agent_url.clone(),
                            token: node.config.token.clone(),
                            worker_id,
                            port,
                            est_wired_gb,
                        });
                    }
                }
            }
            (specs, active_sum)
        };
        let mut evicted = Vec::new();
        for v in &victims {
            if self.stop_victim_worker(v).await.is_ok() {
                evicted.push(v.replica_id.clone());
            }
        }
        (evicted, remaining_active)
    }

    /// Remove a node cleanly after drain/leave.
    pub async fn remove_dynamic_node(&self, node_id: &str, force: bool) -> Vec<String> {
        let (evicted, _) = self.drain_node_workers(node_id, force).await;
        let mut st = self.inner.write().await;
        st.nodes.remove(node_id);
        st.replicas.retain(|_, r| r.node_id != node_id);
        evicted
    }

    /// Single-Flight explicit on-demand model loader (`POST /v1/models/load`, `/v1/ops/models/load`).
    /// Concurrent callers for the same cold model share ONE single-flight worker boot (zero thundering herd).
    pub async fn load_model_single_flight(
        self: &Arc<Self>,
        requested_model: &str,
        preferred_node: Option<&str>,
    ) -> Result<Value, ClusterError> {
        let canonical = self
            .resolve_model_id(requested_model)
            .await
            .ok_or_else(|| ClusterError::UnknownModel(requested_model.to_string()))?;

        // Fast path: already loaded (unless a specific preferred_node doesn't host it yet and capacity allows).
        {
            let st = self.inner.read().await;
            let ready: Vec<String> = st
                .replicas
                .values()
                .filter(|r| r.model_id == canonical && r.state == ReplicaState::Ready && r.healthy)
                .map(|r| r.replica_id.clone())
                .collect();
            let already_on_preferred = preferred_node.is_none_or(|pn| {
                st.replicas
                    .values()
                    .any(|r| r.model_id == canonical && r.node_id == pn && r.state == ReplicaState::Ready)
            });
            if !ready.is_empty() && already_on_preferred {
                return Ok(json!({
                    "ok": true,
                    "model_id": canonical,
                    "state": "ready",
                    "coalesced": false,
                    "replicas": ready,
                }));
            }
        }

        // Coalesce concurrent cold-load requests via single-flight `pending_loads` watch channel.
        let (mut rx, load_timeout, coalesced) = {
            let mut st = self.inner.write().await;
            let cap = st.config.pending_queue_capacity;
            let timeout = Duration::from_secs(st.config.load_wait_timeout_secs.max(5));

            if let Some(pending) = st.pending_loads.get_mut(&canonical) {
                if pending.waiters >= cap {
                    return Err(ClusterError::AdmissionQueueFull {
                        model_id: canonical,
                        capacity: cap,
                    });
                }
                pending.waiters += 1;
                (pending.rx.clone(), timeout, true)
            } else {
                let (tx, rx) = watch::channel(LoadOutcome::Pending);
                st.pending_loads.insert(
                    canonical.clone(),
                    PendingModelLoad {
                        rx: rx.clone(),
                        waiters: 1,
                        target_node: preferred_node.map(str::to_string),
                    },
                );
                let sched = Arc::clone(self);
                let mid = canonical.clone();
                let pref = preferred_node.map(str::to_string);
                tokio::spawn(async move {
                    let outcome = match sched
                        .boot_replica_for_model_on_node(&mid, 220, false, pref.as_deref())
                        .await
                    {
                        Ok(_) => LoadOutcome::Ready,
                        Err(err) => LoadOutcome::Failed(err),
                    };
                    let _ = tx.send(outcome);
                    sched.inner.write().await.pending_loads.remove(&mid);
                });
                (rx, timeout, false)
            }
        };

        let wait_res = tokio::time::timeout(load_timeout, async {
            loop {
                let current = rx.borrow().clone();
                match current {
                    LoadOutcome::Pending => {
                        if rx.changed().await.is_err() {
                            break LoadOutcome::Failed(ClusterError::NodeUnavailable(
                                canonical.clone(),
                            ));
                        }
                    }
                    done => break done,
                }
            }
        })
        .await;

        {
            let mut st = self.inner.write().await;
            if let Some(pending) = st.pending_loads.get_mut(&canonical) {
                pending.waiters = pending.waiters.saturating_sub(1);
            }
        }

        match wait_res {
            Err(_) => Err(ClusterError::LoadTimeout {
                model_id: canonical,
                timeout_secs: load_timeout.as_secs(),
            }),
            Ok(LoadOutcome::Ready) => {
                let reps: Vec<String> = self
                    .ready_replicas_for_model(&canonical)
                    .await
                    .into_iter()
                    .map(|(rid, _)| rid)
                    .collect();
                Ok(json!({
                    "ok": true,
                    "model_id": canonical,
                    "state": "ready",
                    "coalesced": coalesced,
                    "replicas": reps,
                }))
            }
            Ok(LoadOutcome::Failed(err)) => Err(err),
            Ok(LoadOutcome::Pending) => Err(ClusterError::NodeUnavailable(canonical)),
        }
    }

    /// Graceful on-demand model unloader (`POST /v1/models/unload`, `/v1/ops/models/unload`).
    pub async fn unload_model_on_demand(
        &self,
        requested_model: &str,
        node_id: Option<&str>,
        force: bool,
    ) -> Result<Value, (u16, String)> {
        let canonical = self
            .resolve_model_id(requested_model)
            .await
            .ok_or_else(|| (404, format!("unknown cluster model '{requested_model}'")))?;

        let (victims, skipped_active) = {
            let mut st = self.inner.write().await;
            let mut specs = Vec::new();
            let mut active_blocked = 0usize;
            let rids: Vec<String> = st
                .replicas
                .values()
                .filter(|r| {
                    r.model_id == canonical
                        && !r.is_static
                        && r.state == ReplicaState::Ready
                        && node_id.is_none_or(|nid| r.node_id == nid)
                })
                .map(|r| r.replica_id.clone())
                .collect();
            for rid in rids {
                if let Some(rep) = st.replicas.get_mut(&rid) {
                    let active = rep.active_slots.load(Ordering::Acquire);
                    if active > 0 && !force {
                        active_blocked += 1;
                        continue;
                    }
                    let nid = rep.node_id.clone();
                    let worker_id = rep.worker_id.clone();
                    let port = rep.port;
                    let est_wired_gb = rep.est_wired_gb;
                    rep.state = ReplicaState::Evicting;
                    if let Some(node) = st.nodes.get(&nid) {
                        specs.push(VictimSpec {
                            replica_id: rid,
                            model_id: canonical.clone(),
                            node_id: nid,
                            agent_url: node.config.agent_url.clone(),
                            token: node.config.token.clone(),
                            worker_id,
                            port,
                            est_wired_gb,
                        });
                    }
                }
            }
            (specs, active_blocked)
        };

        let mut unloaded = Vec::new();
        for v in &victims {
            if self.stop_victim_worker(v).await.is_ok() {
                unloaded.push(v.replica_id.clone());
            }
        }
        Ok(json!({
            "ok": true,
            "model_id": canonical,
            "unloaded_replicas": unloaded,
            "skipped_active_replicas": skipped_active,
        }))
    }

    /// Synchronous-friendly check if a model is configured (async read lock).
    pub async fn resolve_model_id(&self, model_name: &str) -> Option<String> {
        self.inner.read().await.resolve_remote_model_id(model_name)
    }

    /// Register an OASP `ctx.pin` lease so the scheduler protects that replica from idle eviction.
    pub async fn register_ctx_pin(&self, ctx_id: String, replica_id: String, pinned_until_ms: u64) {
        let mut st = self.inner.write().await;
        st.pinned_ctxs.insert(ctx_id, (replica_id, pinned_until_ms));
    }

    /// Remove an OASP `ctx.pin` lease (`ctx.unpin` / `ctx.drop`).
    pub async fn remove_ctx_pin(&self, ctx_id: &str) {
        self.inner.write().await.pinned_ctxs.remove(ctx_id);
    }

    /// Override primary distributed LLM active slots (for deterministic tests / external telemetry).
    #[allow(dead_code)]
    pub async fn set_primary_active_slots_hint(&self, active_slots: Option<usize>) {
        self.inner.write().await.primary_active_override = active_slots;
    }

    /// Snapshot live scheduler metrics.
    #[allow(dead_code)]
    pub async fn metrics_snapshot(&self) -> ClusterMetrics {
        self.inner.read().await.metrics.clone()
    }

    /// Return `(replica_id, node_id)` pairs for all ready replicas of `model_id`.
    #[allow(dead_code)]
    pub async fn ready_replicas_for_model(&self, model_id: &str) -> Vec<(String, String)> {
        let st = self.inner.read().await;
        let canonical = st
            .config
            .find_model_policy(model_id)
            .map(|p| p.model_id.as_str())
            .unwrap_or(model_id);
        let mut out: Vec<(String, String)> = st
            .replicas
            .values()
            .filter(|r| r.model_id == canonical && r.state == ReplicaState::Ready)
            .map(|r| (r.replica_id.clone(), r.node_id.clone()))
            .collect();
        out.sort();
        out
    }

    /// Build a `ResponsesUpstream` for a specific replica ID (e.g., for OASP `task.cancel` / `ctx.drop`).
    pub async fn upstream_for_replica(
        &self,
        replica_id: &str,
    ) -> Option<crate::handlers::responses::ResponsesUpstream> {
        let st = self.inner.read().await;
        let r = st.replicas.get(replica_id)?;
        Some(crate::handlers::responses::ResponsesUpstream::with_client(
            self.upstream_client.clone(),
            r.base_url.clone(),
            r.token.clone(),
        ))
    }

    /// Build `ResponsesUpstream` handles for all currently ready replicas (used for `DELETE /v1/responses/{id}`).
    pub async fn ready_upstreams(&self) -> Vec<crate::handlers::responses::ResponsesUpstream> {
        let st = self.inner.read().await;
        st.replicas
            .values()
            .filter(|r| r.state == ReplicaState::Ready)
            .map(|r| {
                crate::handlers::responses::ResponsesUpstream::with_client(
                    self.upstream_client.clone(),
                    r.base_url.clone(),
                    r.token.clone(),
                )
            })
            .collect()
    }

    /// List all enabled cluster models (both resident/loaded and cold/on-demand) for `GET /v1/models` and `oasp/hello`.
    pub async fn model_advertisements(&self) -> Vec<ClusterModelAdvertisement> {
        let st = self.inner.read().await;
        st.config
            .models
            .iter()
            .filter(|p| p.enabled)
            .map(|p| {
                let ready_reps: Vec<&ReplicaRecord> = st
                    .replicas
                    .values()
                    .filter(|r| r.model_id == p.model_id && r.state == ReplicaState::Ready && r.healthy)
                    .collect();
                let ready = ready_reps.len();
                let loading = st.pending_loads.contains_key(&p.model_id);
                let state = if ready > 0 || p.local_in_process {
                    "loaded"
                } else if loading {
                    "loading"
                } else {
                    "cold"
                };
                let discovered_vision = ready_reps.iter().any(|r| r.discovered_vision);
                let vision = p.vision
                    || matches!(p.modality.to_ascii_lowercase().as_str(), "vlm" | "ocr")
                    || discovered_vision;
                let discovered_mlen = ready_reps
                    .iter()
                    .find_map(|r| r.discovered_max_model_len);
                let discovered_mout = ready_reps
                    .iter()
                    .find_map(|r| r.discovered_max_output_tokens);
                let topology = ready_reps
                    .iter()
                    .find_map(|r| r.discovered_topology.clone());
                let mut endpoints = p.endpoints_for_modality();
                if vision && !endpoints.iter().any(|e| e == "/v1/files") {
                    endpoints.push("/v1/files".to_string());
                }
                ClusterModelAdvertisement {
                    model_id: p.model_id.clone(),
                    modality: p.modality.clone(),
                    state: state.to_string(),
                    replicas: ready,
                    max_replicas: p.max_replicas.max(p.static_upstreams.len()),
                    pinned: p.pinned,
                    est_wired_gb: p.est_wired_gb,
                    tp_size: topology.as_ref().map(|t| t.tp_size).unwrap_or(p.tp_size),
                    endpoints,
                    max_model_len: discovered_mlen.or(p.max_model_len),
                    max_output_tokens: discovered_mout.or(p.max_output_tokens),
                    local_in_process: p.local_in_process,
                    vision,
                    topology,
                }
            })
            .collect()
    }

    /// Snapshot unified v2 [`crate::backend::ModelCatalogEntry`] records for all enabled cluster models.
    pub async fn catalog_entries(&self) -> Vec<crate::backend::ModelCatalogEntry> {
        let st = self.inner.read().await;
        st.config
            .models
            .iter()
            .filter(|p| p.enabled)
            .map(|p| {
                let ready_reps: Vec<&ReplicaRecord> = st
                    .replicas
                    .values()
                    .filter(|r| r.model_id == p.model_id && r.state == ReplicaState::Ready && r.healthy)
                    .collect();
                let warming = st.pending_loads.contains_key(&p.model_id);
                let mut entry =
                    crate::backend::ModelCatalogEntry::from_cluster_policy(p, ready_reps.len(), warming);
                if ready_reps.iter().any(|r| r.discovered_vision) {
                    entry.vision = true;
                    if !entry.input_modalities.iter().any(|m| m == "image") {
                        if entry.input_modalities.is_empty() {
                            entry.input_modalities.push("text".into());
                        }
                        entry.input_modalities.push("image".into());
                    }
                }
                if let Some(mlen) = ready_reps.iter().find_map(|r| r.discovered_max_model_len) {
                    entry.context_window = Some(mlen);
                }
                if let Some(mout) = ready_reps.iter().find_map(|r| r.discovered_max_output_tokens) {
                    entry.max_output_tokens = Some(mout);
                }
                if let Some(topo) = ready_reps.iter().find_map(|r| r.discovered_topology.clone()) {
                    entry.topology = Some(topo);
                }
                entry
            })
            .collect()
    }

    /// Build JSON snapshot for `GET /v1/cluster/state`.
    pub async fn cluster_state_json(&self) -> Value {
        let now = now_ms();
        let st = self.inner.read().await;

        let mut node_list: Vec<Value> = st
            .nodes
            .values()
            .map(|n| {
                let soft = n.config.effective_soft_wired_gb(&st.config);
                let hard = n.config.effective_hard_wired_gb(&st.config);
                let wired = n.current_wired_gb();
                let eff = n.effective_wired_gb();
                let workers_count = st
                    .replicas
                    .values()
                    .filter(|r| r.node_id == n.config.node_id)
                    .count();
                json!({
                    "node_id": n.config.node_id,
                    "agent_url": n.config.agent_url,
                    "reachable": n.reachable,
                    "total_mem_gb": n.config.total_mem_gb,
                    "wired_gb": (wired * 100.0).round() / 100.0,
                    "reserved_wired_gb": (n.reserved_wired_gb * 100.0).round() / 100.0,
                    "free_reclaimable_gb": (n.free_reclaimable_gb() * 100.0).round() / 100.0,
                    "soft_wired_gb": soft,
                    "hard_wired_gb": hard,
                    "headroom_to_soft_gb": ((soft - eff) * 100.0).round() / 100.0,
                    "dedicated_elastic": n.config.dedicated_elastic,
                    "preference_penalty_gb": n.config.preference_penalty_gb,
                    "last_heartbeat_ms": n.last_heartbeat_ms,
                    "workers_count": workers_count,
                })
            })
            .collect();
        node_list.sort_by(|a, b| a["node_id"].as_str().cmp(&b["node_id"].as_str()));

        let models_list: Vec<Value> = st
            .config
            .models
            .iter()
            .map(|p| {
                let mut reps: Vec<Value> = st
                    .replicas
                    .values()
                    .filter(|r| r.model_id == p.model_id)
                    .map(|r| {
                        let active = r.active_slots.load(Ordering::Acquire);
                        let last_used = r.last_used_ms.load(Ordering::Acquire);
                        let pins = st.live_pin_count(&r.replica_id, now);
                        json!({
                            "replica_id": r.replica_id,
                            "node_id": r.node_id,
                            "worker_id": r.worker_id,
                            "base_url": r.base_url,
                            "port": r.port,
                            "is_static": r.is_static,
                            "state": match r.state {
                                ReplicaState::Ready => if r.healthy { "ready" } else { "unhealthy" },
                                ReplicaState::Evicting => "evicting",
                            },
                            "healthy": r.healthy,
                            "vision": r.discovered_vision,
                            "topology": r.discovered_topology,
                            "active_slots": active,
                            "max_slots": r.max_slots,
                            "est_wired_gb": r.est_wired_gb,
                            "pinned_ctxs": pins,
                            "prefix_hits": r.prefix_hits,
                            "kv_directory": r.kv_dir.as_ref().map(|d| json!({
                                "epoch": d.epoch,
                                "count": d.count,
                                "ram_entries": d.ram_entries,
                                "disk_entries": d.disk_entries,
                                "max_tokens": d.max_tokens,
                            })),
                            "age_secs": now.saturating_sub(r.started_at_ms) / 1000,
                            "idle_secs": if active > 0 { 0 } else { now.saturating_sub(last_used) / 1000 },
                        })
                    })
                    .collect();
                reps.sort_by(|a, b| a["replica_id"].as_str().cmp(&b["replica_id"].as_str()));
                let ready_count = st.ready_replica_count(&p.model_id);
                let waiters = st
                    .pending_loads
                    .get(&p.model_id)
                    .map(|pl| pl.waiters)
                    .unwrap_or(0);
                let state = if !p.enabled {
                    "disabled"
                } else if ready_count > 0 || p.local_in_process {
                    "loaded"
                } else if waiters > 0 {
                    "loading"
                } else {
                    "cold"
                };
                json!({
                    "model_id": p.model_id,
                    "enabled": p.enabled,
                    "aliases": p.aliases,
                    "modality": p.modality,
                    "state": state,
                    "pinned": p.pinned,
                    "min_replicas": p.min_replicas,
                    "max_replicas": p.max_replicas,
                    "idle_ttl_secs": p.idle_ttl_secs,
                    "min_resident_secs": p.min_resident_secs,
                    "est_wired_gb": p.est_wired_gb,
                    "tp_size": p.tp_size,
                    "active_replicas": ready_count,
                    "pending_waiters": waiters,
                    "replicas": reps,
                })
            })
            .collect();

        json!({
            "enabled": true,
            "strict_models": st.config.strict_models,
            "ts_ms": now,
            "mode": st.config.mode.as_str(),
            "primary_distributed_active_slots": st.primary_distributed_active_slots(),
            "guardrails": {
                "soft_wired_gb": st.config.soft_wired_gb,
                "hard_wired_gb": st.config.hard_wired_gb,
                "proactive_evict_wired_gb": st.config.proactive_evict_wired_gb,
            },
            "nodes": node_list,
            "models": models_list,
            "metrics": st.metrics,
        })
    }

    /// Build OASP `engine/state` replica array entries from live cluster replicas.
    pub async fn oasp_replicas_json(&self) -> Vec<Value> {
        let st = self.inner.read().await;
        let mut out: Vec<Value> = st
            .replicas
            .values()
            .filter(|r| r.state == ReplicaState::Ready)
            .map(|r| {
                let active = r.active_slots.load(Ordering::Acquire);
                json!({
                    "id": r.replica_id,
                    "node_id": r.node_id,
                    "models": [r.model_id],
                    "active_slots": active,
                    "max_slots": r.max_slots,
                    "waiting_count": st.pending_loads.get(&r.model_id).map(|p| p.waiters).unwrap_or(0),
                    "overload": active >= r.max_slots,
                })
            })
            .collect();
        out.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
        out
    }

    /// Poll all configured `ominix-node` daemons for fresh `vm_stat` telemetry and live workers,
    /// plus ready replicas' `/v1/oasp/kv/directory` for KV-aware routing (ADR 0006 Phase 4).
    pub async fn refresh_node_telemetry(&self) {
        let (node_targets, primary_static_targets, kv_dir_targets) = {
            let st = self.inner.read().await;
            let targets: Vec<(String, String, Option<String>)> = st
                .nodes
                .values()
                .map(|n| {
                    (
                        n.config.node_id.clone(),
                        n.config.agent_url.clone(),
                        n.config.token.clone(),
                    )
                })
                .collect();
            let primaries: Vec<(String, String, Option<String>)> = st
                .replicas
                .values()
                .filter(|r| {
                    r.is_static
                        && st
                            .config
                            .find_model_policy(&r.model_id)
                            .is_some_and(ModelPolicy::is_primary_llm)
                })
                .map(|r| (r.replica_id.clone(), r.base_url.clone(), r.token.clone()))
                .collect();
            let kv_targets: Vec<(String, String, Option<String>)> = st
                .replicas
                .values()
                .filter(|r| r.state == ReplicaState::Ready)
                .map(|r| (r.replica_id.clone(), r.base_url.clone(), r.token.clone()))
                .collect();
            (targets, primaries, kv_targets)
        };

        // Poll node agents in parallel.
        let mut handles = Vec::with_capacity(node_targets.len());
        for (node_id, url, token) in node_targets {
            let client = self.agent_client.clone();
            handles.push(tokio::spawn(async move {
                let res = client.get_status(&url, token.as_deref()).await;
                (node_id, res)
            }));
        }

        let mut results = Vec::with_capacity(handles.len());
        for h in handles {
            if let Ok(item) = h.await {
                results.push(item);
            }
        }

        // Poll static primary upstreams' `/v1/oasp/state` (short timeout) for Mode A contention visibility.
        let mut primary_slots: Vec<(String, usize)> = Vec::new();
        for (rid, base_url, token) in primary_static_targets {
            let url = format!("{}/v1/oasp/state", base_url.trim_end_matches('/'));
            let mut req = self
                .upstream_client
                .get(&url)
                .timeout(Duration::from_millis(500));
            if let Some(tok) = token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        if let Some(active) = val.get("active_slots").and_then(Value::as_u64) {
                            let waiting = val
                                .get("waiting_count")
                                .and_then(Value::as_u64)
                                .unwrap_or(0);
                            primary_slots.push((rid, (active + waiting) as usize));
                        }
                    }
                }
            }
        }

        // Poll ready replicas' `/health` + `/v1/oasp/kv/directory` in parallel (best-effort short timeouts).
        struct ReplicaProbeUpdate {
            rid: String,
            health_status: Option<bool>,
            vision: bool,
            max_model_len: Option<u64>,
            max_output_tokens: Option<u64>,
            topology: Option<crate::backend::ParallelTopology>,
            kv_dir: Option<KvDirectorySnapshot>,
        }
        let mut kv_handles = Vec::with_capacity(kv_dir_targets.len());
        for (rid, base_url, token) in kv_dir_targets {
            let client = self.upstream_client.clone();
            kv_handles.push(tokio::spawn(async move {
                let root = crate::backend::capabilities::normalize_api_root(&base_url);

                // 1. Dynamic `/health` probe (2xx -> healthy + topology/vision; 5xx or unreachable -> unhealthy; 404 -> unknown)
                let health_url = format!("{root}/health");
                let mut hreq = client.get(&health_url).timeout(Duration::from_millis(2000));
                if let Some(ref tok) = token {
                    hreq = hreq.header(AUTHORIZATION, format!("Bearer {tok}"));
                }
                let mut health_status: Option<bool> = None;
                let mut vision = false;
                let mut max_model_len = None;
                let mut max_output_tokens = None;
                let mut topology = None;
                match hreq.send().await {
                    Ok(resp) => {
                        let code = resp.status().as_u16();
                        if resp.status().is_success() {
                            health_status = Some(true);
                            if let Ok(val) = resp.json::<Value>().await {
                                let st_ok = val
                                    .get("status")
                                    .and_then(Value::as_str)
                                    .map(|s| !s.eq_ignore_ascii_case("unhealthy") && !s.eq_ignore_ascii_case("error"))
                                    .unwrap_or(true);
                                health_status = Some(st_ok);
                                let caps = crate::backend::BackendCapabilities::from_health_json(
                                    &val,
                                    crate::backend::ArchKind::Mlx,
                                );
                                vision = caps.vision;
                                max_model_len = caps.context_window;
                                max_output_tokens = caps.max_output_tokens;
                                if val.get("dp_size").is_some()
                                    || val.get("tp_size").is_some()
                                    || val.get("ep_size").is_some()
                                    || val.get("topology").is_some()
                                {
                                    topology = Some(caps.topology);
                                }
                            }
                        } else if code >= 500 {
                            health_status = Some(false);
                        }
                    }
                    Err(_) => {
                        health_status = Some(false);
                    }
                }

                // 2. Live `/v1/oasp/kv/directory` probe
                let kv_url = format!("{root}/v1/oasp/kv/directory");
                let mut req = client.get(&kv_url).timeout(Duration::from_millis(300));
                if let Some(ref tok) = token {
                    req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
                }
                let kv_dir = match req.send().await {
                    Ok(resp) if resp.status().is_success() => {
                        health_status = Some(true);
                        resp.json::<Value>().await.ok().map(|val| {
                            let epoch = val.get("epoch").and_then(Value::as_u64).unwrap_or(0);
                            let mut entry_scores = HashMap::new();
                            let mut ram_entries = 0usize;
                            let mut disk_entries = 0usize;
                            let mut max_tokens = 0usize;
                            if let Some(arr) = val.get("entries").and_then(Value::as_array) {
                                for e in arr {
                                    let Some(h) = e.get("hash").and_then(Value::as_str) else {
                                        continue;
                                    };
                                    let toks = e.get("tokens").and_then(Value::as_u64).unwrap_or(0) as usize;
                                    let tier = e.get("tier").and_then(Value::as_str).unwrap_or("l2");
                                    let tier_bonus = if tier == "l15" {
                                        ram_entries += 1;
                                        1u64
                                    } else {
                                        disk_entries += 1;
                                        0u64
                                    };
                                    max_tokens = max_tokens.max(toks);
                                    entry_scores.insert(h.to_string(), (toks as u64).saturating_mul(2) + tier_bonus);
                                }
                            }
                            let count = val
                                .get("count")
                                .and_then(Value::as_u64)
                                .map(|c| c as usize)
                                .unwrap_or(entry_scores.len());
                            KvDirectorySnapshot {
                                epoch,
                                count,
                                ram_entries,
                                disk_entries,
                                max_tokens,
                                entry_scores,
                            }
                        })
                    }
                    _ => None,
                };

                ReplicaProbeUpdate {
                    rid,
                    health_status,
                    vision,
                    max_model_len,
                    max_output_tokens,
                    topology,
                    kv_dir,
                }
            }));
        }
        let mut probe_updates = Vec::new();
        for h in kv_handles {
            if let Ok(item) = h.await {
                probe_updates.push(item);
            }
        }

        let now = now_ms();
        let mut st = self.inner.write().await;
        for upd in probe_updates {
            if let Some(rep) = st.replicas.get_mut(&upd.rid) {
                if let Some(ok) = upd.health_status {
                    if ok {
                        rep.healthy = true;
                        rep.consecutive_failures = 0;
                    } else {
                        rep.consecutive_failures = rep.consecutive_failures.saturating_add(1);
                        if rep.consecutive_failures >= 3 {
                            rep.healthy = false;
                        }
                    }
                }
                if upd.vision {
                    rep.discovered_vision = true;
                }
                if let Some(mlen) = upd.max_model_len {
                    rep.discovered_max_model_len = Some(mlen);
                }
                if let Some(mout) = upd.max_output_tokens {
                    rep.discovered_max_output_tokens = Some(mout);
                }
                if let Some(topo) = upd.topology {
                    rep.discovered_topology = Some(topo);
                }
                if let Some(snap) = upd.kv_dir {
                    rep.kv_dir = Some(snap);
                }
            }
        }
        let mut topo_synced: Vec<(String, NodeStatus)> = Vec::new();
        let mut topo_unreachable: Vec<String> = Vec::new();
        for (node_id, res) in results {
            match res {
                Ok(status) => {
                    let reported_workers = status.workers.clone();
                    let live_worker_ids: HashSet<String> = status
                        .workers
                        .iter()
                        .map(|w| w.worker_id.clone())
                        .collect();
                    if let Some(n) = st.nodes.get_mut(&node_id) {
                        if let Some(ref hw) = status.hardware {
                            n.arch = hw.arch.clone();
                        }
                        if !status.disk_models.is_empty() {
                            n.disk_models = status
                                .disk_models
                                .iter()
                                .map(|d| d.model_id.clone())
                                .collect();
                        }
                        topo_synced.push((node_id.clone(), status.clone()));
                        n.last_status = Some(status);
                        n.last_heartbeat_ms = now;
                        n.reachable = true;
                        n.consecutive_poll_failures = 0;
                    }
                    // Reconcile dead dynamic replicas whose worker exited unexpectedly on this node.
                    st.replicas.retain(|_, r| {
                        if r.node_id != node_id || r.is_static || r.state == ReplicaState::Evicting {
                            return true;
                        }
                        r.worker_id
                            .as_ref()
                            .is_none_or(|wid| live_worker_ids.contains(wid))
                    });
                    // Adopt any pre-existing live workers surviving across an `ominix-api` restart.
                    if !reported_workers.is_empty() {
                        st.adopt_reported_workers(&node_id, &reported_workers, now);
                    }
                }
                Err(err) => {
                    tracing::debug!(node_id = %node_id, error = %err, "ominix-node heartbeat unreachable");
                    if let Some(n) = st.nodes.get_mut(&node_id) {
                        n.reachable = false;
                        n.consecutive_poll_failures =
                            n.consecutive_poll_failures.saturating_add(1);
                        if n.consecutive_poll_failures >= 2 {
                            topo_unreachable.push(node_id);
                        }
                    }
                }
            }
        }

        for (rid, active) in primary_slots {
            if let Some(rep) = st.replicas.get_mut(&rid) {
                rep.remote_active_slots = active;
            }
        }
        drop(st);

        // Mirror polled node telemetry & reachability into global TopologyRegistry
        // so `/v1/ops/topology`, `/v1/ops/telemetry`, and `/metrics` stay live.
        if let Some(reg) = self.attached_topology_registry() {
            for (node_id, status) in topo_synced {
                reg.sync_polled_node_status(&node_id, &status).await;
            }
            for node_id in topo_unreachable {
                reg.mark_polled_node_unreachable(&node_id).await;
            }
        }
    }

    /// Return `"host:port"` of the primary distributed LLM's OASP state endpoint (e.g. `"127.0.0.1:8013"`),
    /// used to configure cooperative step-level GPU yield in on-demand video engines (`magi2-daemon`).
    pub async fn primary_llm_state_addr(&self) -> Option<String> {
        let st = self.inner.read().await;
        st.replicas
            .values()
            .find(|r| {
                r.is_static
                    && st
                        .config
                        .find_model_policy(&r.model_id)
                        .is_some_and(ModelPolicy::is_primary_llm)
            })
            .and_then(|r| {
                let trimmed = r
                    .base_url
                    .trim()
                    .trim_start_matches("http://")
                    .trim_start_matches("https://");
                let host_port = trimmed.split('/').next().unwrap_or("").trim();
                if host_port.is_empty() {
                    None
                } else {
                    Some(host_port.to_string())
                }
            })
    }

    /// Real-time active + queued slot count on the primary distributed LLM (`dsv41-serve`),
    /// probing `/v1/oasp/state` directly when no test override is set so heavy video jobs never
    /// race stale 2-second heartbeat telemetry.
    async fn live_primary_distributed_active_slots(&self) -> usize {
        let (override_val, cached_local, targets) = {
            let st = self.inner.read().await;
            if let Some(ov) = st.primary_active_override {
                return ov;
            }
            let mut local_total = 0usize;
            let mut primaries: Vec<(String, String, Option<String>)> = Vec::new();
            for r in st.replicas.values() {
                if r.state != ReplicaState::Ready {
                    continue;
                }
                let is_primary = st
                    .config
                    .find_model_policy(&r.model_id)
                    .is_some_and(ModelPolicy::is_primary_llm);
                if !is_primary {
                    continue;
                }
                local_total = local_total.saturating_add(r.active_slots.load(Ordering::Acquire));
                if r.is_static {
                    primaries.push((r.replica_id.clone(), r.base_url.clone(), r.token.clone()));
                }
            }
            (None::<usize>, local_total, primaries)
        };
        if let Some(ov) = override_val {
            return ov;
        }
        if targets.is_empty() {
            return self.inner.read().await.primary_distributed_active_slots();
        }
        let mut live_remote_total = 0usize;
        let mut updates: Vec<(String, usize)> = Vec::new();
        let mut any_ok = false;
        for (rid, base_url, token) in targets {
            let url = format!("{}/v1/oasp/state", base_url.trim_end_matches('/'));
            let mut req = self
                .upstream_client
                .get(&url)
                .timeout(Duration::from_millis(500));
            if let Some(tok) = token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        if let Some(active) = val.get("active_slots").and_then(Value::as_u64) {
                            let waiting = val
                                .get("waiting_count")
                                .and_then(Value::as_u64)
                                .unwrap_or(0);
                            let busy = (active + waiting) as usize;
                            live_remote_total = live_remote_total.saturating_add(busy);
                            updates.push((rid, busy));
                            any_ok = true;
                        }
                    }
                }
            }
        }
        if any_ok {
            let mut st = self.inner.write().await;
            for (rid, busy) in updates {
                if let Some(rep) = st.replicas.get_mut(&rid) {
                    rep.remote_active_slots = busy;
                }
            }
            cached_local.max(live_remote_total)
        } else {
            self.inner.read().await.primary_distributed_active_slots()
        }
    }

    /// Mode A contention-aware deferral for `batch`/`background` OASP tasks targeting
    /// co-resident single-Mac models (or local in-process audio on `ms001`) when a primary
    /// distributed LLM (`dsv41-serve`) reports `active_slots > 0`.
    pub async fn maybe_defer_for_contention(
        &self,
        model_id: &str,
        node_id: &str,
        schedule_class: &str,
        priority: u8,
        on_event: Option<&AdmissionEventCallback>,
    ) -> u64 {
        self.maybe_defer_for_contention_inner(
            model_id,
            node_id,
            schedule_class,
            priority,
            None,
            None,
            false,
            on_event,
        )
        .await
    }

    /// Mode A contention-aware deferral tailored for heavy 4-Mac GPU video pipelines (`magi-2`,
    /// `minimax-h3`): probes live `dsv41-serve` `/v1/oasp/state` and waits up to
    /// `video_contention_max_defer_ms` (default 10 min, overridable via
    /// `OMINIX_VIDEO_CONTENTION_MAX_DEFER_MS`) while `primary_active_slots + waiting_count > 0`.
    pub async fn maybe_defer_video_for_contention(
        &self,
        model_id: &str,
        node_id: &str,
        schedule_class: &str,
        priority: u8,
        on_event: Option<&AdmissionEventCallback>,
    ) -> u64 {
        let (step_ms, cfg_max_ms) = {
            let st = self.inner.read().await;
            (
                st.config.video_contention_defer_ms.max(10),
                st.config.video_contention_max_defer_ms,
            )
        };
        let max_ms = std::env::var("OMINIX_VIDEO_CONTENTION_MAX_DEFER_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(cfg_max_ms);
        self.maybe_defer_for_contention_inner(
            model_id,
            node_id,
            schedule_class,
            priority,
            Some(step_ms),
            Some(max_ms),
            true,
            on_event,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn maybe_defer_for_contention_inner(
        &self,
        model_id: &str,
        node_id: &str,
        schedule_class: &str,
        priority: u8,
        step_override_ms: Option<u64>,
        max_override_ms: Option<u64>,
        live_probe: bool,
        on_event: Option<&AdmissionEventCallback>,
    ) -> u64 {
        let is_deferrable = priority < DEFERRABLE_PRIORITY_THRESHOLD
            || matches!(schedule_class, "batch" | "background");
        if !is_deferrable {
            return 0;
        }

        let (step_ms, max_ms) = {
            let st = self.inner.read().await;
            if st.config.mode != ClusterMode::ModeA {
                return 0;
            }
            if st
                .config
                .find_model_policy(model_id)
                .is_some_and(ModelPolicy::is_primary_llm)
            {
                return 0;
            }
            if st
                .nodes
                .get(node_id)
                .is_some_and(|n| n.config.dedicated_elastic)
            {
                return 0;
            }
            (
                step_override_ms.unwrap_or(st.config.contention_defer_ms).max(10),
                max_override_ms.unwrap_or(st.config.contention_max_defer_ms),
            )
        };
        if max_ms == 0 {
            return 0;
        }

        let mut total_deferred_ms = 0u64;
        let mut counted = false;
        while total_deferred_ms < max_ms {
            let primary_active = if live_probe {
                self.live_primary_distributed_active_slots().await
            } else {
                self.inner.read().await.primary_distributed_active_slots()
            };
            if primary_active == 0 {
                break;
            }
            if !counted {
                counted = true;
                self.inner.write().await.metrics.total_contention_deferrals += 1;
                if live_probe {
                    tracing::info!(
                        "OASP video contention deferral: holding '{}' (class={}, priority={}) while primary LLM has {} active/queued slot(s) (max_defer_ms={})",
                        model_id,
                        schedule_class,
                        priority,
                        primary_active,
                        max_ms
                    );
                }
                if let Some(cb) = on_event {
                    cb(AdmissionStatus::ContentionDeferred {
                        model_id: model_id.to_string(),
                        node_id: node_id.to_string(),
                        primary_active_slots: primary_active,
                        defer_ms: step_ms,
                    });
                }
            }
            let sleep_for = step_ms.min(max_ms - total_deferred_ms);
            tokio::time::sleep(Duration::from_millis(sleep_for)).await;
            total_deferred_ms += sleep_for;
        }
        if counted && live_probe {
            tracing::info!(
                "OASP video contention deferral finished for '{}' after {} ms",
                model_id,
                total_deferred_ms
            );
        }
        total_deferred_ms
    }

    /// Acquire a `ReplicaLease` for `requested_model`.
    ///
    /// - If the model is `cold`, spawns a worker via singleflight + bounded pending admission queue
    ///   (holding concurrent callers cleanly while booting; zero 404/503; emits `LoadingModel`).
    /// - Selects a ready replica using prefix-affinity + least-loaded routing (`router.rs`).
    /// - Evaluates demand-driven scale-out (`replicas < max_replicas` when demand > `Q_scale`).
    /// - Applies Mode A contention-aware deferral for `batch`/`background` tasks when primary LLM is active.
    pub async fn acquire_replica(
        self: &Arc<Self>,
        requested_model: &str,
        opts: AcquireOptions,
        on_event: Option<AdmissionEventCallback>,
    ) -> Result<ReplicaLease, ClusterError> {
        let canonical_model = self
            .resolve_model_id(requested_model)
            .await
            .ok_or_else(|| ClusterError::UnknownModel(requested_model.to_string()))?;

        loop {
            // Fast path: pick a ready replica if one exists.
            if let Some(lease) = self
                .try_lease_ready_replica(&canonical_model, &opts, on_event.as_ref())
                .await
            {
                // Apply Mode A contention deferral before dispatching if batch/background.
                let _ = self
                    .maybe_defer_for_contention(
                        &lease.model_id,
                        &lease.node_id,
                        &opts.schedule_class,
                        opts.priority,
                        on_event.as_ref(),
                    )
                    .await;
                self.evaluate_scale_out(&canonical_model).await;
                return Ok(lease);
            }

            // Cold model path: join or initiate singleflight boot with bounded admission queue.
            let (mut rx, queue_pos, target_node, load_timeout, is_leader) = {
                let mut st = self.inner.write().await;
                let cap = st.config.pending_queue_capacity;
                let timeout = Duration::from_secs(st.config.load_wait_timeout_secs.max(5));

                // Re-check ready replicas under write lock to avoid race with just-finished load.
                if st.ready_replica_count(&canonical_model) > 0 {
                    continue;
                }

                if let Some(pending) = st.pending_loads.get_mut(&canonical_model) {
                    if pending.waiters >= cap {
                        return Err(ClusterError::AdmissionQueueFull {
                            model_id: canonical_model,
                            capacity: cap,
                        });
                    }
                    pending.waiters += 1;
                    (
                        pending.rx.clone(),
                        pending.waiters,
                        pending.target_node.clone(),
                        timeout,
                        false,
                    )
                } else {
                    let (tx, rx) = watch::channel(LoadOutcome::Pending);
                    st.pending_loads.insert(
                        canonical_model.clone(),
                        PendingModelLoad {
                            rx: rx.clone(),
                            waiters: 1,
                            target_node: None,
                        },
                    );
                    let sched = Arc::clone(self);
                    let model_for_boot = canonical_model.clone();
                    let prio = opts.priority;
                    tokio::spawn(async move {
                        let outcome = match sched
                            .boot_replica_for_model(&model_for_boot, prio, false)
                            .await
                        {
                            Ok(_rid) => LoadOutcome::Ready,
                            Err(err) => LoadOutcome::Failed(err),
                        };
                        let _ = tx.send(outcome);
                        sched
                            .inner
                            .write()
                            .await
                            .pending_loads
                            .remove(&model_for_boot);
                    });
                    (rx, 1, None, timeout, true)
                }
            };

            if let Some(ref cb) = on_event {
                cb(AdmissionStatus::LoadingModel {
                    model_id: canonical_model.clone(),
                    node_id: target_node,
                    queue_position: queue_pos,
                });
            }

            // Also evaluate scale-out while a burst is piling into the pending queue!
            if !is_leader {
                self.evaluate_scale_out(&canonical_model).await;
            }

            // Wait cleanly until the singleflight boot completes or times out.
            let wait_res = tokio::time::timeout(load_timeout, async {
                loop {
                    let current = rx.borrow().clone();
                    match current {
                        LoadOutcome::Pending => {
                            if rx.changed().await.is_err() {
                                break LoadOutcome::Failed(ClusterError::NodeUnavailable(
                                    canonical_model.clone(),
                                ));
                            }
                        }
                        done => break done,
                    }
                }
            })
            .await;

            // Decrement waiter count if the pending entry still exists.
            {
                let mut st = self.inner.write().await;
                if let Some(pending) = st.pending_loads.get_mut(&canonical_model) {
                    pending.waiters = pending.waiters.saturating_sub(1);
                }
            }

            match wait_res {
                Err(_) => {
                    return Err(ClusterError::LoadTimeout {
                        model_id: canonical_model,
                        timeout_secs: load_timeout.as_secs(),
                    });
                }
                Ok(LoadOutcome::Ready) => {
                    // Loop back to fast path to acquire ReplicaLease on the ready replica(s).
                    continue;
                }
                Ok(LoadOutcome::Failed(err)) => {
                    return Err(err);
                }
                Ok(LoadOutcome::Pending) => {
                    return Err(ClusterError::NodeUnavailable(canonical_model));
                }
            }
        }
    }

    async fn try_lease_ready_replica(
        &self,
        canonical_model: &str,
        opts: &AcquireOptions,
        on_event: Option<&AdmissionEventCallback>,
    ) -> Option<ReplicaLease> {
        let mut st = self.inner.write().await;
        let prefix_hash = opts
            .prefix_key
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|k| fnv1a_64(k.as_bytes()));
        let known_owner = prefix_hash.and_then(|ph| {
            st.prefix_owners
                .get(&(canonical_model.to_string(), ph))
                .cloned()
        });
        let mut views: Vec<ReplicaRouteView> = st
            .replicas
            .values()
            .filter(|r| r.model_id == canonical_model && r.state == ReplicaState::Ready && r.healthy)
            .map(|r| {
                let mut kv_warm_score = 0u64;
                if let Some(ref key) = opts.prefix_key {
                    if let Some(ref dir) = r.kv_dir {
                        if let Some(&sc) = dir.entry_scores.get(key.as_str()) {
                            kv_warm_score = kv_warm_score.max(sc.saturating_add(1_000_000));
                        }
                    }
                }
                if let Some((ref owner_rid, owner_epoch, _)) = known_owner {
                    if owner_rid == &r.replica_id {
                        match &r.kv_dir {
                            Some(dir) if owner_epoch == 0 || dir.epoch == owner_epoch => {
                                let base = 10_000u64
                                    + (dir.ram_entries as u64).min(1000) * 2
                                    + (dir.count as u64).min(1000);
                                kv_warm_score = kv_warm_score.max(base);
                            }
                            None => {
                                kv_warm_score = kv_warm_score.max(100);
                            }
                            _ => {
                                // Replica restarted (kv_dir epoch changed); do not assume old KV survives.
                            }
                        }
                    }
                }
                ReplicaRouteView {
                    replica_id: r.replica_id.clone(),
                    node_id: r.node_id.clone(),
                    active_slots: r.active_slots.load(Ordering::Acquire),
                    max_slots: r.max_slots,
                    kv_warm_score,
                }
            })
            .collect();
        views.sort_by(|a, b| a.replica_id.cmp(&b.replica_id));

        let selected = select_replica_with_pin(
            &views,
            opts.prefix_key.as_deref(),
            opts.preferred_replica_id.as_deref(),
            opts.strict_replica_pin,
        )?;

        let now = now_ms();
        let rec = st.replicas.get_mut(&selected.replica_id)?;
        let selected_epoch = rec.kv_dir.as_ref().map(|d| d.epoch).unwrap_or(0);
        rec.active_slots.fetch_add(1, Ordering::AcqRel);
        rec.last_used_ms.store(now, Ordering::Release);
        if selected.affinity_hit {
            rec.prefix_hits += 1;
        }
        let lease = ReplicaLease {
            replica_id: rec.replica_id.clone(),
            model_id: rec.model_id.clone(),
            node_id: rec.node_id.clone(),
            base_url: rec.base_url.clone(),
            token: rec.token.clone(),
            prefix_affinity_hit: selected.affinity_hit,
            active_slots: Arc::clone(&rec.active_slots),
            last_used_ms: Arc::clone(&rec.last_used_ms),
            client: self.upstream_client.clone(),
        };
        if let Some(ph) = prefix_hash {
            if st.prefix_owners.len() >= 4096 {
                st.prefix_owners.clear();
            }
            st.prefix_owners.insert(
                (canonical_model.to_string(), ph),
                (lease.replica_id.clone(), selected_epoch, now),
            );
        }
        st.metrics.total_requests_routed += 1;
        if selected.affinity_hit {
            st.metrics.total_prefix_affinity_hits += 1;
        }
        drop(st);

        if let Some(cb) = on_event {
            cb(AdmissionStatus::ReplicaSelected {
                model_id: lease.model_id.clone(),
                replica_id: lease.replica_id.clone(),
                node_id: lease.node_id.clone(),
                base_url: lease.base_url.clone(),
                prefix_affinity_hit: lease.prefix_affinity_hit,
            });
        }
        Some(lease)
    }

    async fn decide_scale_out(&self, model_id: &str) -> Option<Option<Duration>> {
        let mut st = self.inner.write().await;
        let policy = st.config.find_model_policy(model_id)?.clone();
        if !policy.static_upstreams.is_empty() || policy.local_in_process {
            return None;
        }
        let ready_count = st.ready_replica_count(model_id);
        let loading_count = usize::from(st.pending_loads.contains_key(model_id));
        let tracker = st
            .scale_trackers
            .entry(model_id.to_string())
            .or_default();
        if tracker.in_flight || ready_count + loading_count >= policy.max_replicas {
            tracker.pressure_since = None;
            return None;
        }

        let active_total: usize = st
            .replicas
            .values()
            .filter(|r| r.model_id == model_id && r.state == ReplicaState::Ready)
            .map(|r| r.active_slots.load(Ordering::Acquire))
            .sum();
        let waiting = st
            .pending_loads
            .get(model_id)
            .map(|p| p.waiters)
            .unwrap_or(0);
        let demand = active_total + waiting;
        let q_scale = policy.effective_scale_out_queue_depth(&st.config);
        let sustain = Duration::from_millis(policy.effective_scale_out_sustain_ms(&st.config));

        let tracker = st
            .scale_trackers
            .entry(model_id.to_string())
            .or_default();
        if demand > q_scale {
            let since = *tracker.pressure_since.get_or_insert_with(Instant::now);
            if since.elapsed() >= sustain {
                tracker.in_flight = true;
                tracker.pressure_since = None;
                tracker.timer_armed = false;
                Some(None) // Spawn immediately
            } else if !tracker.timer_armed {
                tracker.timer_armed = true;
                let remaining = sustain.saturating_sub(since.elapsed());
                Some(Some(remaining)) // Arm delayed re-check
            } else {
                None
            }
        } else {
            tracker.pressure_since = None;
            None
        }
    }

    fn spawn_scale_out_replica(self: &Arc<Self>, model_id: String) {
        let sched = Arc::clone(self);
        tokio::spawn(async move {
            let res = sched.boot_replica_for_model(&model_id, 140, true).await;
            if let Err(ref e) = res {
                tracing::warn!(model = %model_id, error = %e, "demand-driven scale-out failed");
            }
            let mut st = sched.inner.write().await;
            if let Some(t) = st.scale_trackers.get_mut(&model_id) {
                t.in_flight = false;
            }
        });
    }

    /// Check demand-driven replica scale-out condition (`demand > Q_scale` sustained for
    /// `scale_out_sustain_ms` while `replicas < max_replicas`).
    async fn evaluate_scale_out(self: &Arc<Self>, model_id: &str) {
        match self.decide_scale_out(model_id).await {
            Some(None) => {
                self.spawn_scale_out_replica(model_id.to_string());
            }
            Some(Some(delay)) => {
                let sched = Arc::clone(self);
                let mid = model_id.to_string();
                tokio::spawn(async move {
                    tokio::time::sleep(delay + Duration::from_millis(5)).await;
                    {
                        let mut st = sched.inner.write().await;
                        if let Some(t) = st.scale_trackers.get_mut(&mid) {
                            t.timer_armed = false;
                        }
                    }
                    if matches!(sched.decide_scale_out(&mid).await, Some(None)) {
                        sched.spawn_scale_out_replica(mid);
                    }
                });
            }
            None => {}
        }
    }

    /// Plan placement (with 185 GiB soft / 200 GiB hard guardrails and priority/pin-aware LRU
    /// eviction if needed), execute victim stops, and spawn a new worker on the chosen node.
    async fn boot_replica_for_model(
        &self,
        model_id: &str,
        request_priority: u8,
        is_scale_out: bool,
    ) -> Result<String, ClusterError> {
        self.boot_replica_for_model_on_node(model_id, request_priority, is_scale_out, None)
            .await
    }

    async fn boot_replica_for_model_on_node(
        &self,
        model_id: &str,
        request_priority: u8,
        is_scale_out: bool,
        preferred_node_override: Option<&str>,
    ) -> Result<String, ClusterError> {
        // Ensure we have at least one telemetry sample from nodes before placing.
        let needs_poll = {
            let st = self.inner.read().await;
            st.nodes.values().any(|n| n.last_status.is_none())
        };
        if needs_poll {
            self.refresh_node_telemetry().await;
        }

        let (policy, plan) = self
            .plan_placement_with_hint(model_id, request_priority, preferred_node_override)
            .await?;

        // Update pending_loads target_node for observability.
        {
            let mut st = self.inner.write().await;
            if let Some(pl) = st.pending_loads.get_mut(model_id) {
                pl.target_node = Some(plan.node_id.clone());
            }
        }

        // Execute planned victim evictions first to free wired memory safely.
        let mut evicted_any_err: Option<String> = None;
        for victim in &plan.victims {
            match self.stop_victim_worker(victim).await {
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(
                        victim_replica = %victim.replica_id,
                        node = %victim.node_id,
                        error = %err,
                        "failed to evict victim worker during placement"
                    );
                    evicted_any_err = Some(err);
                }
            }
        }
        if let Some(err) = evicted_any_err {
            self.release_reservation(&plan.node_id, policy.est_wired_gb)
                .await;
            return Err(ClusterError::WorkerStartFailed {
                model_id: model_id.to_string(),
                node_id: plan.node_id,
                message: format!("victim eviction failed: {err}"),
            });
        }

        // Spawn isolated worker via `POST /node/workers/start`.
        let start_req = StartWorkerRequest {
            model_id: policy.model_id.clone(),
            port: None,
            launch_cmd: policy.launch_cmd.clone(),
            env: policy.launch_env.clone(),
            health_path: policy.health_path.clone(),
            startup_timeout_secs: policy.startup_timeout_secs,
            est_wired_gb: policy.est_wired_gb,
            soft_wired_gb: Some(plan.soft_wired_gb),
            hard_wired_gb: Some(plan.hard_wired_gb),
        };

        let start_res = self
            .agent_client
            .start_worker(&plan.agent_url, plan.token.as_deref(), &start_req)
            .await;

        match start_res {
            Ok(resp) => {
                let seq = REPLICA_SEQ.fetch_add(1, Ordering::Relaxed);
                let replica_id = format!("{}-{}-{}", policy.model_id, plan.node_id, seq);
                let port = resp.worker.port;
                let base_url = format!("http://{}:{port}", plan.worker_host);
                let now = now_ms();

                let mut st = self.inner.write().await;
                if let Some(node) = st.nodes.get_mut(&plan.node_id) {
                    node.reserved_wired_gb = (node.reserved_wired_gb - policy.est_wired_gb).max(0.0);
                    if let Some(ref mut ns) = node.last_status {
                        ns.wired_gb += policy.est_wired_gb;
                        ns.free_reclaimable_gb =
                            (ns.free_reclaimable_gb - policy.est_wired_gb).max(0.0);
                    }
                }
                if let Some(existing) = st.replicas.values().find(|r| {
                    r.node_id == plan.node_id
                        && r.worker_id.as_deref() == Some(resp.worker.worker_id.as_str())
                }) {
                    let existing_id = existing.replica_id.clone();
                    st.metrics.total_loads += 1;
                    if is_scale_out {
                        st.metrics.total_scale_outs += 1;
                    }
                    return Ok(existing_id);
                }
                st.replicas.insert(
                    replica_id.clone(),
                    ReplicaRecord {
                        replica_id: replica_id.clone(),
                        model_id: policy.model_id.clone(),
                        node_id: plan.node_id.clone(),
                        worker_id: Some(resp.worker.worker_id),
                        base_url,
                        port,
                        token: None,
                        is_static: false,
                        state: ReplicaState::Ready,
                        est_wired_gb: policy.est_wired_gb,
                        max_slots: policy.max_slots.max(1),
                        active_slots: Arc::new(AtomicUsize::new(0)),
                        remote_active_slots: 0,
                        started_at_ms: now,
                        last_used_ms: Arc::new(AtomicU64::new(now)),
                        prefix_hits: 0,
                        kv_dir: None,
                        healthy: true,
                        consecutive_failures: 0,
                        discovered_vision: policy.vision || matches!(policy.modality.as_str(), "vlm" | "ocr"),
                        discovered_max_model_len: policy.max_model_len,
                        discovered_max_output_tokens: policy.max_output_tokens,
                        discovered_topology: None,
                    },
                );
                st.metrics.total_loads += 1;
                if is_scale_out {
                    st.metrics.total_scale_outs += 1;
                }
                tracing::info!(
                    model = %policy.model_id,
                    replica_id = %replica_id,
                    node = %plan.node_id,
                    port = port,
                    startup_ms = resp.startup_ms,
                    is_scale_out = is_scale_out,
                    "Cluster worker started and ready"
                );
                Ok(replica_id)
            }
            Err((code, msg)) => {
                self.release_reservation(&plan.node_id, policy.est_wired_gb)
                    .await;
                if code == 507 {
                    self.inner.write().await.metrics.total_wired_cap_rejections += 1;
                    return Err(ClusterError::WiredMemoryCapExceeded {
                        model_id: model_id.to_string(),
                        est_wired_gb: policy.est_wired_gb,
                        max_headroom_gb: 0.0,
                        soft_wired_gb: plan.soft_wired_gb,
                        hard_wired_gb: plan.hard_wired_gb,
                    });
                }
                Err(ClusterError::WorkerStartFailed {
                    model_id: model_id.to_string(),
                    node_id: plan.node_id,
                    message: format!("HTTP {code}: {msg}"),
                })
            }
        }
    }

    async fn release_reservation(&self, node_id: &str, est_wired_gb: f64) {
        let mut st = self.inner.write().await;
        if let Some(n) = st.nodes.get_mut(node_id) {
            n.reserved_wired_gb = (n.reserved_wired_gb - est_wired_gb).max(0.0);
        }
    }

    /// Select the best node for `model_id` respecting 185 GiB soft / 200 GiB hard guardrails.
    /// Spreads across nodes without evicting first; if no node fits directly, computes the
    /// lowest-impact eviction plan strictly honoring ADR 0005 Decision 5.
    async fn plan_placement_with_hint(
        &self,
        model_id: &str,
        request_priority: u8,
        preferred_node_override: Option<&str>,
    ) -> Result<(ModelPolicy, PlacementPlan), ClusterError> {
        let now = now_ms();
        let mut st = self.inner.write().await;
        st.prune_expired_pins(now);

        let policy = st
            .config
            .find_model_policy(model_id)
            .cloned()
            .ok_or_else(|| ClusterError::UnknownModel(model_id.to_string()))?;

        // Static-only externally supervised models (e.g. TP=4 dsv41-serve) have no dynamic
        // `launch_cmd`; never attempt to spawn them on an elastic or Ascend node during restart.
        if policy.launch_cmd.is_empty() {
            return Err(ClusterError::NodeUnavailable(model_id.to_string()));
        }

        let reachable_node_ids: Vec<String> = {
            let mut ids: Vec<String> = st
                .nodes
                .values()
                .filter(|n| {
                    n.reachable
                        && n.schedulable
                        && (policy.allowed_nodes.is_empty()
                            || policy.allowed_nodes.iter().any(|a| a == &n.config.node_id))
                        && (policy.supported_arch.is_empty()
                            || policy
                                .supported_arch
                                .iter()
                                .any(|a| a.eq_ignore_ascii_case(&n.arch)))
                })
                .map(|n| n.config.node_id.clone())
                .collect();
            ids.sort();
            ids
        };
        if reachable_node_ids.is_empty() {
            return Err(ClusterError::NodeUnavailable(model_id.to_string()));
        }

        let preferred_bonus = |node_id: &str| -> f64 {
            let override_bonus = if preferred_node_override == Some(node_id) {
                1_000.0
            } else {
                0.0
            };
            let policy_bonus = policy
                .preferred_nodes
                .iter()
                .position(|p| p == node_id)
                .map(|idx| ((policy.preferred_nodes.len() - idx) as f64) * 5.0)
                .unwrap_or(0.0);
            override_bonus + policy_bonus
        };

        // Pass 1: Direct placement without eviction (spreads models + favors local disk weights).
        let mut best_direct: Option<(f64, String)> = None;
        let mut max_headroom_seen = f64::NEG_INFINITY;

        for nid in &reachable_node_ids {
            let n = &st.nodes[nid];
            let soft = n.config.effective_soft_wired_gb(&st.config);
            let hard = n.config.effective_hard_wired_gb(&st.config);
            let eff_wired = n.effective_wired_gb();
            let headroom = soft - eff_wired;
            if headroom > max_headroom_seen {
                max_headroom_seen = headroom;
            }
            if eff_wired + policy.est_wired_gb <= soft && eff_wired + policy.est_wired_gb <= hard {
                let already_hosts = st
                    .replicas
                    .values()
                    .any(|r| r.node_id == *nid && r.model_id == policy.model_id);
                let sidecar_count = st
                    .replicas
                    .values()
                    .filter(|r| r.node_id == *nid && !r.is_static)
                    .count();
                let spread_bonus = if already_hosts { 0.0 } else { 500.0 };
                let disk_locality_bonus = if n.disk_models.contains(&policy.model_id) {
                    200.0
                } else {
                    0.0
                };
                let score = spread_bonus
                    + disk_locality_bonus
                    + preferred_bonus(nid)
                    + (soft - eff_wired - policy.est_wired_gb)
                    - (sidecar_count as f64 * 10.0)
                    - n.config.preference_penalty_gb;
                if best_direct.as_ref().is_none_or(|(s, _)| score > *s) {
                    best_direct = Some((score, nid.clone()));
                }
            }
        }

        if let Some((_, best_nid)) = best_direct {
            let soft = st.nodes[&best_nid]
                .config
                .effective_soft_wired_gb(&st.config);
            let hard = st.nodes[&best_nid]
                .config
                .effective_hard_wired_gb(&st.config);
            let node = st.nodes.get_mut(&best_nid).unwrap();
            node.reserved_wired_gb += policy.est_wired_gb;
            let plan = PlacementPlan {
                node_id: best_nid,
                agent_url: node.config.agent_url.clone(),
                worker_host: node.config.resolved_worker_host(),
                token: node.config.token.clone(),
                soft_wired_gb: soft,
                hard_wired_gb: hard,
                victims: Vec::new(),
            };
            return Ok((policy, plan));
        }

        // Pass 2: Evaluate eviction plans per node under ADR 0005 Decision 5 strict ordering.
        // Tier 1: idle unpinned workers past `idle_ttl_secs` & `min_resident_secs` (oldest LRU first)
        // Tier 2: idle unpinned workers past `min_resident_secs` (coldest/oldest LRU first)
        // Tier 3 (only if request_priority >= 190 `interactive`/`control` preemption):
        //         (3a) young unpinned idle workers, (3b) idle workers with active OASP `ctx.pin`
        struct CandidatePlan {
            max_tier_used: u8,
            victim_count: usize,
            score: f64,
            node_id: String,
            victim_ids: Vec<String>,
        }

        let mut best_evict: Option<CandidatePlan> = None;

        for nid in &reachable_node_ids {
            let n = &st.nodes[nid];
            let soft = n.config.effective_soft_wired_gb(&st.config);
            let hard = n.config.effective_hard_wired_gb(&st.config);
            let eff_wired = n.effective_wired_gb();
            let needed_free = (eff_wired + policy.est_wired_gb) - soft.min(hard);
            if needed_free <= 0.0 {
                continue;
            }

            // Collect all eligible victims on this node with their tier and LRU timestamp.
            let mut model_counts: HashMap<String, usize> = HashMap::new();
            for r in st.replicas.values() {
                if r.state == ReplicaState::Ready {
                    *model_counts.entry(r.model_id.clone()).or_insert(0) += 1;
                }
            }

            // (tier, last_used_ms, replica_id, est_wired_gb, model_id, min_replicas)
            let mut candidates: Vec<(u8, u64, String, f64, String, usize)> = Vec::new();
            for r in st.replicas.values() {
                if r.node_id != *nid || r.is_static || r.state != ReplicaState::Ready {
                    continue;
                }
                if r.active_slots.load(Ordering::Acquire) > 0 {
                    continue;
                }
                let Some(vp) = st.config.find_model_policy(&r.model_id) else {
                    continue;
                };
                if vp.pinned {
                    continue;
                }
                let cur_count = model_counts.get(&r.model_id).copied().unwrap_or(0);
                if cur_count <= vp.min_replicas {
                    continue;
                }

                let last_used = r.last_used_ms.load(Ordering::Acquire);
                let age_secs = now.saturating_sub(r.started_at_ms) / 1000;
                let idle_secs = now.saturating_sub(last_used) / 1000;
                let live_pins = st.live_pin_count(&r.replica_id, now);

                let tier = if live_pins == 0 && age_secs >= vp.min_resident_secs {
                    if idle_secs >= vp.idle_ttl_secs {
                        Some(1u8)
                    } else {
                        Some(2u8)
                    }
                } else if request_priority >= PREEMPTION_PRIORITY_THRESHOLD {
                    if live_pins == 0 {
                        Some(3u8)
                    } else {
                        Some(4u8)
                    }
                } else {
                    None
                };

                if let Some(t) = tier {
                    candidates.push((
                        t,
                        last_used,
                        r.replica_id.clone(),
                        r.est_wired_gb,
                        r.model_id.clone(),
                        vp.min_replicas,
                    ));
                }
            }

            candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut freed = 0.0f64;
            let mut chosen_ids = Vec::new();
            let mut max_tier = 0u8;
            for (tier, _, rid, gb, mid, min_rep) in candidates {
                let cnt = model_counts.get(&mid).copied().unwrap_or(0);
                if cnt <= min_rep {
                    continue;
                }
                model_counts.insert(mid, cnt - 1);
                freed += gb;
                max_tier = max_tier.max(tier);
                chosen_ids.push(rid);
                if eff_wired - freed + policy.est_wired_gb <= soft
                    && eff_wired - freed + policy.est_wired_gb <= hard
                {
                    break;
                }
            }

            if !chosen_ids.is_empty()
                && eff_wired - freed + policy.est_wired_gb <= soft
                && eff_wired - freed + policy.est_wired_gb <= hard
            {
                let already_hosts = st.replicas.values().any(|r| {
                    r.node_id == *nid
                        && r.model_id == policy.model_id
                        && !chosen_ids.contains(&r.replica_id)
                });
                let spread_bonus = if already_hosts { 0.0 } else { 500.0 };
                let score = spread_bonus
                    + preferred_bonus(nid)
                    + (soft - (eff_wired - freed) - policy.est_wired_gb)
                    - n.config.preference_penalty_gb;
                let plan_cand = CandidatePlan {
                    max_tier_used: max_tier,
                    victim_count: chosen_ids.len(),
                    score,
                    node_id: nid.clone(),
                    victim_ids: chosen_ids,
                };
                let is_better = match &best_evict {
                    None => true,
                    Some(prev) => {
                        (plan_cand.max_tier_used, plan_cand.victim_count)
                            < (prev.max_tier_used, prev.victim_count)
                            || ((plan_cand.max_tier_used, plan_cand.victim_count)
                                == (prev.max_tier_used, prev.victim_count)
                                && plan_cand.score > prev.score)
                    }
                };
                if is_better {
                    best_evict = Some(plan_cand);
                }
            }
        }

        if let Some(chosen) = best_evict {
            let soft = st.nodes[&chosen.node_id]
                .config
                .effective_soft_wired_gb(&st.config);
            let hard = st.nodes[&chosen.node_id]
                .config
                .effective_hard_wired_gb(&st.config);
            let agent_url = st.nodes[&chosen.node_id].config.agent_url.clone();
            let worker_host = st.nodes[&chosen.node_id].config.resolved_worker_host();
            let token = st.nodes[&chosen.node_id].config.token.clone();

            let mut victims = Vec::with_capacity(chosen.victim_ids.len());
            for vid in &chosen.victim_ids {
                if let Some(rep) = st.replicas.get_mut(vid) {
                    rep.state = ReplicaState::Evicting;
                    victims.push(VictimSpec {
                        replica_id: rep.replica_id.clone(),
                        model_id: rep.model_id.clone(),
                        node_id: rep.node_id.clone(),
                        agent_url: agent_url.clone(),
                        token: token.clone(),
                        worker_id: rep.worker_id.clone(),
                        port: rep.port,
                        est_wired_gb: rep.est_wired_gb,
                    });
                }
            }
            if let Some(node) = st.nodes.get_mut(&chosen.node_id) {
                node.reserved_wired_gb += policy.est_wired_gb;
            }
            return Ok((
                policy,
                PlacementPlan {
                    node_id: chosen.node_id,
                    agent_url,
                    worker_host,
                    token,
                    soft_wired_gb: soft,
                    hard_wired_gb: hard,
                    victims,
                },
            ));
        }

        // No node can fit under the wired-memory guardrail!
        st.metrics.total_wired_cap_rejections += 1;
        Err(ClusterError::WiredMemoryCapExceeded {
            model_id: model_id.to_string(),
            est_wired_gb: policy.est_wired_gb,
            max_headroom_gb: max_headroom_seen.max(0.0),
            soft_wired_gb: st.config.soft_wired_gb,
            hard_wired_gb: st.config.hard_wired_gb,
        })
    }

    async fn stop_victim_worker(&self, victim: &VictimSpec) -> Result<(), String> {
        let stop_req = StopWorkerRequest {
            worker_id: victim.worker_id.clone(),
            model_id: Some(victim.model_id.clone()),
            port: Some(victim.port),
            grace_timeout_ms: Some(3_000),
        };
        let res = self
            .agent_client
            .stop_worker(&victim.agent_url, victim.token.as_deref(), &stop_req)
            .await;

        let mut st = self.inner.write().await;
        match res {
            Ok(resp) => {
                st.replicas.remove(&victim.replica_id);
                st.pinned_ctxs
                    .retain(|_, (rid, _)| rid != &victim.replica_id);
                if let Some(node) = st.nodes.get_mut(&victim.node_id) {
                    if let Some(ref mut ns) = node.last_status {
                        ns.wired_gb = resp.wired_gb_after;
                    }
                }
                st.metrics.total_evictions += 1;
                tracing::info!(
                    replica_id = %victim.replica_id,
                    model = %victim.model_id,
                    node = %victim.node_id,
                    est_wired_gb = format!("{:.1}", victim.est_wired_gb),
                    wired_before = format!("{:.1}", resp.wired_gb_before),
                    wired_after = format!("{:.1}", resp.wired_gb_after),
                    "Evicted idle cluster worker"
                );
                Ok(())
            }
            Err((404, _)) => {
                // Worker already exited on the node — clean up stale control-plane entry.
                st.replicas.remove(&victim.replica_id);
                st.metrics.total_evictions += 1;
                Ok(())
            }
            Err((code, msg)) => {
                // Roll back Evicting state if stop failed.
                if let Some(rep) = st.replicas.get_mut(&victim.replica_id) {
                    rep.state = ReplicaState::Ready;
                }
                Err(format!("HTTP {code}: {msg}"))
            }
        }
    }

    /// Run one deterministic maintenance sweep:
    /// 1. Proactive memory-pressure eviction on any node crossing `proactive_evict_wired_gb` (`175 GiB`),
    /// 2. Idle TTL LRU eviction (respecting `pinned`, `min_replicas`, `active_slots`, `ctx.pin`, `min_resident_secs`),
    /// 3. Optional `force_idle`: evict all idle unpinned dynamic replicas regardless of `idle_ttl_secs`/`min_resident_secs`.
    pub async fn run_maintenance_sweep(&self, force_idle: bool) -> Vec<String> {
        let now = now_ms();
        let victims: Vec<VictimSpec> = {
            let mut st = self.inner.write().await;
            st.prune_expired_pins(now);

            let mut model_counts: HashMap<String, usize> = HashMap::new();
            for r in st.replicas.values() {
                if r.state == ReplicaState::Ready {
                    *model_counts.entry(r.model_id.clone()).or_insert(0) += 1;
                }
            }

            let proactive_thresh = st.config.proactive_evict_wired_gb;
            let mut chosen_ids: Vec<String> = Vec::new();
            let mut chosen_set: HashSet<String> = HashSet::new();

            // 1. Proactive memory-pressure eviction (ADR 0005 §4: >= 175 GiB wired)
            let node_ids: Vec<String> = st.nodes.keys().cloned().collect();
            for nid in node_ids {
                let mut cur_wired = st.nodes[&nid].current_wired_gb();
                if cur_wired < proactive_thresh {
                    continue;
                }
                let mut node_cands: Vec<(u64, String, String, f64, usize)> = st
                    .replicas
                    .values()
                    .filter(|r| {
                        r.node_id == nid
                            && !r.is_static
                            && r.state == ReplicaState::Ready
                            && r.active_slots.load(Ordering::Acquire) == 0
                            && st.live_pin_count(&r.replica_id, now) == 0
                    })
                    .filter_map(|r| {
                        let vp = st.config.find_model_policy(&r.model_id)?;
                        if vp.pinned {
                            return None;
                        }
                        Some((
                            r.last_used_ms.load(Ordering::Acquire),
                            r.replica_id.clone(),
                            r.model_id.clone(),
                            r.est_wired_gb,
                            vp.min_replicas,
                        ))
                    })
                    .collect();
                node_cands.sort_by_key(|c| c.0);
                for (_, rid, mid, gb, min_rep) in node_cands {
                    if cur_wired < proactive_thresh {
                        break;
                    }
                    let cnt = model_counts.get(&mid).copied().unwrap_or(0);
                    if cnt <= min_rep {
                        continue;
                    }
                    model_counts.insert(mid, cnt - 1);
                    cur_wired -= gb;
                    if chosen_set.insert(rid.clone()) {
                        chosen_ids.push(rid);
                    }
                }
            }

            // 2. Idle TTL / LRU eviction
            let mut idle_cands: Vec<(u64, String, String, usize)> = st
                .replicas
                .values()
                .filter(|r| {
                    !r.is_static
                        && r.state == ReplicaState::Ready
                        && !chosen_set.contains(&r.replica_id)
                        && r.active_slots.load(Ordering::Acquire) == 0
                        && st.live_pin_count(&r.replica_id, now) == 0
                })
                .filter_map(|r| {
                    let vp = st.config.find_model_policy(&r.model_id)?;
                    if vp.pinned {
                        return None;
                    }
                    let last_used = r.last_used_ms.load(Ordering::Acquire);
                    let age_secs = now.saturating_sub(r.started_at_ms) / 1000;
                    let idle_secs = now.saturating_sub(last_used) / 1000;
                    if force_idle
                        || (age_secs >= vp.min_resident_secs && idle_secs >= vp.idle_ttl_secs)
                    {
                        Some((last_used, r.replica_id.clone(), r.model_id.clone(), vp.min_replicas))
                    } else {
                        None
                    }
                })
                .collect();
            idle_cands.sort_by_key(|c| c.0);

            for (_, rid, mid, min_rep) in idle_cands {
                let cnt = model_counts.get(&mid).copied().unwrap_or(0);
                if cnt <= min_rep {
                    continue;
                }
                model_counts.insert(mid, cnt - 1);
                if chosen_set.insert(rid.clone()) {
                    chosen_ids.push(rid);
                }
            }

            let mut specs = Vec::with_capacity(chosen_ids.len());
            for rid in chosen_ids {
                if let Some(rep) = st.replicas.get_mut(&rid) {
                    let node_id = rep.node_id.clone();
                    let worker_id = rep.worker_id.clone();
                    let port = rep.port;
                    let est_wired_gb = rep.est_wired_gb;
                    let model_id = rep.model_id.clone();
                    rep.state = ReplicaState::Evicting;
                    if let Some(node) = st.nodes.get(&node_id) {
                        specs.push(VictimSpec {
                            replica_id: rid,
                            model_id,
                            node_id,
                            agent_url: node.config.agent_url.clone(),
                            token: node.config.token.clone(),
                            worker_id,
                            port,
                            est_wired_gb,
                        });
                    }
                }
            }
            specs
        };

        let mut evicted = Vec::new();
        for v in &victims {
            if self.stop_victim_worker(v).await.is_ok() {
                evicted.push(v.replica_id.clone());
            }
        }
        evicted
    }

    /// Ensure all policies with `min_replicas > 0` (and dynamic launch_cmd) reach `min_replicas`.
    pub async fn ensure_min_replicas(&self) -> Vec<String> {
        let deficits: Vec<(String, usize)> = {
            let st = self.inner.read().await;
            st.config
                .models
                .iter()
                .filter(|p| p.enabled && p.static_upstreams.is_empty() && !p.local_in_process)
                .filter_map(|p| {
                    let cur = st.ready_replica_count(&p.model_id);
                    (cur < p.min_replicas).then(|| (p.model_id.clone(), p.min_replicas - cur))
                })
                .collect()
        };
        let mut started = Vec::new();
        for (mid, count) in deficits {
            for _ in 0..count {
                if let Ok(rid) = self.boot_replica_for_model(&mid, 190, false).await {
                    started.push(rid);
                }
            }
        }
        started
    }

    /// Execute `POST /v1/cluster/rebalance` control-plane action.
    pub async fn rebalance(&self, req: RebalanceRequest) -> Result<RebalanceReport, (u16, String)> {
        let mut notes = Vec::new();
        let mut evicted_replicas = Vec::new();
        let mut started_replicas = Vec::new();

        if let Some(new_mode) = req.mode {
            let mut st = self.inner.write().await;
            st.config.mode = new_mode;
            notes.push(format!("cluster mode set to {}", new_mode.as_str()));
        }
        if let Some(ref dedicated_nodes) = req.dedicated_elastic_nodes {
            let set: HashSet<&str> = dedicated_nodes.iter().map(String::as_str).collect();
            let mut st = self.inner.write().await;
            for (nid, node) in st.nodes.iter_mut() {
                node.config.dedicated_elastic = set.contains(nid.as_str());
            }
            notes.push(format!(
                "updated dedicated_elastic nodes to {:?}",
                dedicated_nodes
            ));
        }

        let action = req
            .action
            .as_deref()
            .unwrap_or("sweep")
            .trim()
            .to_ascii_lowercase();

        match action.as_str() {
            "sweep" => {
                self.refresh_node_telemetry().await;
                evicted_replicas.extend(self.run_maintenance_sweep(false).await);
                started_replicas.extend(self.ensure_min_replicas().await);
            }
            "evict_idle" => {
                let force = req.force.unwrap_or(true);
                evicted_replicas.extend(self.run_maintenance_sweep(force).await);
            }
            "evict_model" => {
                let mid = req
                    .model_id
                    .as_deref()
                    .ok_or_else(|| (400, "model_id is required for action=evict_model".to_string()))?;
                let canonical = self
                    .resolve_model_id(mid)
                    .await
                    .ok_or_else(|| (404, format!("unknown model '{mid}'")))?;
                let victims: Vec<VictimSpec> = {
                    let mut st = self.inner.write().await;
                    let rids: Vec<String> = st
                        .replicas
                        .values()
                        .filter(|r| {
                            r.model_id == canonical
                                && !r.is_static
                                && r.state == ReplicaState::Ready
                                && r.active_slots.load(Ordering::Acquire) == 0
                        })
                        .map(|r| r.replica_id.clone())
                        .collect();
                    let mut specs = Vec::new();
                    for rid in rids {
                        if let Some(rep) = st.replicas.get_mut(&rid) {
                            let node_id = rep.node_id.clone();
                            let worker_id = rep.worker_id.clone();
                            let port = rep.port;
                            let est_wired_gb = rep.est_wired_gb;
                            rep.state = ReplicaState::Evicting;
                            if let Some(node) = st.nodes.get(&node_id) {
                                specs.push(VictimSpec {
                                    replica_id: rid,
                                    model_id: canonical.clone(),
                                    node_id,
                                    agent_url: node.config.agent_url.clone(),
                                    token: node.config.token.clone(),
                                    worker_id,
                                    port,
                                    est_wired_gb,
                                });
                            }
                        }
                    }
                    specs
                };
                for v in &victims {
                    if self.stop_victim_worker(v).await.is_ok() {
                        evicted_replicas.push(v.replica_id.clone());
                    }
                }
            }
            "preload" => {
                let mid = req
                    .model_id
                    .as_deref()
                    .ok_or_else(|| (400, "model_id is required for action=preload".to_string()))?;
                let canonical = self
                    .resolve_model_id(mid)
                    .await
                    .ok_or_else(|| (404, format!("unknown model '{mid}'")))?;
                if self.inner.read().await.ready_replica_count(&canonical) == 0 {
                    let rid = self
                        .boot_replica_for_model(&canonical, 190, false)
                        .await
                        .map_err(|e| (e.http_status(), e.to_string()))?;
                    started_replicas.push(rid);
                } else {
                    notes.push(format!("model '{canonical}' already has a ready replica"));
                }
            }
            "scale" => {
                let mid = req
                    .model_id
                    .as_deref()
                    .ok_or_else(|| (400, "model_id is required for action=scale".to_string()))?;
                let canonical = self
                    .resolve_model_id(mid)
                    .await
                    .ok_or_else(|| (404, format!("unknown model '{mid}'")))?;
                let (cur, max_rep) = {
                    let st = self.inner.read().await;
                    let p = st
                        .config
                        .find_model_policy(&canonical)
                        .ok_or_else(|| (404, format!("unknown model '{mid}'")))?;
                    (st.ready_replica_count(&canonical), p.max_replicas)
                };
                let target = req.target_replicas.unwrap_or(1).min(max_rep);
                if target > cur {
                    for _ in cur..target {
                        let rid = self
                            .boot_replica_for_model(&canonical, 190, true)
                            .await
                            .map_err(|e| (e.http_status(), e.to_string()))?;
                        started_replicas.push(rid);
                    }
                } else if target < cur {
                    let to_remove = cur - target;
                    let victims: Vec<VictimSpec> = {
                        let mut st = self.inner.write().await;
                        let mut cands: Vec<(u64, String)> = st
                            .replicas
                            .values()
                            .filter(|r| {
                                r.model_id == canonical
                                    && !r.is_static
                                    && r.state == ReplicaState::Ready
                                    && r.active_slots.load(Ordering::Acquire) == 0
                            })
                            .map(|r| (r.last_used_ms.load(Ordering::Acquire), r.replica_id.clone()))
                            .collect();
                        cands.sort_by_key(|c| c.0);
                        let mut specs = Vec::new();
                        for (_, rid) in cands.into_iter().take(to_remove) {
                            if let Some(rep) = st.replicas.get_mut(&rid) {
                                let node_id = rep.node_id.clone();
                                let worker_id = rep.worker_id.clone();
                                let port = rep.port;
                                let est_wired_gb = rep.est_wired_gb;
                                rep.state = ReplicaState::Evicting;
                                if let Some(node) = st.nodes.get(&node_id) {
                                    specs.push(VictimSpec {
                                        replica_id: rid,
                                        model_id: canonical.clone(),
                                        node_id,
                                        agent_url: node.config.agent_url.clone(),
                                        token: node.config.token.clone(),
                                        worker_id,
                                        port,
                                        est_wired_gb,
                                    });
                                }
                            }
                        }
                        specs
                    };
                    for v in &victims {
                        if self.stop_victim_worker(v).await.is_ok() {
                            evicted_replicas.push(v.replica_id.clone());
                        }
                    }
                }
            }
            other => {
                return Err((400, format!("unsupported rebalance action '{other}'")));
            }
        }

        let mode = self.inner.read().await.config.mode.as_str().to_string();
        Ok(RebalanceReport {
            ok: true,
            mode,
            action,
            evicted_replicas,
            started_replicas,
            notes,
        })
    }

    /// Test helper: backdate a replica's `started_at_ms` and `last_used_ms` so LRU / TTL /
    /// `min_resident_secs` tests execute deterministically without sleeping minutes.
    #[cfg(test)]
    pub async fn test_age_replica(&self, replica_id: &str, age_secs: u64, idle_secs: u64) {
        let now = now_ms();
        let mut st = self.inner.write().await;
        if let Some(r) = st.replicas.get_mut(replica_id) {
            r.started_at_ms = now.saturating_sub(age_secs * 1000);
            r.last_used_ms
                .store(now.saturating_sub(idle_secs * 1000), Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::node_agent::{
        build_node_agent_router, CustomWorkerSpawner, MemoryTelemetry, NodeAgentConfig,
        NodeAgentRuntime, WorkerHandle, WorkerInfo,
    };
    use crate::cluster::policy::{ClusterConfig, ClusterMode, ModelPolicy, NodeConfig, StaticUpstream};
    use crate::server_config::ServerConfig;
    use crate::state::AppState;
    use crate::types::ResponseStore;
    use salvo::prelude::*;
    use std::net::TcpListener as StdTcpListener;
    use std::sync::atomic::AtomicUsize;
    use tokio::sync::{broadcast, mpsc, oneshot};

    fn free_port() -> u16 {
        let sock = StdTcpListener::bind("127.0.0.1:0").unwrap();
        sock.local_addr().unwrap().port()
    }

    /// Spawn a pure-CPU mock OpenAI + Responses HTTP worker on `127.0.0.1:{port}`.
    fn make_mock_worker_spawner(
        boot_delay_ms: u64,
        node_label: String,
    ) -> CustomWorkerSpawner {
        Arc::new(move |worker_id: String, port: u16, req: StartWorkerRequest| {
            let node_tag = node_label.clone();
            Box::pin(async move {
                let model_id = req.model_id.clone();
                let (stop_tx, stop_rx) = oneshot::channel::<()>();

                #[derive(Clone)]
                struct MockWorkerState {
                    model_id: String,
                    node_tag: String,
                    worker_id: String,
                    port: u16,
                }

                #[handler]
                async fn wk_health(res: &mut Response) {
                    res.render(Json(json!({"status": "ok"})));
                }

                #[handler]
                async fn wk_chat(
                    req: &mut Request,
                    depot: &mut Depot,
                    res: &mut Response,
                ) {
                    let st = depot.obtain::<MockWorkerState>().unwrap();
                    let body: Value = req.parse_json().await.unwrap_or_else(|_| json!({}));
                    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if stream {
                        let chunk = json!({
                            "id": format!("chatcmpl-{}", st.port),
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": st.model_id,
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": format!("ok-from-{}", st.node_tag)}, "finish_reason": "stop"}]
                        });
                        res.headers_mut().insert(
                            salvo::http::header::CONTENT_TYPE,
                            "text/event-stream".parse().unwrap(),
                        );
                        res.write_body(format!("data: {chunk}\n\ndata: [DONE]\n\n")).ok();
                    } else {
                        res.render(Json(json!({
                            "id": format!("chatcmpl-{}", st.port),
                            "object": "chat.completion",
                            "created": 1,
                            "model": st.model_id,
                            "worker_id": st.worker_id,
                            "node": st.node_tag,
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": format!("ok-from-{}", st.node_tag)},
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
                        })));
                    }
                }

                #[handler]
                async fn wk_responses(
                    req: &mut Request,
                    depot: &mut Depot,
                    res: &mut Response,
                ) {
                    let st = depot.obtain::<MockWorkerState>().unwrap();
                    let body: Value = req.parse_json().await.unwrap_or_else(|_| json!({}));
                    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    let resp_obj = json!({
                        "id": format!("resp_{}", st.port),
                        "object": "response",
                        "created_at": 1,
                        "status": "completed",
                        "model": st.model_id,
                        "output": [{
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": format!("resp-from-{}", st.node_tag)}]
                        }],
                        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
                    });
                    if stream {
                        let ev1 = json!({"type": "response.output_text.delta", "delta": format!("resp-from-{}", st.node_tag)});
                        let ev2 = json!({"type": "response.completed", "response": resp_obj});
                        res.headers_mut().insert(
                            salvo::http::header::CONTENT_TYPE,
                            "text/event-stream".parse().unwrap(),
                        );
                        res.write_body(format!("data: {ev1}\n\ndata: {ev2}\n\ndata: [DONE]\n\n")).ok();
                    } else {
                        res.render(Json(resp_obj));
                    }
                }

                let wk_state = MockWorkerState {
                    model_id,
                    node_tag,
                    worker_id,
                    port,
                };
                let router = Router::new()
                    .hoop(affix_state::inject(wk_state))
                    .push(Router::with_path("health").get(wk_health))
                    .push(Router::with_path("v1/chat/completions").post(wk_chat))
                    .push(Router::with_path("v1/responses").post(wk_responses));

                let join = tokio::spawn(async move {
                    if boot_delay_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(boot_delay_ms)).await;
                    }
                    let acceptor = TcpListener::new(format!("127.0.0.1:{port}")).bind().await;
                    let server = Server::new(acceptor);
                    tokio::select! {
                        _ = server.serve(router) => {}
                        _ = stop_rx => {}
                    }
                });

                Ok((
                    WorkerHandle::InProcess {
                        stop_tx: Some(stop_tx),
                        join,
                    },
                    None,
                ))
            })
        })
    }

    struct MockNodeHandle {
        agent_url: String,
        base_wired_gb: Arc<std::sync::Mutex<f64>>,
        server_task: tokio::task::JoinHandle<()>,
    }

    impl Drop for MockNodeHandle {
        fn drop(&mut self) {
            self.server_task.abort();
        }
    }

    async fn spawn_mock_node(
        node_id: &str,
        initial_wired_gb: f64,
        boot_delay_ms: u64,
    ) -> MockNodeHandle {
        let port = free_port();
        let base_wired = Arc::new(std::sync::Mutex::new(initial_wired_gb));
        let base_for_sampler = Arc::clone(&base_wired);
        let rt = Arc::new(NodeAgentRuntime::with_hooks(
            NodeAgentConfig {
                node_id: node_id.to_string(),
                advertise_host: "127.0.0.1".to_string(),
                port_range_start: 0,
                port_range_end: 0,
                total_mem_gb: Some(256.0),
                hard_wired_gb: 200.0,
                token: None,
            },
            Arc::new(move |workers: &[WorkerInfo]| {
                let base = *base_for_sampler.lock().unwrap();
                let worker_sum: f64 = workers.iter().map(|w| w.est_wired_gb).sum();
                let wired = base + worker_sum;
                MemoryTelemetry {
                    total_gb: 256.0,
                    wired_gb: wired,
                    active_gb: 45.0,
                    free_reclaimable_gb: (256.0 - wired - 45.0).max(0.0),
                    ..MemoryTelemetry::default()
                }
            }),
            Some(make_mock_worker_spawner(boot_delay_ms, node_id.to_string())),
        ));
        let router = build_node_agent_router(rt);
        let acceptor = TcpListener::new(format!("127.0.0.1:{port}")).bind().await;
        let server_task = tokio::spawn(async move {
            Server::new(acceptor).serve(router).await;
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        MockNodeHandle {
            agent_url: format!("http://127.0.0.1:{port}"),
            base_wired_gb: base_wired,
            server_task,
        }
    }

    fn make_dynamic_policy(
        model_id: &str,
        est_wired_gb: f64,
        max_replicas: usize,
        idle_ttl_secs: u64,
        min_resident_secs: u64,
    ) -> ModelPolicy {
        ModelPolicy {
            model_id: model_id.to_string(),
            enabled: true,
            aliases: vec![],
            modality: "llm".to_string(),
            endpoints: vec![],
            pinned: false,
            min_replicas: 0,
            max_replicas,
            idle_ttl_secs,
            min_resident_secs,
            est_wired_gb,
            tp_size: 1,
            launch_cmd: vec!["mock-worker".to_string(), "--port".to_string(), "{port}".to_string()],
            launch_env: HashMap::new(),
            health_path: "/health".to_string(),
            startup_timeout_secs: 10,
            max_slots: 8,
            scale_out_queue_depth: Some(4),
            scale_out_sustain_ms: Some(60),
            preferred_nodes: vec!["ms004".into(), "ms003".into(), "ms002".into(), "ms001".into()],
            allowed_nodes: vec![],
            static_upstreams: vec![],
            is_primary_distributed: false,
            local_in_process: false,
            max_model_len: Some(1_048_576),
            max_output_tokens: Some(32_768),
            supported_arch: vec![],
            latency_class: None,
            kdn_profile_id: None,
            vision: false,
        }
    }

    #[tokio::test]
    async fn multi_node_lazy_load_admission_queue_and_http_endpoints() {
        let n1 = spawn_mock_node("ms001", 121.4, 120).await;
        let n2 = spawn_mock_node("ms002", 115.5, 120).await;
        let n3 = spawn_mock_node("ms003", 115.6, 120).await;
        let n4 = spawn_mock_node("ms004", 115.5, 120).await;

        // Spawn a static mock DeepSeek upstream so we verify multi-upstream routing side-by-side.
        let ds_port = free_port();
        let ds_spawner = make_mock_worker_spawner(0, "ds4f-static".to_string());
        let (_ds_handle, _) = ds_spawner(
            "ds4f-0".into(),
            ds_port,
            StartWorkerRequest {
                model_id: "DeepSeek-V4.1-Flash".into(),
                port: Some(ds_port),
                launch_cmd: vec![],
                env: HashMap::new(),
                health_path: "/health".into(),
                startup_timeout_secs: 5,
                est_wired_gb: 115.0,
                soft_wired_gb: None,
                hard_wired_gb: None,
            },
        )
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;

        let mut qwen4 = make_dynamic_policy("Qwen4-35B-A3B-oQ4e-mtp", 24.0, 2, 600, 120);
        qwen4.aliases = vec!["qwen4-35b".to_string()];

        let cfg = ClusterConfig {
            mode: ClusterMode::ModeA,
            soft_wired_gb: 185.0,
            hard_wired_gb: 200.0,
            nodes: vec![
                NodeConfig {
                    node_id: "ms001".into(),
                    agent_url: n1.agent_url.clone(),
                    worker_host: Some("127.0.0.1".into()),
                    total_mem_gb: 256.0,
                    soft_wired_gb: None,
                    hard_wired_gb: None,
                    port_range_start: 8014,
                    port_range_end: 8080,
                    token: None,
                    roles: vec!["control_plane".into(), "audio".into()],
                    dedicated_elastic: false,
                    preference_penalty_gb: 15.0,
                },
                NodeConfig {
                    node_id: "ms002".into(),
                    agent_url: n2.agent_url.clone(),
                    worker_host: Some("127.0.0.1".into()),
                    total_mem_gb: 256.0,
                    soft_wired_gb: None,
                    hard_wired_gb: None,
                    port_range_start: 8014,
                    port_range_end: 8080,
                    token: None,
                    roles: vec![],
                    dedicated_elastic: false,
                    preference_penalty_gb: 0.0,
                },
                NodeConfig {
                    node_id: "ms003".into(),
                    agent_url: n3.agent_url.clone(),
                    worker_host: Some("127.0.0.1".into()),
                    total_mem_gb: 256.0,
                    soft_wired_gb: None,
                    hard_wired_gb: None,
                    port_range_start: 8014,
                    port_range_end: 8080,
                    token: None,
                    roles: vec![],
                    dedicated_elastic: false,
                    preference_penalty_gb: 0.0,
                },
                NodeConfig {
                    node_id: "ms004".into(),
                    agent_url: n4.agent_url.clone(),
                    worker_host: Some("127.0.0.1".into()),
                    total_mem_gb: 256.0,
                    soft_wired_gb: None,
                    hard_wired_gb: None,
                    port_range_start: 8014,
                    port_range_end: 8080,
                    token: None,
                    roles: vec![],
                    dedicated_elastic: false,
                    preference_penalty_gb: 0.0,
                },
            ],
            models: vec![
                ModelPolicy {
                    model_id: "DeepSeek-V4.1-Flash".into(),
                    enabled: true,
                    aliases: vec![],
                    modality: "llm".into(),
                    endpoints: vec![],
                    pinned: true,
                    min_replicas: 1,
                    max_replicas: 1,
                    idle_ttl_secs: 0,
                    min_resident_secs: 0,
                    est_wired_gb: 115.0,
                    tp_size: 4,
                    launch_cmd: vec![],
                    launch_env: HashMap::new(),
                    health_path: "/health".into(),
                    startup_timeout_secs: 10,
                    max_slots: 8,
                    scale_out_queue_depth: None,
                    scale_out_sustain_ms: None,
                    preferred_nodes: vec![],
                    allowed_nodes: vec![],
                    static_upstreams: vec![StaticUpstream {
                        replica_id: "ds4f-tp4-0".into(),
                        base_url: format!("http://127.0.0.1:{ds_port}"),
                        node_id: "ms001".into(),
                        token: None,
                        max_slots: Some(8),
                    }],
                    is_primary_distributed: true,
                    local_in_process: false,
                    max_model_len: Some(262_144),
                    max_output_tokens: Some(131_072),
                    supported_arch: vec![],
                    latency_class: None,
                    kdn_profile_id: None,
                    vision: false,
                },
                qwen4,
            ],
            ..ClusterConfig::default()
        };
        cfg.validate().unwrap();
        let sched = ClusterScheduler::new(cfg);
        sched.refresh_node_telemetry().await;

        // Wire full OminiX-API HTTP router with mock inference channel.
        let (inf_tx, mut inf_rx) = mpsc::channel::<crate::inference::InferenceRequest>(16);
        let inf_task = tokio::spawn(async move {
            while let Some(req) = inf_rx.recv().await {
                if let crate::inference::InferenceRequest::GetModelStatus { response_tx } = req {
                    let _ = response_tx.send(crate::inference::ModelStatus {
                        llm: None,
                        llm_context_length: None,
                        asr: None,
                        tts: None,
                        qwen3_tts: None,
                        image: None,
                        vlm: None,
                        vlm_context_length: None,
                        ascend: None,
                    });
                }
            }
        });
        let (training_tx, _training_rx) = mpsc::channel(1);
        let (progress_tx, _) = broadcast::channel(1);
        let (download_tx, _download_rx) = mpsc::channel(1);
        let (download_progress_tx, _) = broadcast::channel(1);
        let app_state = AppState {
            inference_tx: inf_tx,
            training_tx,
            progress_tx,
            cancel_flag: Default::default(),
            download_tx,
            download_progress_tx,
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
            cluster: Some(sched.clone()),
            model_catalog: Arc::new(crate::backend::ModelCatalog::new()),
            kdn_router: Arc::new(crate::backend::KdnRouter::new()),
            topology_registry: Arc::new(crate::cluster::ClusterTopologyRegistry::default()),
            ops: Arc::new(crate::ops::OpsEngine::default()),
        };

        let api_port = free_port();
        let api_router = crate::router::build_router(app_state);
        let acceptor = TcpListener::new(format!("127.0.0.1:{api_port}")).bind().await;
        let api_task = tokio::spawn(async move {
            Server::new(acceptor).serve(api_router).await;
        });
        tokio::time::sleep(Duration::from_millis(30)).await;

        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let api_base = format!("http://127.0.0.1:{api_port}");

        // 1. GET /v1/models advertises DeepSeek (loaded) + Qwen4 (cold)
        let models_resp: Value = http
            .get(format!("{api_base}/v1/models"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let data = models_resp["data"].as_array().unwrap();
        let ds_entry = data.iter().find(|m| m["id"] == "DeepSeek-V4.1-Flash").unwrap();
        let qwen_entry = data.iter().find(|m| m["id"] == "Qwen4-35B-A3B-oQ4e-mtp").unwrap();
        assert_eq!(ds_entry["state"], "loaded");
        assert_eq!(qwen_entry["state"], "cold");

        // 2. Burst 4 concurrent POST /v1/chat/completions to cold Qwen4 (via alias):
        //    all 4 wait cleanly in pending queue, singleflight spawns 1 worker on ms004, zero 404/503!
        let mut futs = Vec::new();
        for i in 0..4 {
            let c = http.clone();
            let url = format!("{api_base}/v1/chat/completions");
            futs.push(tokio::spawn(async move {
                let r = c
                    .post(url)
                    .json(&json!({
                        "model": "qwen4-35b",
                        "messages": [{"role": "user", "content": format!("hello {i}")}]
                    }))
                    .send()
                    .await
                    .unwrap();
                let status = r.status().as_u16();
                let node_hdr = r
                    .headers()
                    .get("x-ominix-node-id")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let body: Value = r.json().await.unwrap();
                (status, node_hdr, body)
            }));
        }
        for f in futs {
            let (status, node_hdr, body) = f.await.unwrap();
            assert_eq!(status, 200);
            assert_eq!(node_hdr, "ms004");
            assert_eq!(body["choices"][0]["message"]["content"], "ok-from-ms004");
        }
        assert_eq!(sched.metrics_snapshot().await.total_loads, 1);

        // 3. POST /v1/responses (JSON + SSE) routes cleanly to Qwen4 on ms004
        let resp_json = http
            .post(format!("{api_base}/v1/responses"))
            .json(&json!({"model": "Qwen4-35B-A3B-oQ4e-mtp", "input": "ping"}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_json.status().as_u16(), 200);
        assert_eq!(
            resp_json.headers().get("x-ominix-node-id").unwrap().to_str().unwrap(),
            "ms004"
        );
        let resp_body: Value = resp_json.json().await.unwrap();
        assert_eq!(resp_body["output"][0]["content"][0]["text"], "resp-from-ms004");

        // 4. POST /v1/chat/completions for pinned DeepSeek routes to static upstream untouched
        let ds_chat: Value = http
            .post(format!("{api_base}/v1/chat/completions"))
            .json(&json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "reason"}]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ds_chat["choices"][0]["message"]["content"], "ok-from-ds4f-static");

        // 5. GET /v1/cluster/state and POST /v1/cluster/rebalance endpoints work
        let st_json: Value = http
            .get(format!("{api_base}/v1/cluster/state"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(st_json["enabled"], true);
        assert_eq!(st_json["nodes"].as_array().unwrap().len(), 4);

        let reb: Value = http
            .post(format!("{api_base}/v1/cluster/rebalance"))
            .json(&json!({"action": "evict_idle", "force": true}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(reb["ok"], true);
        assert_eq!(reb["evicted_replicas"].as_array().unwrap().len(), 1);
        // DeepSeek static upstream stays loaded while Qwen4 returns to cold
        assert!(sched.ready_replicas_for_model("Qwen4-35B-A3B-oQ4e-mtp").await.is_empty());
        assert_eq!(sched.ready_replicas_for_model("DeepSeek-V4.1-Flash").await.len(), 1);

        api_task.abort();
        inf_task.abort();
    }

    #[tokio::test]
    async fn lru_eviction_respects_oasp_ctx_pin_min_resident_and_proactive_pressure() {
        // 1 node starting at 140 GiB wired -> 45 GiB headroom under 185 GiB soft cap.
        let n4 = spawn_mock_node("ms004", 140.0, 20).await;
        let cfg = ClusterConfig {
            mode: ClusterMode::ModeA,
            soft_wired_gb: 185.0,
            hard_wired_gb: 200.0,
            proactive_evict_wired_gb: 175.0,
            nodes: vec![NodeConfig {
                node_id: "ms004".into(),
                agent_url: n4.agent_url.clone(),
                worker_host: Some("127.0.0.1".into()),
                total_mem_gb: 256.0,
                soft_wired_gb: None,
                hard_wired_gb: None,
                port_range_start: 8014,
                port_range_end: 8080,
                token: None,
                roles: vec![],
                dedicated_elastic: false,
                preference_penalty_gb: 0.0,
            }],
            models: vec![
                make_dynamic_policy("model-a", 20.0, 1, 300, 120),
                make_dynamic_policy("model-b", 20.0, 1, 300, 120),
                make_dynamic_policy("model-c", 25.0, 1, 300, 120),
            ],
            ..ClusterConfig::default()
        };
        let sched = ClusterScheduler::new(cfg);
        sched.refresh_node_telemetry().await;

        // Load model-a (160 GiB) and model-b (180 GiB).
        let la = sched.acquire_replica("model-a", AcquireOptions::default(), None).await.unwrap();
        let rid_a = la.replica_id.clone();
        drop(la);
        let lb = sched.acquire_replica("model-b", AcquireOptions::default(), None).await.unwrap();
        let rid_b = lb.replica_id.clone();
        drop(lb);

        // Age both past min_resident_secs (120s), with model-a older than model-b,
        // then pin model-a with an OASP ctx.pin lease!
        sched.test_age_replica(&rid_a, 200, 180).await;
        sched.test_age_replica(&rid_b, 150, 140).await;
        sched
            .register_ctx_pin("ctx_pinned_1".into(), rid_a.clone(), now_ms() + 60_000)
            .await;

        // Load model-c (25 GiB) at agent priority (140): must evict UNPINNED model-b, preserving pinned model-a!
        let lc = sched
            .acquire_replica(
                "model-c",
                AcquireOptions {
                    schedule_class: "agent".into(),
                    priority: 140,
                    ..AcquireOptions::default()
                },
                None,
            )
            .await
            .unwrap();
        let rid_c = lc.replica_id.clone();
        drop(lc);

        assert_eq!(sched.ready_replicas_for_model("model-a").await.len(), 1);
        assert!(sched.ready_replicas_for_model("model-b").await.is_empty());
        assert_eq!(sched.ready_replicas_for_model("model-c").await.len(), 1);

        // Unpin model-a and age it past idle_ttl_secs (300s); keep model-c young (< min_resident_secs).
        sched.remove_ctx_pin("ctx_pinned_1").await;
        sched.test_age_replica(&rid_a, 400, 350).await;
        sched.test_age_replica(&rid_c, 10, 5).await;

        // Maintenance sweep evicts expired model-a (and proactive pressure if >175 drops back to 165)
        // while keeping young model-c resident (140 + 25 = 165 < 175).
        let evicted = sched.run_maintenance_sweep(false).await;
        assert_eq!(evicted, vec![rid_a]);
        assert!(sched.ready_replicas_for_model("model-a").await.is_empty());
        assert_eq!(sched.ready_replicas_for_model("model-c").await.len(), 1);

        // Simulate DeepSeek L1 KV growth pushing base wired memory to 155 GiB (155 + 25 = 180 >= 175 GiB proactive cap)
        *n4.base_wired_gb.lock().unwrap() = 155.0;
        sched.refresh_node_telemetry().await;
        let proactive_evicted = sched.run_maintenance_sweep(false).await;
        assert_eq!(proactive_evicted, vec![rid_c]);
        assert!(sched.ready_replicas_for_model("model-c").await.is_empty());
    }

    #[tokio::test]
    async fn wired_memory_cap_rejects_oversized_or_active_blocked_loads() {
        // Two nodes near soft wired cap: 170 GiB and 172 GiB -> max headroom 15 GiB under 185 GiB soft cap.
        let n3 = spawn_mock_node("ms003", 170.0, 10).await;
        let n4 = spawn_mock_node("ms004", 155.0, 10).await;
        let cfg = ClusterConfig {
            mode: ClusterMode::ModeA,
            soft_wired_gb: 185.0,
            hard_wired_gb: 200.0,
            nodes: vec![
                NodeConfig {
                    node_id: "ms003".into(),
                    agent_url: n3.agent_url.clone(),
                    worker_host: Some("127.0.0.1".into()),
                    total_mem_gb: 256.0,
                    soft_wired_gb: None,
                    hard_wired_gb: None,
                    port_range_start: 8014,
                    port_range_end: 8080,
                    token: None,
                    roles: vec![],
                    dedicated_elastic: false,
                    preference_penalty_gb: 0.0,
                },
                NodeConfig {
                    node_id: "ms004".into(),
                    agent_url: n4.agent_url.clone(),
                    worker_host: Some("127.0.0.1".into()),
                    total_mem_gb: 256.0,
                    soft_wired_gb: None,
                    hard_wired_gb: None,
                    port_range_start: 8014,
                    port_range_end: 8080,
                    token: None,
                    roles: vec![],
                    dedicated_elastic: false,
                    preference_penalty_gb: 0.0,
                },
            ],
            models: vec![
                make_dynamic_policy("medium-25g", 25.0, 1, 300, 120),
                make_dynamic_policy("huge-40g", 40.0, 1, 300, 120),
                make_dynamic_policy("need-20g", 20.0, 1, 300, 120),
            ],
            ..ClusterConfig::default()
        };
        let sched = ClusterScheduler::new(cfg);
        sched.refresh_node_telemetry().await;

        // 1. 40 GiB model exceeds available headroom (30 GiB on ms004) -> clean WiredMemoryCapExceeded (HTTP 507)
        let err = sched
            .acquire_replica("huge-40g", AcquireOptions::default(), None)
            .await
            .err()
            .expect("expected wired memory cap rejection");
        assert!(matches!(err, ClusterError::WiredMemoryCapExceeded { .. }));
        assert_eq!(err.http_status(), 507);
        assert_eq!(sched.metrics_snapshot().await.total_wired_cap_rejections, 1);

        // 2. Load 25 GiB model on ms004 (155 + 25 = 180 <= 185) and HOLD its active lease!
        let active_lease = sched
            .acquire_replica("medium-25g", AcquireOptions::default(), None)
            .await
            .unwrap();
        assert_eq!(active_lease.node_id, "ms004");

        // 3. While active_lease is held (active_slots == 1), a 20 GiB model CANNOT evict it -> clean rejection!
        let err2 = sched
            .acquire_replica("need-20g", AcquireOptions::default(), None)
            .await
            .err()
            .expect("must not evict active worker");
        assert!(matches!(err2, ClusterError::WiredMemoryCapExceeded { .. }));
        assert_eq!(sched.ready_replicas_for_model("medium-25g").await.len(), 1);
        drop(active_lease);
    }

    #[tokio::test]
    async fn scale_out_to_2_replicas_prefix_affinity_and_scale_down() {
        let n3 = spawn_mock_node("ms003", 115.6, 25).await;
        let n4 = spawn_mock_node("ms004", 115.5, 25).await;
        let mut qwen4 = make_dynamic_policy("Qwen4-35B-A3B", 24.0, 2, 10, 5);
        qwen4.scale_out_queue_depth = Some(4);
        qwen4.scale_out_sustain_ms = Some(50);

        let cfg = ClusterConfig {
            mode: ClusterMode::ModeA,
            soft_wired_gb: 185.0,
            hard_wired_gb: 200.0,
            nodes: vec![
                NodeConfig {
                    node_id: "ms003".into(),
                    agent_url: n3.agent_url.clone(),
                    worker_host: Some("127.0.0.1".into()),
                    total_mem_gb: 256.0,
                    soft_wired_gb: None,
                    hard_wired_gb: None,
                    port_range_start: 8014,
                    port_range_end: 8080,
                    token: None,
                    roles: vec![],
                    dedicated_elastic: false,
                    preference_penalty_gb: 0.0,
                },
                NodeConfig {
                    node_id: "ms004".into(),
                    agent_url: n4.agent_url.clone(),
                    worker_host: Some("127.0.0.1".into()),
                    total_mem_gb: 256.0,
                    soft_wired_gb: None,
                    hard_wired_gb: None,
                    port_range_start: 8014,
                    port_range_end: 8080,
                    token: None,
                    roles: vec![],
                    dedicated_elastic: false,
                    preference_penalty_gb: 0.0,
                },
            ],
            models: vec![qwen4],
            ..ClusterConfig::default()
        };
        let sched = ClusterScheduler::new(cfg);
        sched.refresh_node_telemetry().await;

        // Burst 8 concurrent leases (> Q_scale = 4) and hold past sustain window (50ms).
        let mut leases = Vec::new();
        for i in 0..8 {
            let l = sched
                .acquire_replica(
                    "Qwen4-35B-A3B",
                    AcquireOptions {
                        prefix_key: Some(format!("session-{i}")),
                        ..AcquireOptions::default()
                    },
                    None,
                )
                .await
                .unwrap();
            leases.push(l);
        }

        // Wait up to 1s for background scale-out replica #2 to become ready on ms003.
        let mut scaled = false;
        for _ in 0..40 {
            let reps = sched.ready_replicas_for_model("Qwen4-35B-A3B").await;
            if reps.len() == 2 {
                scaled = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        drop(leases);

        assert!(scaled, "expected auto scale-out to 2 replicas under 8-request burst");
        let reps = sched.ready_replicas_for_model("Qwen4-35B-A3B").await;
        let nodes: HashSet<String> = reps.iter().map(|(_, n)| n.clone()).collect();
        assert_eq!(nodes.len(), 2, "replicas must spread across ms003 and ms004");
        assert!(sched.metrics_snapshot().await.total_scale_outs >= 1);

        // Verify sticky prefix affinity across the 2 replicas.
        let p1 = sched
            .acquire_replica(
                "Qwen4-35B-A3B",
                AcquireOptions {
                    prefix_key: Some("sticky-agent-prefix-alpha".into()),
                    ..AcquireOptions::default()
                },
                None,
            )
            .await
            .unwrap();
        let sticky_rid = p1.replica_id.clone();
        assert!(p1.prefix_affinity_hit);
        drop(p1);
        let p2 = sched
            .acquire_replica(
                "Qwen4-35B-A3B",
                AcquireOptions {
                    prefix_key: Some("sticky-agent-prefix-alpha".into()),
                    ..AcquireOptions::default()
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(p2.replica_id, sticky_rid);
        drop(p2);

        // Scale down 2 -> 1 (only one replica idle past TTL), then 1 -> 0 (both idle past TTL).
        let (r0, r1) = (&reps[0].0, &reps[1].0);
        sched.test_age_replica(r0, 60, 20).await;
        sched.test_age_replica(r1, 60, 1).await;
        let ev1 = sched.run_maintenance_sweep(false).await;
        assert_eq!(ev1, vec![r0.clone()]);
        assert_eq!(sched.ready_replicas_for_model("Qwen4-35B-A3B").await.len(), 1);

        sched.test_age_replica(r1, 60, 20).await;
        let ev2 = sched.run_maintenance_sweep(false).await;
        assert_eq!(ev2, vec![r1.clone()]);
        assert!(sched.ready_replicas_for_model("Qwen4-35B-A3B").await.is_empty());
    }

    #[tokio::test]
    async fn mode_a_contention_deferral_and_mode_b_dedicated_elastic_bypass() {
        let n4 = spawn_mock_node("ms004", 115.5, 10).await;
        let cfg = ClusterConfig {
            mode: ClusterMode::ModeA,
            contention_defer_ms: 25,
            contention_max_defer_ms: 60,
            nodes: vec![NodeConfig {
                node_id: "ms004".into(),
                agent_url: n4.agent_url.clone(),
                worker_host: Some("127.0.0.1".into()),
                total_mem_gb: 256.0,
                soft_wired_gb: None,
                hard_wired_gb: None,
                port_range_start: 8014,
                port_range_end: 8080,
                token: None,
                roles: vec![],
                dedicated_elastic: false,
                preference_penalty_gb: 0.0,
            }],
            models: vec![make_dynamic_policy("Qwen4-35B-A3B", 24.0, 1, 600, 120)],
            ..ClusterConfig::default()
        };
        let sched = ClusterScheduler::new(cfg);
        sched.refresh_node_telemetry().await;

        // Warm replica first.
        let l0 = sched.acquire_replica("Qwen4-35B-A3B", AcquireOptions::default(), None).await.unwrap();
        drop(l0);

        // Simulate active DeepSeek TP=4 decode slots -> Mode A batch task defers and emits ContentionDeferred!
        sched.set_primary_active_slots_hint(Some(2)).await;
        let events = Arc::new(std::sync::Mutex::new(Vec::<AdmissionStatus>::new()));
        let ev_clone = Arc::clone(&events);
        let cb: AdmissionEventCallback = Arc::new(move |ev| {
            ev_clone.lock().unwrap().push(ev);
        });
        let t0 = Instant::now();
        let l1 = sched
            .acquire_replica(
                "Qwen4-35B-A3B",
                AcquireOptions {
                    schedule_class: "batch".into(),
                    priority: 80,
                    ..AcquireOptions::default()
                },
                Some(cb),
            )
            .await
            .unwrap();
        drop(l1);
        assert!(t0.elapsed() >= Duration::from_millis(45));
        assert!(events
            .lock()
            .unwrap()
            .iter()
            .any(|e| matches!(e, AdmissionStatus::ContentionDeferred { primary_active_slots: 2, .. })));
        let defer_count_mode_a = sched.metrics_snapshot().await.total_contention_deferrals;
        assert_eq!(defer_count_mode_a, 1);

        // Switch to Mode B with ms004 as dedicated elastic node -> batch task experiences ZERO deferral!
        sched
            .rebalance(RebalanceRequest {
                mode: Some(ClusterMode::ModeB),
                action: Some("sweep".into()),
                dedicated_elastic_nodes: Some(vec!["ms004".into()]),
                ..RebalanceRequest::default()
            })
            .await
            .unwrap();
        let l2 = sched
            .acquire_replica(
                "Qwen4-35B-A3B",
                AcquireOptions {
                    schedule_class: "batch".into(),
                    priority: 80,
                    ..AcquireOptions::default()
                },
                None,
            )
            .await
            .unwrap();
        drop(l2);
        assert_eq!(
            sched.metrics_snapshot().await.total_contention_deferrals,
            defer_count_mode_a
        );
    }

    #[tokio::test]
    async fn kv_directory_polling_and_warm_prefix_routing_with_epoch_invalidation() {
        #[derive(Clone)]
        struct KvMockState {
            epoch: Arc<AtomicU64>,
            entries: Arc<std::sync::Mutex<Vec<Value>>>,
        }

        #[handler]
        async fn kv_dir_handler(depot: &mut Depot, res: &mut Response) {
            let st = depot.obtain::<KvMockState>().unwrap();
            let list = st.entries.lock().unwrap().clone();
            res.render(Json(json!({
                "epoch": st.epoch.load(Ordering::Acquire),
                "count": list.len(),
                "entries": list,
            })));
        }

        async fn spawn_kv_upstream(
            epoch: Arc<AtomicU64>,
            entries: Arc<std::sync::Mutex<Vec<Value>>>,
        ) -> (String, tokio::task::JoinHandle<()>) {
            let port = free_port();
            let router = Router::new()
                .hoop(affix_state::inject(KvMockState { epoch, entries }))
                .push(Router::with_path("v1/oasp/kv/directory").get(kv_dir_handler));
            let acceptor = TcpListener::new(format!("127.0.0.1:{port}")).bind().await;
            let handle = tokio::spawn(async move {
                Server::new(acceptor).serve(router).await;
            });
            tokio::time::sleep(Duration::from_millis(20)).await;
            (format!("http://127.0.0.1:{port}"), handle)
        }

        let ep_a = Arc::new(AtomicU64::new(100));
        let ep_b = Arc::new(AtomicU64::new(200));
        let ents_a = Arc::new(std::sync::Mutex::new(vec![json!({
            "hash": "deadbeef01",
            "tier": "l2",
            "tokens": 1024,
            "bytes": 65536
        })]));
        let ents_b = Arc::new(std::sync::Mutex::new(vec![json!({
            "hash": "cafebabe99",
            "tier": "l15",
            "tokens": 8192,
            "bytes": 524288
        })]));

        let (url_a, h_a) = spawn_kv_upstream(Arc::clone(&ep_a), Arc::clone(&ents_a)).await;
        let (url_b, h_b) = spawn_kv_upstream(Arc::clone(&ep_b), Arc::clone(&ents_b)).await;

        let cfg = ClusterConfig {
            models: vec![ModelPolicy {
                model_id: "DeepSeek-V4.1-Flash".into(),
                enabled: true,
                aliases: vec![],
                modality: "llm".into(),
                endpoints: vec![],
                pinned: true,
                min_replicas: 2,
                max_replicas: 2,
                idle_ttl_secs: 0,
                min_resident_secs: 0,
                est_wired_gb: 115.0,
                tp_size: 2,
                launch_cmd: vec![],
                launch_env: HashMap::new(),
                health_path: "/health".into(),
                startup_timeout_secs: 10,
                max_slots: 8,
                scale_out_queue_depth: None,
                scale_out_sustain_ms: None,
                preferred_nodes: vec![],
                allowed_nodes: vec![],
                static_upstreams: vec![
                    StaticUpstream {
                        replica_id: "pair-a".into(),
                        node_id: "ms001".into(),
                        base_url: url_a,
                        token: None,
                        max_slots: Some(8),
                    },
                    StaticUpstream {
                        replica_id: "pair-b".into(),
                        node_id: "ms003".into(),
                        base_url: url_b,
                        token: None,
                        max_slots: Some(8),
                    },
                ],
                is_primary_distributed: true,
                local_in_process: false,
                max_model_len: Some(1_048_576),
                max_output_tokens: Some(131_072),
                supported_arch: vec![],
                latency_class: None,
                kdn_profile_id: None,
                vision: false,
            }],
            ..ClusterConfig::default()
        };

        let sched = ClusterScheduler::new(cfg);
        sched.refresh_node_telemetry().await;

        // 1. Telemetry surfaces live kv_directory counts & epochs.
        let state = sched.cluster_state_json().await;
        let reps = state["models"][0]["replicas"].as_array().unwrap();
        let rep_b = reps.iter().find(|r| r["replica_id"] == "pair-b").unwrap();
        assert_eq!(rep_b["kv_directory"]["epoch"], 200);
        assert_eq!(rep_b["kv_directory"]["ram_entries"], 1);
        assert_eq!(rep_b["kv_directory"]["max_tokens"], 8192);

        // 2. Direct hash match in /v1/oasp/kv/directory routes to pair-b (and pair-a for deadbeef01).
        let lb = sched
            .acquire_replica(
                "DeepSeek-V4.1-Flash",
                AcquireOptions {
                    prefix_key: Some("cafebabe99".into()),
                    ..AcquireOptions::default()
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(lb.replica_id, "pair-b");
        assert!(lb.prefix_affinity_hit);
        drop(lb);

        let la = sched
            .acquire_replica(
                "DeepSeek-V4.1-Flash",
                AcquireOptions {
                    prefix_key: Some("deadbeef01".into()),
                    ..AcquireOptions::default()
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(la.replica_id, "pair-a");
        assert!(la.prefix_affinity_hit);
        drop(la);

        // 3. Observed prefix affinity sticks to a replica while its epoch is unchanged,
        //    and clears if that replica restarts (epoch bumps) and its entry moves to the peer.
        let l1 = sched
            .acquire_replica(
                "DeepSeek-V4.1-Flash",
                AcquireOptions {
                    prefix_key: Some("session-alpha-prefix".into()),
                    preferred_replica_id: Some("pair-a".into()),
                    ..AcquireOptions::default()
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(l1.replica_id, "pair-a");
        drop(l1);

        // Without preferred_replica_id, prefix_owners keeps routing to pair-a while epoch == 100.
        let l2 = sched
            .acquire_replica(
                "DeepSeek-V4.1-Flash",
                AcquireOptions {
                    prefix_key: Some("session-alpha-prefix".into()),
                    ..AcquireOptions::default()
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(l2.replica_id, "pair-a");
        drop(l2);

        // Simulate pair-a restart (epoch 100 -> 101) and pair-b holding the exact hash.
        ep_a.store(101, Ordering::Release);
        ents_b.lock().unwrap().push(json!({
            "hash": "session-alpha-prefix",
            "tier": "l15",
            "tokens": 4096,
            "bytes": 262144
        }));
        sched.refresh_node_telemetry().await;

        let l3 = sched
            .acquire_replica(
                "DeepSeek-V4.1-Flash",
                AcquireOptions {
                    prefix_key: Some("session-alpha-prefix".into()),
                    ..AcquireOptions::default()
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(l3.replica_id, "pair-b");
        drop(l3);

        h_a.abort();
        h_b.abort();
    }

    #[tokio::test]
    async fn video_contention_deferral_waits_for_primary_llm_drain_and_respects_priority() {
        let cfg = ClusterConfig {
            mode: ClusterMode::ModeA,
            contention_defer_ms: 10,
            contention_max_defer_ms: 20, // tiny regular cap (old 2s analog)
            video_contention_defer_ms: 20,
            video_contention_max_defer_ms: 400, // much larger video cap
            ..ClusterConfig::default()
        };
        let sched = ClusterScheduler::new(cfg);
        sched.set_primary_active_slots_hint(Some(3)).await;

        // 1. Explicit interactive (priority=220) video bypasses deferral immediately.
        let bypass_ms = sched
            .maybe_defer_video_for_contention("magi-2", "ms001", "interactive", 220, None)
            .await;
        assert_eq!(bypass_ms, 0);

        // 2. Default batch (priority=80) video waits past the regular 20ms cap until LLM drains (~80ms).
        let sched_bg = Arc::clone(&sched);
        let drain_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            sched_bg.set_primary_active_slots_hint(Some(0)).await;
        });
        let events = Arc::new(std::sync::Mutex::new(Vec::<AdmissionStatus>::new()));
        let ev_clone = Arc::clone(&events);
        let cb: AdmissionEventCallback = Arc::new(move |ev| {
            ev_clone.lock().unwrap().push(ev);
        });
        let deferred_ms = sched
            .maybe_defer_video_for_contention("magi-2", "ms001", "batch", 80, Some(&cb))
            .await;
        let _ = drain_task.await;
        assert!(
            deferred_ms >= 60 && deferred_ms < 350,
            "expected video deferral to wait ~80ms until primary LLM drained, got {deferred_ms}ms"
        );
        assert!(events.lock().unwrap().iter().any(|e| matches!(
            e,
            AdmissionStatus::ContentionDeferred {
                primary_active_slots: 3,
                ..
            }
        )));
    }
}

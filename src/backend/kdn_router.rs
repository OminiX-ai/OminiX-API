//! Unified Health-Aware KV-Directory Router (`KdnRouter`, PRD §1.3).
//!
//! Merges heterogeneous inference backends (Ascend 910B Pods of arbitrary size,
//! Apple Silicon MLX nodes, NVIDIA CUDA / OminiX-SGLang shims, and local engines)
//! behind a single 4-level health-aware routing plane:
//!   0. Health & Drain filter (auto-excludes unhealthy / draining replicas)
//!   1. Explicit OASP sticky replica (`preferred_replica_id`, strict when pinned)
//!   2. Live `/v1/oasp/kv/directory` warm KV prefix match (epoch-verified)
//!   3. Rendezvous (HRW) consistent hash over healthy replicas (with role affinity)
//!   4. Least-loaded healthy overflow replica

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::capabilities::{
    ArchKind, BackendCapabilities, BackendRole, DiscoveredHealth, ParallelTopology,
};
use super::catalog::ModelCatalog;
use super::kdn_prefill::{
    KdnDataPlaneMetrics, KdnLinkTelemetry, KdnOrchestrationOutcome, KdnOrchestrationRequest,
    KdnPrefillOrchestrator,
};
use super::traits::{
    BackendError, HttpOpenAiBackend, InferenceBackend, KvDirectorySnapshot, SglangBackendAdapter,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Prompt token threshold above which cold requests prefer `OriginPrefill` nodes
/// (e.g., 910B/CUDA pods) over `EdgeDecode` nodes when both serve the model (PRD §1.3).
const PREFILL_OFFLOAD_COLD_TOKEN_THRESHOLD: usize = 8_192;

/// Number of consecutive failed health probes before a replica is marked unhealthy.
const UNHEALTHY_FAILURE_THRESHOLD: u32 = 1;

/// Maximum load skew above the least-loaded replica before prefix affinity overflows.
const MAX_AFFINITY_LOAD_SKEW: usize = 2;

/// Lightweight routing view of a ready model replica used by unified HRW + KV-directory selection.
#[derive(Debug, Clone)]
pub struct ReplicaRouteView {
    pub replica_id: String,
    #[allow(dead_code)]
    pub node_id: String,
    pub active_slots: usize,
    pub max_slots: usize,
    /// Non-zero when this replica is verified via live `/v1/oasp/kv/directory`
    /// telemetry to hold warm KV state matching this request's prefix (higher = better).
    pub kv_warm_score: u64,
}

/// Result of replica selection for an incoming request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaSelection {
    pub index: usize,
    pub replica_id: String,
    pub affinity_hit: bool,
}

/// Deterministic FNV-1a 64-bit hash for prefix keys.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// SplitMix64 avalanche mixer for uniform Rendezvous / HRW consistent hashing.
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Rendezvous (HRW) score for `(prefix_hash, replica_id)`.
fn hrw_score(prefix_hash: u64, replica_id: &str) -> u64 {
    let r_hash = fnv1a_64(replica_id.as_bytes());
    mix64(prefix_hash ^ r_hash.rotate_left(17))
}

/// Select a ready replica using:
/// 1. Explicit `preferred_replica_id` (e.g. OASP `ctx_id` owner),
/// 2. Live `/v1/oasp/kv/directory`-verified warm KV replica if within load headroom,
/// 3. Rendezvous (HRW) sticky prefix affinity from `prefix_key` if within load headroom,
/// 4. Least-loaded overflow replica.
pub fn select_replica(
    candidates: &[ReplicaRouteView],
    prefix_key: Option<&str>,
    preferred_replica_id: Option<&str>,
) -> Option<ReplicaSelection> {
    select_replica_with_pin(candidates, prefix_key, preferred_replica_id, false)
}

pub fn select_replica_with_pin(
    candidates: &[ReplicaRouteView],
    prefix_key: Option<&str>,
    preferred_replica_id: Option<&str>,
    strict_preferred: bool,
) -> Option<ReplicaSelection> {
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        let affinity_hit = preferred_replica_id
            .is_some_and(|p| p == candidates[0].replica_id)
            || prefix_key.is_some_and(|k| !k.is_empty());
        return Some(ReplicaSelection {
            index: 0,
            replica_id: candidates[0].replica_id.clone(),
            affinity_hit,
        });
    }

    let min_active = candidates
        .iter()
        .map(|c| c.active_slots)
        .min()
        .unwrap_or(0);

    let within_headroom = |c: &ReplicaRouteView| {
        let cap = c.max_slots.max(1);
        c.active_slots < cap && c.active_slots <= min_active.saturating_add(MAX_AFFINITY_LOAD_SKEW)
    };

    // 1. Explicit sticky replica (e.g., OASP context owner carrying stateful `previous_response_id`)
    if let Some(pref) = preferred_replica_id.filter(|s| !s.is_empty()) {
        if let Some((idx, c)) = candidates
            .iter()
            .enumerate()
            .find(|(_, c)| c.replica_id == pref)
        {
            if strict_preferred || within_headroom(c) {
                return Some(ReplicaSelection {
                    index: idx,
                    replica_id: c.replica_id.clone(),
                    affinity_hit: true,
                });
            }
        }
    }

    // 2. Live `/v1/oasp/kv/directory`-verified warm KV replica
    if let Some((idx, c)) = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.kv_warm_score > 0 && within_headroom(c))
        .max_by(|(_, a), (_, b)| {
            a.kv_warm_score
                .cmp(&b.kv_warm_score)
                .then_with(|| b.active_slots.cmp(&a.active_slots))
        })
    {
        return Some(ReplicaSelection {
            index: idx,
            replica_id: c.replica_id.clone(),
            affinity_hit: true,
        });
    }

    // 3. Prefix-hash Rendezvous (HRW) sticky affinity
    if let Some(key) = prefix_key.filter(|s| !s.is_empty()) {
        let p_hash = fnv1a_64(key.as_bytes());
        if let Some((idx, c)) = candidates
            .iter()
            .enumerate()
            .max_by_key(|(_, c)| hrw_score(p_hash, &c.replica_id))
        {
            if within_headroom(c) {
                return Some(ReplicaSelection {
                    index: idx,
                    replica_id: c.replica_id.clone(),
                    affinity_hit: true,
                });
            }
        }
    }

    // 4. Least-loaded overflow replica
    let (best_idx, best) = candidates
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let ratio_a = (a.active_slots as f64) / (a.max_slots.max(1) as f64);
            let ratio_b = (b.active_slots as f64) / (b.max_slots.max(1) as f64);
            ratio_a
                .partial_cmp(&ratio_b)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.active_slots.cmp(&b.active_slots))
                .then_with(|| a.replica_id.cmp(&b.replica_id))
        })?;

    Some(ReplicaSelection {
        index: best_idx,
        replica_id: best.replica_id.clone(),
        affinity_hit: false,
    })
}

fn push_truncated(buf: &mut String, s: &str, max_bytes: usize) {
    if buf.len() >= max_bytes {
        return;
    }
    let remaining = max_bytes - buf.len();
    if s.len() <= remaining {
        buf.push_str(s);
    } else {
        let mut end = remaining;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        buf.push_str(&s[..end]);
    }
}

fn value_text_preview(v: &Value, buf: &mut String, max_bytes: usize) {
    match v {
        Value::String(s) => push_truncated(buf, s, max_bytes),
        Value::Array(arr) => {
            for item in arr {
                if buf.len() >= max_bytes {
                    break;
                }
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    push_truncated(buf, t, max_bytes);
                } else if let Some(s) = item.as_str() {
                    push_truncated(buf, s, max_bytes);
                }
            }
        }
        _ => {}
    }
}

/// Extract a stable multi-turn prefix key from an OpenAI `/v1/chat/completions` JSON body.
pub fn extract_prefix_key_from_chat(body: &Value) -> Option<String> {
    if let Some(k) = body
        .pointer("/x_ominix_cache/prefix_key")
        .or_else(|| body.get("session_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return Some(k.to_string());
    }

    let messages = body.get("messages")?.as_array()?;
    let mut prefix = String::new();
    const MAX_PREFIX_BYTES: usize = 2048;
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            push_truncated(&mut prefix, role, MAX_PREFIX_BYTES);
            push_truncated(&mut prefix, ":", MAX_PREFIX_BYTES);
            if let Some(c) = msg.get("content") {
                value_text_preview(c, &mut prefix, MAX_PREFIX_BYTES);
            }
            push_truncated(&mut prefix, "\n", MAX_PREFIX_BYTES);
        } else if role == "user" {
            push_truncated(&mut prefix, "user:", MAX_PREFIX_BYTES);
            if let Some(c) = msg.get("content") {
                value_text_preview(c, &mut prefix, MAX_PREFIX_BYTES);
            }
            break;
        }
    }
    if prefix.is_empty() {
        None
    } else {
        Some(prefix)
    }
}

/// Extract a stable prefix key from an OpenAI `/v1/responses` JSON body.
pub fn extract_prefix_key_from_responses(body: &Value) -> Option<String> {
    if let Some(k) = body
        .pointer("/x_ominix_cache/prefix_key")
        .or_else(|| body.get("previous_response_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return Some(k.to_string());
    }

    let mut prefix = String::new();
    const MAX_PREFIX_BYTES: usize = 2048;
    if let Some(inst) = body.get("instructions").and_then(Value::as_str) {
        push_truncated(&mut prefix, "inst:", MAX_PREFIX_BYTES);
        push_truncated(&mut prefix, inst, MAX_PREFIX_BYTES);
        push_truncated(&mut prefix, "\n", MAX_PREFIX_BYTES);
    }
    if let Some(input) = body.get("input") {
        match input {
            Value::String(s) => push_truncated(&mut prefix, s, MAX_PREFIX_BYTES),
            Value::Array(arr) => {
                if let Some(first) = arr.first() {
                    if let Some(c) = first.get("content") {
                        value_text_preview(c, &mut prefix, MAX_PREFIX_BYTES);
                    } else if let Some(t) = first.get("text").and_then(Value::as_str) {
                        push_truncated(&mut prefix, t, MAX_PREFIX_BYTES);
                    }
                }
            }
            _ => {}
        }
    }
    if prefix.is_empty() {
        None
    } else {
        Some(prefix)
    }
}

/// Extract a stable prefix key from an OASP `task.submit` / `ctx.fork` params object.
pub fn extract_prefix_key_from_oasp(params: &Value, ctx_id: Option<&str>) -> Option<String> {
    if let Some(cid) = ctx_id.filter(|s| !s.is_empty()) {
        return Some(cid.to_string());
    }
    extract_prefix_key_from_responses(params).or_else(|| {
        params
            .get("delta")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|s| s.chars().take(512).collect())
    })
}

/// Routing request inputs supplied by HTTP/WS/OASP entrypoints.
#[derive(Debug, Clone, Default)]
pub struct KdnRouteRequest {
    pub model_id: String,
    pub prefix_key: Option<String>,
    pub preferred_replica_id: Option<String>,
    pub strict_preferred: bool,
    pub estimated_prompt_tokens: Option<usize>,
    pub require_vision: bool,
    /// Optional live inter-node link telemetry feeding `lmkdn::PrefillTransferPlan::decide`.
    pub link: Option<KdnLinkTelemetry>,
}

/// RAII lease on a selected backend replica. Increments `active_slots` on acquire
/// and decrements atomically on drop.
pub struct KdnRouteLease {
    pub replica_id: String,
    pub node_id: String,
    pub backend: Arc<dyn InferenceBackend>,
    pub affinity_hit: bool,
    pub kv_directory_hit: bool,
    pub role: BackendRole,
    pub capabilities: BackendCapabilities,
    active_slots: Arc<AtomicUsize>,
    last_used_ms: Arc<AtomicU64>,
}

impl Drop for KdnRouteLease {
    fn drop(&mut self) {
        self.active_slots.fetch_sub(1, Ordering::AcqRel);
        self.last_used_ms.store(now_ms(), Ordering::Release);
    }
}

/// Public snapshot of a single registered backend replica in `KdnRouter`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KdnReplicaSnapshot {
    pub replica_id: String,
    pub node_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    pub models: Vec<String>,
    pub engine: String,
    pub arch: ArchKind,
    pub role: BackendRole,
    pub healthy: bool,
    pub draining: bool,
    pub vision: bool,
    pub oasp_native: bool,
    pub active_slots: usize,
    pub max_slots: usize,
    pub waiting_count: usize,
    pub latency_ms: u64,
    pub last_health_ms: u64,
    pub consecutive_failures: u32,
    pub prefix_hits: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    pub topology: ParallelTopology,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kdn_tcp_addr: Option<String>,
    pub kv_entries: usize,
    pub kv_ram_entries: usize,
    pub kv_disk_entries: usize,
    pub kv_l3_entries: usize,
    pub kv_epoch: u64,
}

/// Aggregate KDN router counters for Telemetry (L2 + L3).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KdnRouterMetrics {
    pub total_routed: u64,
    pub total_kv_directory_hits: u64,
    pub total_hrw_affinity_hits: u64,
    pub total_unhealthy_exclusions: u64,
    pub total_origin_prefill_offloads: u64,
}

struct KdnReplicaRecord {
    replica_id: String,
    node_id: String,
    backend: Arc<dyn InferenceBackend>,
    healthy: bool,
    draining: bool,
    consecutive_failures: u32,
    active_slots: Arc<AtomicUsize>,
    remote_active_slots: usize,
    max_slots: usize,
    waiting_count: usize,
    latency_ms: u64,
    last_health_ms: u64,
    last_used_ms: Arc<AtomicU64>,
    prefix_hits: u64,
    discovered_model: Option<String>,
    discovered_caps: BackendCapabilities,
    discovered_models_raw: Option<Value>,
    kv_dir: Option<KvDirectorySnapshot>,
}

struct RouterInner {
    replicas: HashMap<String, KdnReplicaRecord>,
    /// Observed warm prefix ownership verified against `/v1/oasp/kv/directory` epochs:
    /// `(model_id, prefix_hash) -> (replica_id, kv_epoch, updated_ms)`.
    prefix_owners: HashMap<(String, u64), (String, u64, u64)>,
    metrics: KdnRouterMetrics,
}

/// Unified health-aware KV-directory router across Ascend, MLX, and CUDA/SGLang,
/// integrated with the real [`lmkdn`] Prefill-as-a-Service orchestrator.
pub struct KdnRouter {
    inner: RwLock<RouterInner>,
    prefill: Arc<KdnPrefillOrchestrator>,
}

impl Default for KdnRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl KdnRouter {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(RouterInner {
                replicas: HashMap::new(),
                prefix_owners: HashMap::new(),
                metrics: KdnRouterMetrics::default(),
            }),
            prefill: Arc::new(KdnPrefillOrchestrator::new()),
        }
    }

    pub fn prefill_orchestrator(&self) -> Arc<KdnPrefillOrchestrator> {
        Arc::clone(&self.prefill)
    }

    pub fn data_plane_metrics(&self) -> KdnDataPlaneMetrics {
        self.prefill.metrics_snapshot()
    }

    pub fn register_kdn_peer(&self, node_id: impl Into<String>, addr: std::net::SocketAddr) {
        self.prefill.register_peer(node_id, addr);
    }

    /// Execute full `lmkdn` Prefill-as-a-Service orchestration (planner -> TCP KV push -> Edge Decode lease).
    pub async fn orchestrate_prefill_and_lease(
        &self,
        req: KdnOrchestrationRequest,
    ) -> Result<KdnOrchestrationOutcome, BackendError> {
        self.prefill.orchestrate_prefill_to_edge(self, req).await
    }

    /// Export all healthy replicas' KV directories as canonical [`lmkdn::KvDirectorySnapshot`]s.
    pub async fn kv_directory_snapshots_lmkdn(&self) -> Vec<lmkdn::KvDirectorySnapshot> {
        let inner = self.inner.read().await;
        let mut out = Vec::new();
        for r in inner.replicas.values() {
            if !r.healthy {
                continue;
            }
            if let Some(ref dir) = r.kv_dir {
                let model = r
                    .discovered_model
                    .clone()
                    .or_else(|| r.backend.served_models().into_iter().next())
                    .unwrap_or_else(|| "unknown".to_string());
                let profile = r
                    .discovered_caps
                    .kdn_profile_id
                    .as_deref()
                    .unwrap_or(lmkdn::DSV41_PROFILE_ID);
                out.push(dir.to_lmkdn(&r.node_id, &r.replica_id, &model, profile));
            }
        }
        out
    }

    /// Build from optional environment multi-upstream configuration:
    /// - `OMINIX_UPSTREAMS`: comma-separated list of OpenAI/OASP/Ascend/MLX base URLs
    ///   (optionally prefixed with `role=origin_prefill|edge_decode|colocated@http://...`)
    /// - `OMINIX_RESPONSES_UPSTREAM_URL` (if `OMINIX_UPSTREAMS` is unset)
    /// - Optional `SglangRouter` (CUDA worker-v0 shim)
    pub fn from_env_and_backends(
        responses_upstream: Option<&crate::handlers::responses::ResponsesUpstream>,
        sglang_router: Option<Arc<crate::engines::sglang::SglangRouter>>,
    ) -> Arc<Self> {
        let router = Arc::new(Self::new());
        let timeout_secs = std::env::var("OMINIX_UPSTREAM_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1_800);
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(timeout_secs))
            .no_proxy()
            .build()
            .expect("kdn router reqwest client");

        let shared_token = std::env::var("OMINIX_RESPONSES_UPSTREAM_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::var("OMINIX_RESPONSES_UPSTREAM_TOKEN_FILE")
                    .ok()
                    .and_then(|p| std::fs::read_to_string(p).ok())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });

        let mut registered_any_http = false;
        if let Ok(raw) = std::env::var("OMINIX_UPSTREAMS") {
            for (idx, item) in raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .enumerate()
            {
                let (role, url) = if let Some((prefix, rest)) = item.split_once('@') {
                    if let Some(r) = prefix.strip_prefix("role=") {
                        (BackendRole::parse(r), rest.trim())
                    } else {
                        (BackendRole::Colocated, item)
                    }
                } else {
                    (BackendRole::Colocated, item)
                };
                let mut caps = BackendCapabilities::default();
                caps.role = role;
                let node_id = reqwest::Url::parse(url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_string))
                    .unwrap_or_else(|| format!("upstream-{idx}"));
                let backend = Arc::new(HttpOpenAiBackend::new(
                    format!("upstream-{idx}"),
                    node_id,
                    url,
                    shared_token.clone(),
                    vec![],
                    true,
                    caps,
                    client.clone(),
                ));
                if let Ok(mut guard) = router.inner.try_write() {
                    Self::insert_locked(&mut guard, backend);
                }
                registered_any_http = true;
            }
        }

        if !registered_any_http {
            if let Some(up) = responses_upstream {
                let node_id = reqwest::Url::parse(up.base_url())
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_string))
                    .unwrap_or_else(|| "upstream-0".to_string());
                let backend = Arc::new(HttpOpenAiBackend::new(
                    "upstream-0",
                    node_id,
                    up.base_url().to_string(),
                    up.token().map(str::to_string),
                    up.configured_models(),
                    up.configured_models().is_empty(),
                    BackendCapabilities::default(),
                    client,
                ));
                if let Ok(mut guard) = router.inner.try_write() {
                    Self::insert_locked(&mut guard, backend);
                }
            }
        }

        if let Some(sgl) = sglang_router {
            let adapter = Arc::new(SglangBackendAdapter::new("sglang-0", "cuda-0", sgl));
            if let Ok(mut guard) = router.inner.try_write() {
                Self::insert_locked(&mut guard, adapter);
            }
        }

        router
    }

    fn insert_locked(inner: &mut RouterInner, backend: Arc<dyn InferenceBackend>) {
        let caps = backend.capabilities();
        let rid = backend.backend_id().to_string();
        let nid = backend.node_id().to_string();
        let max_slots = caps.max_slots.max(1);
        let now = now_ms();
        inner.replicas.insert(
            rid.clone(),
            KdnReplicaRecord {
                replica_id: rid,
                node_id: nid,
                backend,
                healthy: true,
                draining: false,
                consecutive_failures: 0,
                active_slots: Arc::new(AtomicUsize::new(0)),
                remote_active_slots: 0,
                max_slots,
                waiting_count: 0,
                latency_ms: 0,
                last_health_ms: 0,
                last_used_ms: Arc::new(AtomicU64::new(now)),
                prefix_hits: 0,
                discovered_model: None,
                discovered_caps: caps,
                discovered_models_raw: None,
                kv_dir: None,
            },
        );
    }

    /// Register or replace a backend replica in the unified router.
    pub async fn register_backend(&self, backend: Arc<dyn InferenceBackend>) {
        let caps = backend.capabilities();
        if let Some(ref tcp_addr) = caps.kdn_tcp_addr {
            if let Ok(sock) = tcp_addr.parse::<std::net::SocketAddr>() {
                self.prefill.register_peer(backend.node_id(), sock);
            }
        }
        let mut inner = self.inner.write().await;
        Self::insert_locked(&mut inner, backend);
    }

    /// Remove a backend replica by ID.
    pub async fn unregister_backend(&self, replica_id: &str) -> bool {
        self.inner.write().await.replicas.remove(replica_id).is_some()
    }

    /// Mark a replica as draining (stops receiving new requests immediately).
    pub async fn set_draining(&self, replica_id: &str, draining: bool) -> bool {
        let mut inner = self.inner.write().await;
        if let Some(r) = inner.replicas.get_mut(replica_id) {
            r.draining = draining;
            true
        } else {
            false
        }
    }

    /// Mark all replicas hosted on `node_id` as draining or active (used on node cordon/drain).
    pub async fn set_node_draining(&self, node_id: &str, draining: bool) -> usize {
        let mut inner = self.inner.write().await;
        let mut count = 0usize;
        for r in inner.replicas.values_mut() {
            if r.node_id == node_id {
                r.draining = draining;
                count += 1;
            }
        }
        count
    }

    /// Mark a replica unhealthy immediately (e.g. after transport failure) so traffic fails over.
    pub async fn mark_unhealthy(&self, replica_id: &str) {
        let mut inner = self.inner.write().await;
        if let Some(r) = inner.replicas.get_mut(replica_id) {
            r.consecutive_failures = r.consecutive_failures.saturating_add(1);
            if r.consecutive_failures >= UNHEALTHY_FAILURE_THRESHOLD {
                r.healthy = false;
            }
        }
    }

    pub async fn is_empty(&self) -> bool {
        self.inner.read().await.replicas.is_empty()
    }

    pub async fn has_route_for_model(&self, model_id: &str) -> bool {
        let inner = self.inner.read().await;
        inner
            .replicas
            .values()
            .any(|r| r.backend.supports_model(model_id))
    }

    /// True when both a healthy `OriginPrefill` and a healthy `EdgeDecode` replica
    /// can serve `model_id` (real disaggregated KDN Prefill-as-a-Service mode).
    pub async fn has_kdn_prefill_pair(&self, model_id: &str) -> bool {
        let inner = self.inner.read().await;
        let has_origin = inner.replicas.values().any(|r| {
            r.healthy
                && !r.draining
                && r.discovered_caps.role == BackendRole::OriginPrefill
                && r.backend.supports_model(model_id)
        });
        let has_edge = inner.replicas.values().any(|r| {
            r.healthy
                && !r.draining
                && r.discovered_caps.role == BackendRole::EdgeDecode
                && r.backend.supports_model(model_id)
        });
        has_origin && has_edge
    }

    /// Probe `/health`, `/v1/models`, and `/v1/oasp/kv/directory` across all registered
    /// backends in parallel, auto-excluding unhealthy replicas and updating `ModelCatalog`.
    pub async fn refresh_all_health_and_kv(&self, catalog: Option<&ModelCatalog>) {
        let targets: Vec<(String, Arc<dyn InferenceBackend>)> = {
            let inner = self.inner.read().await;
            inner
                .replicas
                .iter()
                .map(|(k, v)| (k.clone(), Arc::clone(&v.backend)))
                .collect()
        };
        if targets.is_empty() {
            return;
        }

        let mut handles = Vec::with_capacity(targets.len());
        for (rid, backend) in targets {
            handles.push(tokio::spawn(async move {
                let health = backend.probe_health().await;
                let (models_raw, kv_dir) = if health.healthy {
                    let (m, kv) = tokio::join!(backend.list_models(), backend.fetch_kv_directory());
                    (m, kv)
                } else {
                    (None, None)
                };
                (rid, health, models_raw, kv_dir)
            }));
        }

        let mut updates = Vec::with_capacity(handles.len());
        for h in handles {
            if let Ok(item) = h.await {
                updates.push(item);
            }
        }

        let now = now_ms();
        let mut catalog_merges: Vec<(DiscoveredHealth, Option<Value>, String)> = Vec::new();
        {
            let mut inner = self.inner.write().await;
            for (rid, health, models_raw, kv_dir) in updates {
                let Some(rec) = inner.replicas.get_mut(&rid) else {
                    continue;
                };
                rec.last_health_ms = now;
                rec.latency_ms = health.latency_ms;
                if health.healthy && health.ready {
                    rec.healthy = true;
                    rec.consecutive_failures = 0;
                    rec.remote_active_slots = health.active_slots;
                    rec.max_slots = health.max_slots.max(1);
                    rec.waiting_count = health.waiting_count;
                    if let Some(ref caps) = health.capabilities {
                        if let Some(ref tcp_addr) = caps.kdn_tcp_addr {
                            if let Ok(sock) = tcp_addr.parse::<std::net::SocketAddr>() {
                                self.prefill.register_peer(&rec.node_id, sock);
                            }
                        }
                        let prev_role = rec.discovered_caps.role;
                        rec.discovered_caps = caps.clone();
                        if rec.discovered_caps.role == BackendRole::Colocated
                            && prev_role != BackendRole::Colocated
                        {
                            rec.discovered_caps.role = prev_role;
                        }
                    }
                    if let Some(ref mid) = health.discovered_model {
                        rec.discovered_model = Some(mid.clone());
                    }
                    if let Some(ref mraw) = models_raw {
                        rec.discovered_models_raw = Some(mraw.clone());
                    }
                    if kv_dir.is_some() {
                        rec.kv_dir = kv_dir;
                    }
                    if catalog.is_some() {
                        let disc = DiscoveredHealth {
                            healthy: true,
                            model_id: rec.discovered_model.clone(),
                            capabilities: rec.discovered_caps.clone(),
                            latency_ms: health.latency_ms,
                            raw: None,
                        };
                        catalog_merges.push((
                            disc,
                            rec.discovered_models_raw.clone(),
                            rec.discovered_caps.engine.clone(),
                        ));
                    }
                } else {
                    rec.consecutive_failures = rec.consecutive_failures.saturating_add(1);
                    if rec.consecutive_failures >= UNHEALTHY_FAILURE_THRESHOLD {
                        rec.healthy = false;
                    }
                }
            }
        }

        if let Some(cat) = catalog {
            for (disc, models_raw, engine) in catalog_merges {
                cat.merge_discovered(&disc, models_raw.as_ref(), &engine)
                    .await;
            }
        }
    }

    /// Spawn a background health & KV-directory refresh loop (no-op if no backends exist).
    pub fn spawn_background_refresh(
        self: &Arc<Self>,
        catalog: Arc<ModelCatalog>,
        interval: Duration,
    ) -> tokio::task::JoinHandle<()> {
        let router = Arc::clone(self);
        tokio::spawn(async move {
            router.refresh_all_health_and_kv(Some(&catalog)).await;
            let mut tick = tokio::time::interval(interval.max(Duration::from_millis(500)));
            tick.tick().await;
            loop {
                tick.tick().await;
                router.refresh_all_health_and_kv(Some(&catalog)).await;
            }
        })
    }

    /// Select the best healthy replica via 4-level KV-directory + HRW + least-loaded
    /// routing and acquire an RAII [`KdnRouteLease`].
    pub async fn select_and_lease(
        &self,
        req: &KdnRouteRequest,
    ) -> Result<KdnRouteLease, BackendError> {
        let mut inner = self.inner.write().await;

        let matching_total = inner
            .replicas
            .values()
            .filter(|r| r.backend.supports_model(&req.model_id))
            .count();
        if matching_total == 0 {
            return Err(BackendError::new(
                404,
                "model_not_found",
                format!("no registered backend serves model '{}'", req.model_id),
            ));
        }

        let mut eligible_ids: Vec<String> = inner
            .replicas
            .values()
            .filter(|r| r.backend.supports_model(&req.model_id) && r.healthy && !r.draining)
            .map(|r| r.replica_id.clone())
            .collect();

        let excluded = matching_total.saturating_sub(eligible_ids.len());
        if excluded > 0 {
            inner.metrics.total_unhealthy_exclusions += excluded as u64;
        }

        if eligible_ids.is_empty() {
            return Err(BackendError::new(
                503,
                "backend_unavailable",
                format!(
                    "all {matching_total} backend replica(s) for '{}' are unhealthy or draining",
                    req.model_id
                ),
            ));
        }

        // If the request contains images, prefer vision-capable healthy replicas when any exist.
        if req.require_vision {
            let vision_ids: Vec<String> = eligible_ids
                .iter()
                .filter(|rid| inner.replicas[*rid].discovered_caps.vision)
                .cloned()
                .collect();
            if !vision_ids.is_empty() {
                eligible_ids = vision_ids;
            }
        }

        eligible_ids.sort();

        let prefix_hash = req
            .prefix_key
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|k| fnv1a_64(k.as_bytes()));
        let known_owner = prefix_hash.and_then(|ph| {
            inner
                .prefix_owners
                .get(&(req.model_id.clone(), ph))
                .cloned()
        });

        // Build candidate views with KV-directory warm scores.
        let mut views: Vec<ReplicaRouteView> = eligible_ids
            .iter()
            .map(|rid| {
                let r = &inner.replicas[rid];
                let mut kv_warm_score = 0u64;
                if let Some(ref key) = req.prefix_key {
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
                            _ => {}
                        }
                    }
                }
                let local_active = r.active_slots.load(Ordering::Acquire);
                ReplicaRouteView {
                    replica_id: r.replica_id.clone(),
                    node_id: r.node_id.clone(),
                    active_slots: local_active.max(r.remote_active_slots),
                    max_slots: r.max_slots.max(1),
                    kv_warm_score,
                }
            })
            .collect();

        // Prefill-as-a-Service role preference powered by real `lmkdn::PrefillTransferPlan::decide`:
        // When there is NO warm KV hit on any replica and `PrefillTransferPlan` selects
        // `OriginPrefillToEdge`, prefer healthy `OriginPrefill` replicas if present.
        let any_kv_warm = views.iter().any(|v| v.kv_warm_score > 0);
        let mut offloaded_to_origin = false;
        if !any_kv_warm && req.preferred_replica_id.is_none() {
            if let Some(prompt_tokens) = req.estimated_prompt_tokens {
                let link = req.link.clone().unwrap_or_default();
                let (_, decision) = self.prefill.evaluate_plan(
                    &req.model_id,
                    None,
                    prompt_tokens,
                    0,
                    &link,
                );
                if matches!(decision, lmkdn::PrefillOffloadDecision::OriginPrefillToEdge { .. })
                    || prompt_tokens >= PREFILL_OFFLOAD_COLD_TOKEN_THRESHOLD
                {
                    let origin_views: Vec<ReplicaRouteView> = views
                        .iter()
                        .filter(|v| {
                            inner.replicas[&v.replica_id].discovered_caps.role
                                == BackendRole::OriginPrefill
                        })
                        .cloned()
                        .collect();
                    if !origin_views.is_empty() {
                        views = origin_views;
                        offloaded_to_origin = true;
                    }
                }
            }
        }

        let selected = select_replica_with_pin(
            &views,
            req.prefix_key.as_deref(),
            req.preferred_replica_id.as_deref(),
            req.strict_preferred,
        )
        .ok_or_else(|| BackendError::new(503, "backend_unavailable", "no selectable replica"))?;

        let kv_directory_hit = views[selected.index].kv_warm_score > 0;
        let now = now_ms();
        let rec = inner.replicas.get_mut(&selected.replica_id).ok_or_else(|| {
            BackendError::new(503, "backend_unavailable", "selected replica disappeared")
        })?;
        let selected_epoch = rec.kv_dir.as_ref().map(|d| d.epoch).unwrap_or(0);
        rec.active_slots.fetch_add(1, Ordering::AcqRel);
        rec.last_used_ms.store(now, Ordering::Release);
        if selected.affinity_hit {
            rec.prefix_hits += 1;
        }

        let lease = KdnRouteLease {
            replica_id: rec.replica_id.clone(),
            node_id: rec.node_id.clone(),
            backend: Arc::clone(&rec.backend),
            affinity_hit: selected.affinity_hit,
            kv_directory_hit,
            role: rec.discovered_caps.role,
            capabilities: rec.discovered_caps.clone(),
            active_slots: Arc::clone(&rec.active_slots),
            last_used_ms: Arc::clone(&rec.last_used_ms),
        };

        if let Some(ph) = prefix_hash {
            if inner.prefix_owners.len() >= 4096 {
                inner.prefix_owners.clear();
            }
            inner.prefix_owners.insert(
                (req.model_id.clone(), ph),
                (lease.replica_id.clone(), selected_epoch, now),
            );
        }
        inner.metrics.total_routed += 1;
        if kv_directory_hit {
            inner.metrics.total_kv_directory_hits += 1;
            let hit_tier = req
                .prefix_key
                .as_deref()
                .and_then(|k| {
                    inner
                        .replicas
                        .get(&lease.replica_id)
                        .and_then(|r| r.kv_dir.as_ref())
                        .and_then(|d| d.entries.iter().find(|e| e.hash == k))
                        .map(|e| e.tier.as_str())
                })
                .unwrap_or("l15");
            self.prefill.record_directory_hit(hit_tier);
        } else {
            self.prefill.record_kv_miss();
            if selected.affinity_hit {
                inner.metrics.total_hrw_affinity_hits += 1;
            }
        }
        if offloaded_to_origin {
            inner.metrics.total_origin_prefill_offloads += 1;
        }

        Ok(lease)
    }

    /// Lease a healthy, non-draining replica with explicit [`BackendRole`] (`OriginPrefill` or `EdgeDecode`).
    async fn select_by_role(
        &self,
        req: &KdnRouteRequest,
        role: BackendRole,
    ) -> Result<KdnRouteLease, BackendError> {
        let mut inner = self.inner.write().await;
        let mut eligible_ids: Vec<String> = inner
            .replicas
            .values()
            .filter(|r| {
                r.backend.supports_model(&req.model_id)
                    && r.healthy
                    && !r.draining
                    && r.discovered_caps.role == role
            })
            .map(|r| r.replica_id.clone())
            .collect();
        if eligible_ids.is_empty() {
            return Err(BackendError::new(
                503,
                "role_unavailable",
                format!(
                    "no healthy {} replica available for '{}'",
                    role.as_str(),
                    req.model_id
                ),
            ));
        }
        if req.require_vision {
            let vis: Vec<String> = eligible_ids
                .iter()
                .filter(|rid| inner.replicas[*rid].discovered_caps.vision)
                .cloned()
                .collect();
            if !vis.is_empty() {
                eligible_ids = vis;
            }
        }
        eligible_ids.sort();
        let views: Vec<ReplicaRouteView> = eligible_ids
            .iter()
            .map(|rid| {
                let r = &inner.replicas[rid];
                ReplicaRouteView {
                    replica_id: r.replica_id.clone(),
                    node_id: r.node_id.clone(),
                    active_slots: r.active_slots.load(Ordering::Acquire).max(r.remote_active_slots),
                    max_slots: r.max_slots.max(1),
                    kv_warm_score: 0,
                }
            })
            .collect();
        let selected = select_replica_with_pin(&views, req.prefix_key.as_deref(), None, false)
            .ok_or_else(|| BackendError::new(503, "role_unavailable", "no selectable role replica"))?;
        let now = now_ms();
        let rec = inner.replicas.get_mut(&selected.replica_id).ok_or_else(|| {
            BackendError::new(503, "role_unavailable", "selected role replica disappeared")
        })?;
        rec.active_slots.fetch_add(1, Ordering::AcqRel);
        rec.last_used_ms.store(now, Ordering::Release);
        Ok(KdnRouteLease {
            replica_id: rec.replica_id.clone(),
            node_id: rec.node_id.clone(),
            backend: Arc::clone(&rec.backend),
            affinity_hit: selected.affinity_hit,
            kv_directory_hit: false,
            role: rec.discovered_caps.role,
            capabilities: rec.discovered_caps.clone(),
            active_slots: Arc::clone(&rec.active_slots),
            last_used_ms: Arc::clone(&rec.last_used_ms),
        })
    }

    pub async fn select_origin_prefill_lease(
        &self,
        req: &KdnRouteRequest,
    ) -> Result<KdnRouteLease, BackendError> {
        self.select_by_role(req, BackendRole::OriginPrefill).await
    }

    pub async fn select_edge_decode_lease(
        &self,
        req: &KdnRouteRequest,
    ) -> Result<KdnRouteLease, BackendError> {
        self.select_by_role(req, BackendRole::EdgeDecode).await
    }

    /// Retrieve a specific registered backend by `replica_id` (e.g., for OASP `ctx.pin`/`task.cancel`).
    pub async fn get_backend(&self, replica_id: &str) -> Option<Arc<dyn InferenceBackend>> {
        self.inner
            .read()
            .await
            .replicas
            .get(replica_id)
            .map(|r| Arc::clone(&r.backend))
    }

    /// Return all healthy registered backends (e.g., for `DELETE /v1/responses/{id}` fan-out).
    pub async fn healthy_backends(&self) -> Vec<Arc<dyn InferenceBackend>> {
        self.inner
            .read()
            .await
            .replicas
            .values()
            .filter(|r| r.healthy && !r.draining)
            .map(|r| Arc::clone(&r.backend))
            .collect()
    }

    /// Return all discovered backend `/v1/models` entries paired with live `BackendCapabilities`
    /// so `GET /v1/models` and `GET /models` preserve `vision: true`, `topology`, and model limits.
    pub async fn discovered_model_payloads(&self) -> Vec<(String, BackendCapabilities, Option<Value>)> {
        let inner = self.inner.read().await;
        let mut out = Vec::new();
        for r in inner.replicas.values() {
            if !r.healthy {
                continue;
            }
            out.push((
                r.replica_id.clone(),
                r.discovered_caps.clone(),
                r.discovered_models_raw.clone(),
            ));
        }
        out
    }

    /// Snapshot all replicas + router metrics for `/v1/ops/topology` and `/v1/ops/telemetry`.
    pub async fn snapshots(&self) -> (Vec<KdnReplicaSnapshot>, KdnRouterMetrics) {
        let inner = self.inner.read().await;
        let mut list: Vec<KdnReplicaSnapshot> = inner
            .replicas
            .values()
            .map(|r| {
                let mut models = r.backend.served_models();
                if let Some(ref dm) = r.discovered_model {
                    if !models.iter().any(|m| m == dm) {
                        models.push(dm.clone());
                    }
                }
                let active = r
                    .active_slots
                    .load(Ordering::Acquire)
                    .max(r.remote_active_slots);
                KdnReplicaSnapshot {
                    replica_id: r.replica_id.clone(),
                    node_id: r.node_id.clone(),
                    base_url: r.backend.base_url().map(str::to_string),
                    models,
                    engine: r.discovered_caps.engine.clone(),
                    arch: r.discovered_caps.arch.clone(),
                    role: r.discovered_caps.role,
                    healthy: r.healthy,
                    draining: r.draining,
                    vision: r.discovered_caps.vision,
                    oasp_native: r.discovered_caps.oasp_native,
                    active_slots: active,
                    max_slots: r.max_slots,
                    waiting_count: r.waiting_count,
                    latency_ms: r.latency_ms,
                    last_health_ms: r.last_health_ms,
                    consecutive_failures: r.consecutive_failures,
                    prefix_hits: r.prefix_hits,
                    context_window: r.discovered_caps.context_window,
                    max_output_tokens: r.discovered_caps.max_output_tokens,
                    topology: r.discovered_caps.topology.clone(),
                    kdn_tcp_addr: r.discovered_caps.kdn_tcp_addr.clone(),
                    kv_entries: r.kv_dir.as_ref().map(|d| d.count).unwrap_or(0),
                    kv_ram_entries: r.kv_dir.as_ref().map(|d| d.ram_entries).unwrap_or(0),
                    kv_disk_entries: r.kv_dir.as_ref().map(|d| d.disk_entries).unwrap_or(0),
                    kv_l3_entries: r.kv_dir.as_ref().map(|d| d.l3_entries).unwrap_or(0),
                    kv_epoch: r.kv_dir.as_ref().map(|d| d.epoch).unwrap_or(0),
                }
            })
            .collect();
        list.sort_by(|a, b| a.replica_id.cmp(&b.replica_id));
        (list, inner.metrics.clone())
    }

    pub async fn snapshot_json(&self) -> Value {
        let (replicas, metrics) = self.snapshots().await;
        let data_plane = self.data_plane_metrics();
        json!({
            "replicas": replicas,
            "metrics": metrics,
            "data_plane": data_plane,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::capabilities::BackendCapabilities;
    use salvo::prelude::*;
    use std::sync::atomic::AtomicBool;

    async fn spawn_mock_backend_server(
        healthy_flag: Arc<AtomicBool>,
        vision: bool,
        role: &'static str,
        kv_hash: Option<&'static str>,
        model: &'static str,
    ) -> (String, tokio::task::JoinHandle<()>) {
        #[derive(Clone)]
        struct MockSt {
            healthy: Arc<AtomicBool>,
            vision: bool,
            role: &'static str,
            kv_hash: Option<&'static str>,
            model: &'static str,
        }
        #[handler]
        async fn h_health(depot: &mut Depot, res: &mut Response) {
            let st = depot.obtain::<MockSt>().unwrap();
            if !st.healthy.load(Ordering::Acquire) {
                res.status_code(StatusCode::SERVICE_UNAVAILABLE);
                res.render(Json(json!({"status": "unhealthy"})));
                return;
            }
            res.render(Json(json!({
                "status": "ok",
                "engine": "ominix-ascend-rust",
                "oasp_native": true,
                "role": st.role,
                "model": st.model,
                "dp_size": 2,
                "tp_size": 8,
                "ep_size": 16,
                "nnodes": 2,
                "local_world_size": 8,
                "vision": st.vision,
                "max_model_len": 131072
            })));
        }
        #[handler]
        async fn h_models(depot: &mut Depot, res: &mut Response) {
            let st = depot.obtain::<MockSt>().unwrap();
            res.render(Json(json!({
                "object": "list",
                "data": [{
                    "id": st.model,
                    "object": "model",
                    "owned_by": "ominix-ascend-rust",
                    "max_model_len": 131072,
                    "vision": st.vision
                }]
            })));
        }
        #[handler]
        async fn h_kv(depot: &mut Depot, res: &mut Response) {
            let st = depot.obtain::<MockSt>().unwrap();
            let entries = match st.kv_hash {
                Some(h) => vec![json!({"hash": h, "tokens": 16384, "tier": "l15"})],
                None => vec![],
            };
            res.render(Json(json!({
                "epoch": 3,
                "count": entries.len(),
                "entries": entries
            })));
        }

        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let router = Router::new()
            .hoop(affix_state::inject(MockSt {
                healthy: healthy_flag,
                vision,
                role,
                kv_hash,
                model,
            }))
            .push(Router::with_path("health").get(h_health))
            .push(Router::with_path("v1/models").get(h_models))
            .push(Router::with_path("v1/oasp/kv/directory").get(h_kv));
        let acc = TcpListener::new(format!("127.0.0.1:{port}")).bind().await;
        let handle = tokio::spawn(async move {
            Server::new(acc).serve(router).await;
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        (format!("http://127.0.0.1:{port}"), handle)
    }

    #[tokio::test]
    async fn kdn_router_excludes_unhealthy_prefers_kv_hit_origin_prefill_and_vision() {
        let healthy_a = Arc::new(AtomicBool::new(true));
        let healthy_b = Arc::new(AtomicBool::new(true));
        let (url_a, h_a) = spawn_mock_backend_server(
            Arc::clone(&healthy_a),
            false,
            "edge_decode",
            Some("warm-prefix-b"),
            "DeepSeek-V4.1-Flash-1214",
        )
        .await;
        let (url_b, h_b) = spawn_mock_backend_server(
            Arc::clone(&healthy_b),
            true,
            "origin_prefill",
            None,
            "DeepSeek-V4.1-Flash-1214",
        )
        .await;

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let router = KdnRouter::new();
        router
            .register_backend(Arc::new(HttpOpenAiBackend::new(
                "edge-mlx-1",
                "ms001",
                url_a,
                None,
                vec!["DeepSeek-V4.1-Flash-1214".into()],
                false,
                BackendCapabilities::default(),
                client.clone(),
            )))
            .await;
        router
            .register_backend(Arc::new(HttpOpenAiBackend::new(
                "origin-910b-1",
                "bms-910b-01",
                url_b,
                None,
                vec!["DeepSeek-V4.1-Flash-1214".into()],
                false,
                BackendCapabilities::default(),
                client,
            )))
            .await;

        let catalog = ModelCatalog::new();
        router.refresh_all_health_and_kv(Some(&catalog)).await;

        // 1. Live KV-directory warm hit routes straight to edge-mlx-1!
        let l1 = router
            .select_and_lease(&KdnRouteRequest {
                model_id: "DeepSeek-V4.1-Flash-1214".into(),
                prefix_key: Some("warm-prefix-b".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(l1.replica_id, "edge-mlx-1");
        assert!(l1.kv_directory_hit);
        drop(l1);

        // 2. Cold long-context prompt (>= 8K tokens) offloads to OriginPrefill (910B Pod)!
        let l2 = router
            .select_and_lease(&KdnRouteRequest {
                model_id: "DeepSeek-V4.1-Flash-1214".into(),
                prefix_key: Some("brand-new-cold-repo".into()),
                estimated_prompt_tokens: Some(32_768),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(l2.replica_id, "origin-910b-1");
        assert_eq!(l2.role, BackendRole::OriginPrefill);
        drop(l2);

        // 3. Multimodal vision request routes to vision-capable replica (origin-910b-1)!
        let l3 = router
            .select_and_lease(&KdnRouteRequest {
                model_id: "DeepSeek-V4.1-Flash-1214".into(),
                require_vision: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(l3.replica_id, "origin-910b-1");
        assert!(l3.capabilities.vision);
        drop(l3);

        // 4. Unhealthy replica is automatically excluded on refresh!
        healthy_a.store(false, Ordering::Release);
        router.refresh_all_health_and_kv(Some(&catalog)).await;
        let l4 = router
            .select_and_lease(&KdnRouteRequest {
                model_id: "DeepSeek-V4.1-Flash-1214".into(),
                prefix_key: Some("warm-prefix-b".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(l4.replica_id, "origin-910b-1");
        drop(l4);

        // 5. Catalog captured vision=true and dynamic DP2/TP8/EP16 topology!
        let entry = catalog.get("DeepSeek-V4.1-Flash-1214").await.unwrap();
        assert!(entry.vision);
        assert_eq!(entry.context_window, Some(131_072));
        assert_eq!(entry.topology.as_ref().unwrap().ep_size, 16);

        h_a.abort();
        h_b.abort();
    }

    #[tokio::test]
    async fn lmkdn_origin_prefill_tcp_transfer_edge_decode_dedup_and_prometheus_metrics() {
        use crate::backend::kdn_prefill::build_test_dsv41_frame;
        use lmkdn::{
            KvObjectStore, KvProfile, MemoryObjectShield, PrefillOffloadDecision,
            PrefixChainHasher, TcpKvServer, TcpTransportConfig, TieredKvStore, TieredStoreConfig,
            TransferPolicy,
        };

        // 1. Start real `lmkdn::TieredKvStore` + `lmkdn::TcpKvServer` for Origin (910B) and Edge (Mac Studio).
        let origin_dir = tempfile::tempdir().unwrap();
        let edge_dir = tempfile::tempdir().unwrap();
        let gateway_dir = tempfile::tempdir().unwrap();
        let origin_shield = Arc::new(MemoryObjectShield::new("origin-l3-shield"));
        let origin_store = Arc::new(
            TieredKvStore::open(
                TieredStoreConfig::new(8 * 1024 * 1024, Some(32 * 1024 * 1024)),
                origin_dir.path(),
                Some(origin_shield),
            )
            .unwrap(),
        );
        let edge_store = Arc::new(
            TieredKvStore::open(
                TieredStoreConfig::new(8 * 1024 * 1024, Some(32 * 1024 * 1024)),
                edge_dir.path(),
                None,
            )
            .unwrap(),
        );
        let gateway_store = Arc::new(
            TieredKvStore::open(
                TieredStoreConfig::new(8 * 1024 * 1024, Some(32 * 1024 * 1024)),
                gateway_dir.path(),
                None,
            )
            .unwrap(),
        );

        let model_id = "DeepSeek-V4.1-Flash-1214";
        let profile = KvProfile::deepseek_v41_mla_c2();
        let hasher =
            PrefixChainHasher::new(model_id, &profile.profile_id, profile.block_tokens).unwrap();
        let prompt_tokens: Vec<i32> = (0..512).collect();
        let chunk_ids = hasher.hash_all_full_blocks(&prompt_tokens);
        assert_eq!(chunk_ids.len(), 2);

        // Populate Origin's TieredKvStore with real CRC32-protected LMKDN001 chunks (NVFP4 + Int2).
        for &cid in &chunk_ids {
            let frame = build_test_dsv41_frame(cid, model_id);
            origin_store.put(&frame).unwrap();
        }

        let origin_tcp = TcpKvServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            "bms-910b-01",
            origin_store.clone(),
            TcpTransportConfig::default(),
        )
        .unwrap();
        let edge_tcp = TcpKvServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            "ms001",
            edge_store.clone(),
            TcpTransportConfig::default(),
        )
        .unwrap();

        let origin_tcp_addr = origin_tcp.local_addr().to_string();
        let edge_tcp_addr = edge_tcp.local_addr().to_string();

        // 2. Register OriginPrefill + EdgeDecode HTTP backends in `KdnRouter` with their KDN TCP endpoints.
        let healthy_origin = Arc::new(AtomicBool::new(true));
        let healthy_edge = Arc::new(AtomicBool::new(true));
        let (url_origin, h_o) = spawn_mock_backend_server(
            healthy_origin,
            true,
            "origin_prefill",
            None,
            model_id,
        )
        .await;
        let (url_edge, h_e) = spawn_mock_backend_server(
            healthy_edge,
            true,
            "edge_decode",
            None,
            model_id,
        )
        .await;

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let kdn = Arc::new(KdnRouter::new());
        kdn.prefill_orchestrator()
            .attach_tiered_store(gateway_store.clone());

        let mut origin_caps = BackendCapabilities::default();
        origin_caps.role = BackendRole::OriginPrefill;
        origin_caps.kdn_tcp_addr = Some(origin_tcp_addr.clone());

        let mut edge_caps = BackendCapabilities::default();
        edge_caps.role = BackendRole::EdgeDecode;
        edge_caps.kdn_tcp_addr = Some(edge_tcp_addr.clone());

        kdn.register_backend(Arc::new(
            HttpOpenAiBackend::new(
                "origin-910b-1",
                "bms-910b-01",
                url_origin,
                None,
                vec![model_id.into()],
                false,
                origin_caps,
                client.clone(),
            )
            .with_kdn_tcp_addr(origin_tcp_addr),
        ))
        .await;
        kdn.register_backend(Arc::new(
            HttpOpenAiBackend::new(
                "edge-mlx-1",
                "ms001",
                url_edge,
                None,
                vec![model_id.into()],
                false,
                edge_caps,
                client.clone(),
            )
            .with_kdn_tcp_addr(edge_tcp_addr),
        ))
        .await;
        kdn.refresh_all_health_and_kv(None).await;

        // 3. Verify `lmkdn::PrefillTransferPlan::decide` across all 3 link tiers + short prompt.
        let orch = kdn.prefill_orchestrator();
        let (_, short_dec) = orch.evaluate_plan(model_id, None, 4_096, 0, &KdnLinkTelemetry::default());
        assert!(matches!(short_dec, PrefillOffloadDecision::LocalEdge { .. }));

        let (_, rdma_dec) = orch.evaluate_plan(
            model_id,
            None,
            65_536,
            0,
            &KdnLinkTelemetry {
                link_bandwidth_mbps: 40_000.0,
                link_rtt_ms: 0.2,
                ..Default::default()
            },
        );
        assert!(matches!(
            rdma_dec,
            PrefillOffloadDecision::OriginPrefillToEdge {
                policy: TransferPolicy::FullLossless,
                swa_hint: None,
                ..
            }
        ));

        let (_, wan_dec) = orch.evaluate_plan(
            model_id,
            None,
            65_536,
            0,
            &KdnLinkTelemetry {
                link_bandwidth_mbps: 900.0,
                link_rtt_ms: 15.0,
                ..Default::default()
            },
        );
        assert!(matches!(
            wan_dec,
            PrefillOffloadDecision::OriginPrefillToEdge {
                policy: TransferPolicy::AsymmetricWan,
                swa_hint: Some(_),
                ..
            }
        ));

        // 4. First cold 64K request over 10GbE LAN -> OriginPrefill pulls from Origin TCP server,
        //    pushes CRC32-verified LMKDN001 chunks to Edge TCP server, attaches SwaRecomputeHint(128),
        //    and hands off seamlessly to EdgeDecode!
        assert!(!edge_store.contains(&chunk_ids[0]));
        let outcome1 = kdn
            .orchestrate_prefill_and_lease(KdnOrchestrationRequest {
                route: KdnRouteRequest {
                    model_id: model_id.into(),
                    prefix_key: Some("repo-64k-context".into()),
                    estimated_prompt_tokens: Some(65_536),
                    ..Default::default()
                },
                total_prompt_tokens: 65_536,
                cached_edge_tokens: 0,
                ctx_id: None,
                prompt_token_ids: Some(prompt_tokens.clone()),
                explicit_chunk_ids: None,
                link: Some(KdnLinkTelemetry {
                    link_bandwidth_mbps: 9_400.0,
                    link_rtt_ms: 1.0,
                    ..Default::default()
                }),
                prefill_http_body: None,
            })
            .await
            .unwrap();

        assert!(!outcome1.used_fallback);
        assert_eq!(outcome1.origin_replica_id.as_deref(), Some("origin-910b-1"));
        assert_eq!(outcome1.decode_lease.replica_id, "edge-mlx-1");
        assert_eq!(outcome1.decode_lease.role, BackendRole::EdgeDecode);
        assert_eq!(outcome1.transfer_policy, Some(TransferPolicy::ElideSwaTailLossless));
        assert_eq!(outcome1.swa_hint.as_ref().unwrap().swa_tail_tokens, 128);
        let rep1 = outcome1.push_report.as_ref().unwrap();
        assert_eq!(rep1.transferred_chunks, 2);
        assert_eq!(rep1.deduplicated_chunks, 0);
        assert!(rep1.total_wire_bytes > 0);
        assert!(edge_store.contains(&chunk_ids[0]));
        assert!(edge_store.contains(&chunk_ids[1]));
        drop(outcome1);

        // 5. Second identical request -> 100% probe_missing deduplication (0 wire bytes sent)!
        let outcome2 = kdn
            .orchestrate_prefill_and_lease(KdnOrchestrationRequest {
                route: KdnRouteRequest {
                    model_id: model_id.into(),
                    prefix_key: Some("repo-64k-context".into()),
                    estimated_prompt_tokens: Some(65_536),
                    ..Default::default()
                },
                total_prompt_tokens: 65_536,
                cached_edge_tokens: 0,
                ctx_id: None,
                prompt_token_ids: Some(prompt_tokens),
                explicit_chunk_ids: None,
                link: None,
                prefill_http_body: None,
            })
            .await
            .unwrap();
        assert!(!outcome2.used_fallback);
        let rep2 = outcome2.push_report.as_ref().unwrap();
        assert_eq!(rep2.transferred_chunks, 0);
        assert_eq!(rep2.deduplicated_chunks, 2);
        assert_eq!(rep2.total_wire_bytes, 0);
        drop(outcome2);

        // 6. Verify L3 KDN data-plane metrics & Prometheus `/metrics` rendering!
        let dp = kdn.data_plane_metrics();
        assert_eq!(dp.prefill_offloads_succeeded_total, 2);
        assert_eq!(dp.policy_elide_swa_tail_total, 2);
        assert_eq!(dp.swa_recompute_hints_total, 2);
        assert_eq!(dp.swa_recompute_tokens_total, 256);
        assert_eq!(dp.kdn_chunks_transferred_total, 2);
        assert_eq!(dp.kdn_chunks_deduplicated_total, 2);
        assert!(dp.kdn_wire_bytes_transferred_total > 0);
        assert!(dp.kdn_compression_bytes_saved_total > 0);
        assert!(dp.l15_hits_total >= 2);
        assert_eq!(dp.local_tiered_store.as_ref().unwrap().l15_objects, 2);

        // Build AppState and verify `GET /metrics` contains real L3 KDN Prometheus counters!
        let (inf_tx, _) = tokio::sync::mpsc::channel(1);
        let (tr_tx, _) = tokio::sync::mpsc::channel(1);
        let (pr_tx, _) = tokio::sync::broadcast::channel(1);
        let (dl_tx, _) = tokio::sync::mpsc::channel(1);
        let (dlp_tx, _) = tokio::sync::broadcast::channel(1);
        let state = crate::state::AppState {
            inference_tx: inf_tx,
            training_tx: tr_tx,
            progress_tx: pr_tx,
            cancel_flag: Default::default(),
            download_tx: dl_tx,
            download_progress_tx: dlp_tx,
            download_cancel_flags: Default::default(),
            server_config: Arc::new(crate::server_config::ServerConfig::default()),
            sglang_router: None,
            ascend_cluster: None,
            ascend_config: None,
            ascend_tts_backend: None,
            response_store: Arc::new(tokio::sync::RwLock::new(crate::types::ResponseStore::default())),
            responses_upstream: None,
            active_responses: Arc::new(AtomicUsize::new(0)),
            oasp_runtime: Arc::new(crate::handlers::oasp::OaspRuntime::default()),
            cluster: None,
            model_catalog: Arc::new(ModelCatalog::new()),
            kdn_router: Arc::clone(&kdn),
            topology_registry: Arc::new(crate::cluster::ClusterTopologyRegistry::default()),
            ops: Arc::new(crate::ops::OpsEngine::default()),
        };
        let snap = crate::ops::collect_telemetry_snapshot(&state).await;
        let prom = crate::ops::render_prometheus(&snap);
        assert!(prom.contains("ominix_kdn_wire_bytes_transferred_total"));
        assert!(prom.contains("ominix_kdn_compression_bytes_saved_total"));
        assert!(prom.contains("ominix_kdn_swa_recompute_hints_total 2"));
        assert!(prom.contains("ominix_kdn_tier_hits_total{tier=\"l15\"}"));
        assert!(prom.contains("ominix_kdn_transfer_policy_total{policy=\"elide_swa_tail_lossless\"} 2"));

        // 7. Safe fallback test: missing chunk ID triggers automatic fallback without failing the request!
        let missing_cid = lmkdn::ChunkId(lmkdn::sha256_bytes(b"definitely-missing-chunk"));
        let fallback_out = kdn
            .orchestrate_prefill_and_lease(KdnOrchestrationRequest {
                route: KdnRouteRequest {
                    model_id: model_id.into(),
                    estimated_prompt_tokens: Some(65_536),
                    ..Default::default()
                },
                total_prompt_tokens: 65_536,
                cached_edge_tokens: 0,
                ctx_id: None,
                prompt_token_ids: None,
                explicit_chunk_ids: Some(vec![missing_cid]),
                link: None,
                prefill_http_body: None,
            })
            .await
            .unwrap();
        assert!(fallback_out.used_fallback);
        assert_eq!(fallback_out.decode_lease.replica_id, "edge-mlx-1");
        assert_eq!(kdn.data_plane_metrics().prefill_fallbacks_colocated_total, 1);

        origin_tcp.shutdown();
        edge_tcp.shutdown();
        h_o.abort();
        h_e.abort();
    }

    #[test]
    fn sticky_prefix_affinity_and_least_loaded_overflow() {
        let replicas = vec![
            ReplicaRouteView {
                replica_id: "qwen4-ms004-1".into(),
                node_id: "ms004".into(),
                active_slots: 0,
                max_slots: 4,
                kv_warm_score: 0,
            },
            ReplicaRouteView {
                replica_id: "qwen4-ms003-2".into(),
                node_id: "ms003".into(),
                active_slots: 0,
                max_slots: 4,
                kv_warm_score: 0,
            },
        ];

        let sel1 = select_replica(&replicas, Some("system:You are a coder.\nuser:Fix bug"), None).unwrap();
        let sel2 = select_replica(&replicas, Some("system:You are a coder.\nuser:Fix bug"), None).unwrap();
        assert_eq!(sel1.replica_id, sel2.replica_id);
        assert!(sel1.affinity_hit);

        let mut dir_warm = replicas.clone();
        let other_idx = 1 - sel1.index;
        dir_warm[other_idx].kv_warm_score = 4096;
        let sel_dir = select_replica(&dir_warm, Some("system:You are a coder.\nuser:Fix bug"), None).unwrap();
        assert_eq!(sel_dir.replica_id, dir_warm[other_idx].replica_id);
        assert!(sel_dir.affinity_hit);

        let mut skewed = replicas.clone();
        skewed[sel1.index].active_slots = 4;
        let overflow = select_replica(&skewed, Some("system:You are a coder.\nuser:Fix bug"), None).unwrap();
        assert_ne!(overflow.replica_id, sel1.replica_id);
        assert!(!overflow.affinity_hit);

        let strict = select_replica_with_pin(
            &skewed,
            Some("system:You are a coder.\nuser:Fix bug"),
            Some(&sel1.replica_id),
            true,
        )
        .unwrap();
        assert_eq!(strict.replica_id, sel1.replica_id);
        assert!(strict.affinity_hit);
    }

    #[test]
    fn extracts_stable_prefix_key_across_multi_turn_chat() {
        let turn1 = json!({
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Refactor src/main.rs"}
            ]
        });
        let turn2 = json!({
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Refactor src/main.rs"},
                {"role": "assistant", "content": "Sure, here is the plan."},
                {"role": "user", "content": "Now implement step 2."}
            ]
        });
        assert_eq!(
            extract_prefix_key_from_chat(&turn1),
            extract_prefix_key_from_chat(&turn2)
        );
    }

    #[tokio::test]
    async fn milestone3_responses_and_oasp_http_kdn_export_import_and_safe_fallback() {
        use crate::backend::select_best_kdn_link;
        use crate::cluster::node_agent::{HardwareFingerprint, MemoryTelemetry, NodeJoinPayload};
        use crate::cluster::ClusterTopologyRegistry;
        use crate::handlers::oasp::{handle_oasp_frame, OaspRuntime, PrincipalContext};
        use tokio::sync::mpsc;

        #[derive(Clone)]
        struct KdnMockEngine {
            role: &'static str,
            profile: &'static str,
            model: &'static str,
            export_enabled: Arc<AtomicBool>,
            import_enabled: Arc<AtomicBool>,
            export_hits: Arc<AtomicUsize>,
            import_hits: Arc<AtomicUsize>,
            last_responses_ctx: Arc<tokio::sync::Mutex<Option<String>>>,
        }

        #[handler]
        async fn mk_health(depot: &mut Depot, res: &mut Response) {
            let st = depot.obtain::<KdnMockEngine>().unwrap();
            res.render(Json(json!({
                "status": "ok",
                "engine": if st.role == "origin_prefill" { "ominix-ascend-rust" } else { "deepseek-v41-mlx" },
                "arch": if st.role == "origin_prefill" { "ascend" } else { "mlx" },
                "oasp_native": true,
                "role": st.role,
                "kdn_profile_id": st.profile,
                "model": st.model,
                "max_model_len": 131072,
                "supports_responses_api": true,
                "supports_kv_directory": true
            })));
        }

        #[handler]
        async fn mk_models(depot: &mut Depot, res: &mut Response) {
            let st = depot.obtain::<KdnMockEngine>().unwrap();
            res.render(Json(json!({
                "object": "list",
                "data": [{
                    "id": st.model,
                    "object": "model",
                    "owned_by": "ominix",
                    "max_model_len": 131072,
                    "kdn_profile_id": st.profile
                }]
            })));
        }

        #[handler]
        async fn mk_kv_dir(res: &mut Response) {
            res.render(Json(json!({"epoch": 1, "count": 0, "entries": []})));
        }

        #[handler]
        async fn mk_kv_export(req: &mut Request, depot: &mut Depot, res: &mut Response) {
            let st = depot.obtain::<KdnMockEngine>().unwrap();
            if !st.export_enabled.load(Ordering::Acquire) {
                res.status_code(StatusCode::NOT_FOUND);
                res.render(Json(json!({"ok": false, "error": "kv/export disabled"})));
                return;
            }
            let body: Value = req.parse_json().await.unwrap_or_else(|_| json!({}));
            st.export_hits.fetch_add(1, Ordering::AcqRel);
            assert_eq!(
                body.get("policy").and_then(Value::as_str),
                Some("elide_swa_tail_lossless")
            );
            res.render(Json(json!({
                "ok": true,
                "exported_chunks": 2,
                "raw_bf16_bytes": 1_048_576u64,
                "wire_frame_bytes": 180_000u64,
                "bitplane_saved_bytes": 24_000u64,
                "chunks": [
                    {"chunk_id": "a".repeat(64), "frame_base64": "TE1LRE4wMDE="},
                    {"chunk_id": "b".repeat(64), "frame_base64": "TE1LRE4wMDE="}
                ],
                "swa_recompute_hint": {
                    "swa_tail_tokens": 128,
                    "total_prompt_tokens": 10000
                }
            })));
        }

        #[handler]
        async fn mk_kv_import(req: &mut Request, depot: &mut Depot, res: &mut Response) {
            let st = depot.obtain::<KdnMockEngine>().unwrap();
            if !st.import_enabled.load(Ordering::Acquire) {
                res.status_code(StatusCode::NOT_FOUND);
                res.render(Json(json!({"ok": false, "error": "kv/import disabled"})));
                return;
            }
            let body: Value = req.parse_json().await.unwrap_or_else(|_| json!({}));
            st.import_hits.fetch_add(1, Ordering::AcqRel);
            assert_eq!(body["chunks"].as_array().map(|a| a.len()), Some(2));
            res.render(Json(json!({
                "ok": true,
                "ctx_id": "kdn_ctx_hydrated_1",
                "hydrated_blocks": 2,
                "hydrated_chunks": 2,
                "deduplicated_chunks": 0,
                "swa_recompute_tokens": 128,
                "wire_bytes_imported": 180_000u64
            })));
        }

        #[handler]
        async fn mk_responses(req: &mut Request, depot: &mut Depot, res: &mut Response) {
            let st = depot.obtain::<KdnMockEngine>().unwrap();
            let body: Value = req.parse_json().await.unwrap_or_else(|_| json!({}));
            let ctx = body
                .get("x_ominix_kdn_ctx_id")
                .and_then(Value::as_str)
                .map(str::to_string);
            *st.last_responses_ctx.lock().await = ctx;

            let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
            if is_stream {
                res.headers_mut().insert(
                    salvo::http::header::CONTENT_TYPE,
                    "text/event-stream; charset=utf-8".parse().unwrap(),
                );
                let delta_ev = json!({
                    "type": "response.output_text.delta",
                    "delta": "edge-decoded-ok"
                });
                let done_ev = json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_kdn_stream_1",
                        "status": "completed",
                        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "edge-decoded-ok"}]}],
                        "usage": {"input_tokens": 10000, "output_tokens": 4, "total_tokens": 10004}
                    }
                });
                let sse = format!("data: {delta_ev}\n\ndata: {done_ev}\n\ndata: [DONE]\n\n");
                res.write_body(sse).ok();
            } else {
                res.render(Json(json!({
                    "id": "resp_kdn_json_1",
                    "object": "response",
                    "status": "completed",
                    "model": st.model,
                    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "edge-decoded-json"}]}],
                    "usage": {"input_tokens": 10000, "output_tokens": 4, "total_tokens": 10004}
                })));
            }
        }

        async fn spawn_kdn_mock(st: KdnMockEngine) -> (String, tokio::task::JoinHandle<()>) {
            let port = std::net::TcpListener::bind("127.0.0.1:0")
                .unwrap()
                .local_addr()
                .unwrap()
                .port();
            let router = Router::new()
                .hoop(affix_state::inject(st))
                .push(Router::with_path("health").get(mk_health))
                .push(Router::with_path("v1/models").get(mk_models))
                .push(Router::with_path("v1/oasp/kv/directory").get(mk_kv_dir))
                .push(Router::with_path("v1/oasp/kv/export").post(mk_kv_export))
                .push(Router::with_path("v1/oasp/kv/import").post(mk_kv_import))
                .push(Router::with_path("v1/responses").post(mk_responses));
            let acc = TcpListener::new(format!("127.0.0.1:{port}")).bind().await;
            let h = tokio::spawn(async move {
                Server::new(acc).serve(router).await;
            });
            tokio::time::sleep(Duration::from_millis(20)).await;
            (format!("http://127.0.0.1:{port}"), h)
        }

        let model_id = "DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp";
        let export_enabled = Arc::new(AtomicBool::new(true));
        let import_enabled = Arc::new(AtomicBool::new(true));
        let export_hits = Arc::new(AtomicUsize::new(0));
        let import_hits = Arc::new(AtomicUsize::new(0));
        let edge_last_ctx = Arc::new(tokio::sync::Mutex::new(None));

        let (origin_url, h_orig) = spawn_kdn_mock(KdnMockEngine {
            role: "origin_prefill",
            profile: "dsv41-mla-c2-v1",
            model: model_id,
            export_enabled: Arc::clone(&export_enabled),
            import_enabled: Arc::new(AtomicBool::new(true)),
            export_hits: Arc::clone(&export_hits),
            import_hits: Arc::new(AtomicUsize::new(0)),
            last_responses_ctx: Arc::new(tokio::sync::Mutex::new(None)),
        })
        .await;
        let (edge_url, h_edge) = spawn_kdn_mock(KdnMockEngine {
            role: "edge_decode",
            profile: "dsv41-mla-c2-v1",
            model: model_id,
            export_enabled: Arc::new(AtomicBool::new(true)),
            import_enabled: Arc::clone(&import_enabled),
            export_hits: Arc::new(AtomicUsize::new(0)),
            import_hits: Arc::clone(&import_hits),
            last_responses_ctx: Arc::clone(&edge_last_ctx),
        })
        .await;

        // 1. Populate TopologyRegistry with RoCE 910B Pod + MLX nodes so auto-derived KDN 10GbE link exists.
        let topo = Arc::new(ClusterTopologyRegistry::new(60_000));
        for (nid, arch, roles, fabric, bw) in [
            ("bms-910b-01", "ascend", vec!["origin_prefill"], Some("roce-dc1"), 200.0),
            ("bms-910b-02", "ascend", vec!["origin_prefill"], Some("roce-dc1"), 200.0),
            ("ms001", "mlx", vec!["edge_decode"], None, 80.0),
            ("ms002", "mlx", vec!["edge_decode"], None, 80.0),
        ] {
            topo.join_node(NodeJoinPayload {
                node_id: nid.into(),
                agent_url: format!("http://127.0.0.1:19999/{nid}"),
                worker_host: Some("127.0.0.1".into()),
                token: None,
                roles: roles.into_iter().map(str::to_string).collect(),
                dedicated_elastic: false,
                preference_penalty_gb: 0.0,
                port_range_start: 8010,
                port_range_end: 8050,
                soft_wired_gb: None,
                hard_wired_gb: None,
                hardware: HardwareFingerprint {
                    arch: arch.into(),
                    chip: arch.into(),
                    device_count: if arch == "ascend" { 8 } else { 1 },
                    total_mem_gb: 512.0,
                    hbm_per_device_gb: 64.0,
                    nvme_free_gb: 1000.0,
                    roce_fabric_id: fabric.map(str::to_string),
                    link_bandwidth_gbps: Some(bw),
                    supported_engines: vec![],
                },
                memory: MemoryTelemetry::default(),
                disk_models: vec![],
                workers: vec![],
            })
            .await
            .unwrap();
        }
        let topo_snap = topo.snapshot().await;
        let selected_kdn_link = select_best_kdn_link(&topo_snap.links).expect("kdn link selected");
        assert!((selected_kdn_link.link_bandwidth_mbps - 10_000.0).abs() < 1e-6);

        // 2. Register OriginPrefill + EdgeDecode backends (no TCP KDN addr -> exercises HTTP kv/export -> kv/import)
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let kdn = Arc::new(KdnRouter::new());
        kdn.register_backend(Arc::new(HttpOpenAiBackend::new(
            "origin-910b-1",
            "bms-910b-01",
            origin_url,
            None,
            vec![model_id.into()],
            false,
            BackendCapabilities::default(),
            client.clone(),
        )))
        .await;
        kdn.register_backend(Arc::new(HttpOpenAiBackend::new(
            "edge-mlx-1",
            "ms001",
            edge_url,
            None,
            vec![model_id.into()],
            false,
            BackendCapabilities::default(),
            client.clone(),
        )))
        .await;
        kdn.refresh_all_health_and_kv(None).await;

        let (inf_tx, _) = mpsc::channel(4);
        let (tr_tx, _) = mpsc::channel(1);
        let (pr_tx, _) = tokio::sync::broadcast::channel(1);
        let (dl_tx, _) = mpsc::channel(1);
        let (dlp_tx, _) = tokio::sync::broadcast::channel(1);
        let state = crate::state::AppState {
            inference_tx: inf_tx,
            training_tx: tr_tx,
            progress_tx: pr_tx,
            cancel_flag: Default::default(),
            download_tx: dl_tx,
            download_progress_tx: dlp_tx,
            download_cancel_flags: Default::default(),
            server_config: Arc::new(crate::server_config::ServerConfig::default()),
            sglang_router: None,
            ascend_cluster: None,
            ascend_config: None,
            ascend_tts_backend: None,
            response_store: Arc::new(RwLock::new(crate::types::ResponseStore::default())),
            responses_upstream: None,
            active_responses: Arc::new(AtomicUsize::new(0)),
            oasp_runtime: Arc::new(OaspRuntime::default()),
            cluster: None,
            model_catalog: Arc::new(ModelCatalog::new()),
            kdn_router: Arc::clone(&kdn),
            topology_registry: topo,
            ops: Arc::new(crate::ops::OpsEngine::default()),
        };

        // 3. Test live HTTP `POST /v1/responses` over full Salvo router
        let gw_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let gw_router = crate::router::build_router(state.clone());
        let gw_acc = TcpListener::new(format!("127.0.0.1:{gw_port}")).bind().await;
        let h_gw = tokio::spawn(async move {
            Server::new(gw_acc).serve(gw_router).await;
        });
        tokio::time::sleep(Duration::from_millis(25)).await;

        let long_prompt = "deepseek-v41-long-repo-context ".repeat(1_400); // ~43KB -> >10K est tokens
        let r1 = client
            .post(format!("http://127.0.0.1:{gw_port}/v1/responses"))
            .json(&json!({
                "model": model_id,
                "input": long_prompt,
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r1.status().as_u16(), 200);
        assert_eq!(
            r1.headers().get("x-ominix-replica-id").and_then(|v| v.to_str().ok()),
            Some("edge-mlx-1")
        );
        assert_eq!(
            r1.headers().get("x-ominix-kdn-origin").and_then(|v| v.to_str().ok()),
            Some("origin-910b-1")
        );
        assert_eq!(
            r1.headers().get("x-ominix-kdn-policy").and_then(|v| v.to_str().ok()),
            Some("ElideSwaTailLossless")
        );
        assert_eq!(
            r1.headers().get("x-ominix-kdn-swa-tail").and_then(|v| v.to_str().ok()),
            Some("128")
        );
        assert_eq!(
            r1.headers().get("x-ominix-kdn-ctx-id").and_then(|v| v.to_str().ok()),
            Some("kdn_ctx_hydrated_1")
        );
        let r1_body: Value = r1.json().await.unwrap();
        assert_eq!(r1_body["status"], "completed");
        assert_eq!(export_hits.load(Ordering::Acquire), 1);
        assert_eq!(import_hits.load(Ordering::Acquire), 1);
        assert_eq!(
            edge_last_ctx.lock().await.as_deref(),
            Some("kdn_ctx_hydrated_1")
        );

        // 4. Test OASP `task.submit` -> emits `task.kv_restoring` + hydrates Edge + `task.completed`!
        *edge_last_ctx.lock().await = None;
        let principal = PrincipalContext::for_principal("tenant:kdn-test", false, 255);
        let (oasp_tx, mut oasp_rx) = mpsc::unbounded_channel::<String>();
        let mut push_h = None;
        let submit_frame = json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "task.submit",
            "params": {
                "model": model_id,
                "modality": "llm",
                "delta": long_prompt
            }
        });
        handle_oasp_frame(&submit_frame.to_string(), &state, &principal, &oasp_tx, &mut push_h).await;

        let mut saw_kv_restoring = false;
        let mut saw_completed = false;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline && !saw_completed {
            if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(300), oasp_rx.recv()).await {
                let v: Value = serde_json::from_str(&raw).unwrap();
                if v.get("method").and_then(Value::as_str) == Some("task/event") {
                    let ev = &v["params"];
                    match ev["type"].as_str() {
                        Some("task.kv_restoring") => {
                            assert_eq!(ev["origin_replica_id"], "origin-910b-1");
                            assert_eq!(ev["edge_replica_id"], "edge-mlx-1");
                            assert_eq!(ev["transfer_policy"], "ElideSwaTailLossless");
                            assert_eq!(ev["swa_recompute_tokens"], 128);
                            assert_eq!(ev["hydrated_blocks"], 2);
                            assert_eq!(ev["imported_ctx_id"], "kdn_ctx_hydrated_1");
                            saw_kv_restoring = true;
                        }
                        Some("task.completed") => {
                            assert_eq!(ev["status"], "completed");
                            saw_completed = true;
                        }
                        _ => {}
                    }
                }
            }
        }
        assert!(saw_kv_restoring, "expected OASP task.kv_restoring event");
        assert!(saw_completed, "expected OASP task.completed event");
        assert_eq!(export_hits.load(Ordering::Acquire), 2);
        assert_eq!(import_hits.load(Ordering::Acquire), 2);
        assert_eq!(
            edge_last_ctx.lock().await.as_deref(),
            Some("kdn_ctx_hydrated_1")
        );

        let dp = kdn.data_plane_metrics();
        assert_eq!(dp.prefill_offloads_succeeded_total, 2);
        assert_eq!(dp.kdn_chunks_transferred_total, 4);
        assert_eq!(dp.kdn_wire_bytes_transferred_total, 360_000);
        assert!(dp.kdn_compression_bytes_saved_total > 0);

        // 5. Safe colocated fallback when Origin `/v1/oasp/kv/export` returns 404 (unavailable)
        export_enabled.store(false, Ordering::Release);
        let r_fb = client
            .post(format!("http://127.0.0.1:{gw_port}/v1/responses"))
            .json(&json!({
                "model": model_id,
                "input": long_prompt,
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_fb.status().as_u16(), 200);
        assert_eq!(
            r_fb.headers().get("x-ominix-replica-id").and_then(|v| v.to_str().ok()),
            Some("edge-mlx-1")
        );
        assert!(
            r_fb.headers().get("x-ominix-kdn-origin").is_none(),
            "fallback must not claim KDN origin offload succeeded"
        );
        assert_eq!(kdn.data_plane_metrics().prefill_fallbacks_colocated_total, 1);

        if let Some(h) = push_h {
            h.abort();
        }
        h_gw.abort();
        h_orig.abort();
        h_edge.abort();
    }
}

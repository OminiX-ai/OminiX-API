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

use crate::cluster::router::{fnv1a_64, select_replica_with_pin, ReplicaRouteView};

use super::capabilities::{
    ArchKind, BackendCapabilities, BackendRole, DiscoveredHealth, ParallelTopology,
};
use super::catalog::ModelCatalog;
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

/// Routing request inputs supplied by HTTP/WS/OASP entrypoints.
#[derive(Debug, Clone, Default)]
pub struct KdnRouteRequest {
    pub model_id: String,
    pub prefix_key: Option<String>,
    pub preferred_replica_id: Option<String>,
    pub strict_preferred: bool,
    pub estimated_prompt_tokens: Option<usize>,
    pub require_vision: bool,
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
    pub kv_entries: usize,
    pub kv_ram_entries: usize,
    pub kv_disk_entries: usize,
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

/// Unified health-aware KV-directory router across Ascend, MLX, and CUDA/SGLang.
pub struct KdnRouter {
    inner: RwLock<RouterInner>,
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
        }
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
                        rec.discovered_caps = caps.clone();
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

        // Prefill-as-a-Service role preference (PRD §1.3):
        // When there is NO warm KV hit on any replica and the cold prompt is long (>= 8K tokens),
        // prefer healthy `OriginPrefill` replicas if present.
        let any_kv_warm = views.iter().any(|v| v.kv_warm_score > 0);
        let mut offloaded_to_origin = false;
        if !any_kv_warm
            && req.preferred_replica_id.is_none()
            && req
                .estimated_prompt_tokens
                .is_some_and(|t| t >= PREFILL_OFFLOAD_COLD_TOKEN_THRESHOLD)
        {
            let origin_views: Vec<ReplicaRouteView> = views
                .iter()
                .filter(|v| inner.replicas[&v.replica_id].discovered_caps.role == BackendRole::OriginPrefill)
                .cloned()
                .collect();
            if !origin_views.is_empty() {
                views = origin_views;
                offloaded_to_origin = true;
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
        } else if selected.affinity_hit {
            inner.metrics.total_hrw_affinity_hits += 1;
        }
        if offloaded_to_origin {
            inner.metrics.total_origin_prefill_offloads += 1;
        }

        Ok(lease)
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
                    kv_entries: r.kv_dir.as_ref().map(|d| d.count).unwrap_or(0),
                    kv_ram_entries: r.kv_dir.as_ref().map(|d| d.ram_entries).unwrap_or(0),
                    kv_disk_entries: r.kv_dir.as_ref().map(|d| d.disk_entries).unwrap_or(0),
                    kv_epoch: r.kv_dir.as_ref().map(|d| d.epoch).unwrap_or(0),
                }
            })
            .collect();
        list.sort_by(|a, b| a.replica_id.cmp(&b.replica_id));
        (list, inner.metrics.clone())
    }

    pub async fn snapshot_json(&self) -> Value {
        let (replicas, metrics) = self.snapshots().await;
        json!({
            "replicas": replicas,
            "metrics": metrics,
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
}

//! Real `lmkdn` Prefill-as-a-Service Orchestrator (`KdnPrefillOrchestrator`).
//!
//! Coordinates wide-area / LAN Origin-Prefill -> Edge-Decode KV cache transfer using
//! canonical [`lmkdn`] primitives:
//! - [`lmkdn::PrefillTransferPlan::decide`] + [`lmkdn::TransferPolicy`] driven by live
//!   inter-node link bandwidth & RTT telemetry
//! - [`lmkdn::PrefixChainHasher`] content-addressed `ChunkId` chains
//! - [`lmkdn::TcpKvTransport`] (`LMKDN-TCP-V1`) framed streaming pull/push + `probe_missing` dedup
//! - [`lmkdn::TieredKvStore`] (`L1.5 Host RAM -> L2 Local NVMe -> L3 Origin Shield`)
//! - [`lmkdn::SwaRecomputeHint`] handoff for edge SWA-128 tail local recomputation
//! - Automatic safe fallback to colocated execution whenever KDN transfer is unavailable or fails.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use lmkdn::{
    ChunkId, KdnChunkFrame, KvObjectStore, KvProfile, KvTier, KvTransport, PipelinePushReport,
    PrefillOffloadDecision, PrefillTransferPlan, PrefixChainHasher, SwaRecomputeHint,
    TcpKvTransport, TcpTransportConfig, TieredKvStore, TieredStoreMetrics, TransferPolicy,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::cluster::InterNodeLink;

use super::kdn_router::{KdnRouteLease, KdnRouteRequest, KdnRouter};

/// Live network & compute characteristics feeding [`lmkdn::PrefillTransferPlan::decide`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KdnLinkTelemetry {
    /// Minimum cold (uncached) prompt tokens to consider Origin Prefill offload (default `8192`).
    pub min_cold_tokens_for_offload: usize,
    /// Measured effective Origin <-> Edge bandwidth in Mbps (e.g. `9400.0` for 10GbE LAN, `900.0` for 1G WAN).
    pub link_bandwidth_mbps: f64,
    /// Measured one-way RTT in milliseconds.
    pub link_rtt_ms: f64,
    /// Estimated Edge node local prefill speed (tokens/sec).
    pub edge_prefill_tok_per_s: f64,
    /// Estimated Origin node prefill speed (tokens/sec).
    pub origin_prefill_tok_per_s: f64,
}

impl Default for KdnLinkTelemetry {
    fn default() -> Self {
        Self {
            min_cold_tokens_for_offload: 8_192,
            link_bandwidth_mbps: 9_400.0, // 10GbE LAN default (ElideSwaTailLossless)
            link_rtt_ms: 1.0,
            edge_prefill_tok_per_s: 800.0,
            origin_prefill_tok_per_s: 6_041.0,
        }
    }
}

impl KdnLinkTelemetry {
    /// Construct link telemetry from a live [`InterNodeLink`] reported by the cluster topology registry.
    pub fn from_inter_node_link(link: &InterNodeLink) -> Self {
        let mut base = Self::default();
        if link.bandwidth_gbps > 0.0 && link.bandwidth_gbps.is_finite() {
            base.link_bandwidth_mbps = link.bandwidth_gbps * 1_000.0;
        }
        if link.rtt_ms >= 0.0 && link.rtt_ms.is_finite() {
            base.link_rtt_ms = link.rtt_ms;
        }
        base
    }

    pub fn to_prefill_transfer_plan(&self) -> PrefillTransferPlan {
        PrefillTransferPlan {
            min_cold_tokens_for_offload: self.min_cold_tokens_for_offload,
            link_bandwidth_mbps: self.link_bandwidth_mbps,
            link_rtt_ms: self.link_rtt_ms,
            edge_prefill_tok_per_s: self.edge_prefill_tok_per_s,
            origin_prefill_tok_per_s: self.origin_prefill_tok_per_s,
        }
    }
}

/// Real L3 KDN data-plane metrics exposed via `/v1/ops/telemetry` and Prometheus `/metrics`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KdnDataPlaneMetrics {
    // Planner decisions
    pub prefill_offload_decisions_total: u64,
    pub prefill_local_edge_decisions_total: u64,
    pub prefill_offloads_succeeded_total: u64,
    pub prefill_fallbacks_colocated_total: u64,

    // Selected TransferPolicy counts
    pub policy_full_lossless_total: u64,
    pub policy_elide_swa_tail_total: u64,
    pub policy_asymmetric_wan_total: u64,

    // SWA-128 tail recomputation handoff stats
    pub swa_recompute_hints_total: u64,
    pub swa_recompute_tokens_total: u64,

    // Wire transfer & compression savings
    pub kdn_chunks_transferred_total: u64,
    pub kdn_chunks_deduplicated_total: u64,
    pub kdn_wire_bytes_transferred_total: u64,
    pub kdn_raw_bytes_before_compression_total: u64,
    pub kdn_compression_bytes_saved_total: u64,

    // Multi-tier L1 / L1.5 / L2 / L3 hit/miss accounting
    pub l1_hits_total: u64,
    pub l15_hits_total: u64,
    pub l2_hits_total: u64,
    pub l3_hits_total: u64,
    pub kv_misses_total: u64,

    /// Optional live metrics from an attached in-process [`lmkdn::TieredKvStore`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_tiered_store: Option<TieredStoreMetrics>,
}

#[derive(Default)]
struct AtomicKdnMetrics {
    prefill_offload_decisions_total: AtomicU64,
    prefill_local_edge_decisions_total: AtomicU64,
    prefill_offloads_succeeded_total: AtomicU64,
    prefill_fallbacks_colocated_total: AtomicU64,
    policy_full_lossless_total: AtomicU64,
    policy_elide_swa_tail_total: AtomicU64,
    policy_asymmetric_wan_total: AtomicU64,
    swa_recompute_hints_total: AtomicU64,
    swa_recompute_tokens_total: AtomicU64,
    kdn_chunks_transferred_total: AtomicU64,
    kdn_chunks_deduplicated_total: AtomicU64,
    kdn_wire_bytes_transferred_total: AtomicU64,
    kdn_raw_bytes_before_compression_total: AtomicU64,
    kdn_compression_bytes_saved_total: AtomicU64,
    l1_hits_total: AtomicU64,
    l15_hits_total: AtomicU64,
    l2_hits_total: AtomicU64,
    l3_hits_total: AtomicU64,
    kv_misses_total: AtomicU64,
}

impl AtomicKdnMetrics {
    fn snapshot(&self, local_store: Option<&TieredKvStore>) -> KdnDataPlaneMetrics {
        let store_metrics = local_store.map(TieredKvStore::metrics);
        let extra_l15 = store_metrics.as_ref().map(|m| m.hits_l15).unwrap_or(0);
        let extra_l2 = store_metrics.as_ref().map(|m| m.hits_l2).unwrap_or(0);
        let extra_l3 = store_metrics.as_ref().map(|m| m.hits_l3).unwrap_or(0);
        let extra_miss = store_metrics.as_ref().map(|m| m.misses).unwrap_or(0);
        KdnDataPlaneMetrics {
            prefill_offload_decisions_total: self
                .prefill_offload_decisions_total
                .load(Ordering::Relaxed),
            prefill_local_edge_decisions_total: self
                .prefill_local_edge_decisions_total
                .load(Ordering::Relaxed),
            prefill_offloads_succeeded_total: self
                .prefill_offloads_succeeded_total
                .load(Ordering::Relaxed),
            prefill_fallbacks_colocated_total: self
                .prefill_fallbacks_colocated_total
                .load(Ordering::Relaxed),
            policy_full_lossless_total: self.policy_full_lossless_total.load(Ordering::Relaxed),
            policy_elide_swa_tail_total: self.policy_elide_swa_tail_total.load(Ordering::Relaxed),
            policy_asymmetric_wan_total: self.policy_asymmetric_wan_total.load(Ordering::Relaxed),
            swa_recompute_hints_total: self.swa_recompute_hints_total.load(Ordering::Relaxed),
            swa_recompute_tokens_total: self.swa_recompute_tokens_total.load(Ordering::Relaxed),
            kdn_chunks_transferred_total: self
                .kdn_chunks_transferred_total
                .load(Ordering::Relaxed),
            kdn_chunks_deduplicated_total: self
                .kdn_chunks_deduplicated_total
                .load(Ordering::Relaxed),
            kdn_wire_bytes_transferred_total: self
                .kdn_wire_bytes_transferred_total
                .load(Ordering::Relaxed),
            kdn_raw_bytes_before_compression_total: self
                .kdn_raw_bytes_before_compression_total
                .load(Ordering::Relaxed),
            kdn_compression_bytes_saved_total: self
                .kdn_compression_bytes_saved_total
                .load(Ordering::Relaxed),
            l1_hits_total: self.l1_hits_total.load(Ordering::Relaxed),
            l15_hits_total: self.l15_hits_total.load(Ordering::Relaxed) + extra_l15,
            l2_hits_total: self.l2_hits_total.load(Ordering::Relaxed) + extra_l2,
            l3_hits_total: self.l3_hits_total.load(Ordering::Relaxed) + extra_l3,
            kv_misses_total: self.kv_misses_total.load(Ordering::Relaxed) + extra_miss,
            local_tiered_store: store_metrics,
        }
    }
}

/// Resolve the appropriate [`lmkdn::KvProfile`] for a model family.
pub fn resolve_kv_profile(model_id: &str, kdn_profile_id: Option<&str>) -> KvProfile {
    let hint = kdn_profile_id.unwrap_or(model_id).to_ascii_lowercase();
    if hint.contains("deepseek") || hint.contains("dsv41") || hint.contains("mla") {
        KvProfile::deepseek_v41_mla_c2()
    } else if hint.contains("qwen") {
        KvProfile::dense_gqa_bf16(
            kdn_profile_id.unwrap_or("qwen-gqa-bf16-v1"),
            40,
            8,
            128,
            256,
        )
    } else if hint.contains("mistral") {
        KvProfile::dense_gqa_bf16(
            kdn_profile_id.unwrap_or("mistral-gqa-bf16-v1"),
            32,
            8,
            128,
            256,
        )
    } else {
        KvProfile::deepseek_v41_mla_c2()
    }
}

/// Request describing a Prefill-as-a-Service routing + KV transfer orchestration.
#[derive(Debug, Clone)]
pub struct KdnOrchestrationRequest {
    pub route: KdnRouteRequest,
    /// Total prompt token length (used by [`lmkdn::PrefillTransferPlan::decide`]).
    pub total_prompt_tokens: usize,
    /// Number of prefix tokens already known to be warm on the target edge replica.
    pub cached_edge_tokens: usize,
    /// Optional explicit prompt token IDs for exact [`lmkdn::PrefixChainHasher`] `ChunkId` derivation.
    pub prompt_token_ids: Option<Vec<i32>>,
    /// Optional explicit `ChunkId`s to transfer from Origin -> Edge (overrides token hashing).
    pub explicit_chunk_ids: Option<Vec<ChunkId>>,
    /// Optional live link telemetry override (defaults to topology link or 10GbE LAN profile).
    pub link: Option<KdnLinkTelemetry>,
    /// Optional raw request body used for HTTP Origin prefill warm-up when Origin has no TCP KDN port.
    pub prefill_http_body: Option<Vec<u8>>,
}

/// Outcome returned by [`KdnPrefillOrchestrator::orchestrate_prefill_to_edge`].
pub struct KdnOrchestrationOutcome {
    pub decision: PrefillOffloadDecision,
    pub decode_lease: KdnRouteLease,
    pub origin_replica_id: Option<String>,
    pub transfer_policy: Option<TransferPolicy>,
    pub swa_hint: Option<SwaRecomputeHint>,
    pub push_report: Option<PipelinePushReport>,
    pub used_fallback: bool,
    pub fallback_reason: Option<String>,
}

/// Coordinates real `LMKDN` Prefill-as-a-Service decisions, `LMKDN-TCP-V1` chunk transfers,
/// multi-tier KV hit/miss accounting, and safe automatic fallback to colocated execution.
pub struct KdnPrefillOrchestrator {
    transport: Arc<TcpKvTransport>,
    local_store: std::sync::RwLock<Option<Arc<TieredKvStore>>>,
    metrics: Arc<AtomicKdnMetrics>,
}

impl Default for KdnPrefillOrchestrator {
    fn default() -> Self {
        Self::new()
    }
}

impl KdnPrefillOrchestrator {
    pub fn new() -> Self {
        Self::with_config(TcpTransportConfig::default())
    }

    pub fn with_config(cfg: TcpTransportConfig) -> Self {
        Self {
            transport: Arc::new(TcpKvTransport::new(cfg)),
            local_store: std::sync::RwLock::new(None),
            metrics: Arc::new(AtomicKdnMetrics::default()),
        }
    }

    pub fn transport(&self) -> Arc<TcpKvTransport> {
        Arc::clone(&self.transport)
    }

    /// Attach a local gateway/node [`lmkdn::TieredKvStore`] (L1.5 RAM -> L2 NVMe -> L3 Shield).
    pub fn attach_tiered_store(&self, store: Arc<TieredKvStore>) {
        if let Ok(mut g) = self.local_store.write() {
            *g = Some(store);
        }
    }

    pub fn tiered_store(&self) -> Option<Arc<TieredKvStore>> {
        self.local_store.read().ok().and_then(|g| g.clone())
    }

    /// Register an `LMKDN-TCP-V1` peer node address (`node_id -> SocketAddr`).
    pub fn register_peer(&self, node_id: impl Into<String>, addr: SocketAddr) {
        self.transport.register_peer(node_id, addr);
    }

    /// Remove an `LMKDN-TCP-V1` peer node mapping.
    pub fn unregister_peer(&self, node_id: &str) {
        self.transport.unregister_peer(node_id);
    }

    /// Record a live tier hit observed from `/v1/oasp/kv/directory` routing.
    pub fn record_directory_hit(&self, tier: &str) {
        let low = tier.to_ascii_lowercase();
        if low == "l1" || low.contains("hbm") || low.contains("device") {
            self.metrics.l1_hits_total.fetch_add(1, Ordering::Relaxed);
        } else if low.contains("l15") || low.contains("l1.5") || low.contains("ram") {
            self.metrics.l15_hits_total.fetch_add(1, Ordering::Relaxed);
        } else if low.contains("l3") || low.contains("s3") || low.contains("object") {
            self.metrics.l3_hits_total.fetch_add(1, Ordering::Relaxed);
        } else {
            self.metrics.l2_hits_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_kv_miss(&self) {
        self.metrics.kv_misses_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Evaluate [`lmkdn::PrefillTransferPlan::decide`] using live link telemetry and model [`KvProfile`].
    pub fn evaluate_plan(
        &self,
        model_id: &str,
        kdn_profile_id: Option<&str>,
        total_prompt_tokens: usize,
        cached_edge_tokens: usize,
        link: &KdnLinkTelemetry,
    ) -> (KvProfile, PrefillOffloadDecision) {
        let profile = resolve_kv_profile(model_id, kdn_profile_id);
        let plan = link.to_prefill_transfer_plan();
        let decision = plan.decide(&profile, total_prompt_tokens, cached_edge_tokens);
        (profile, decision)
    }

    /// Snapshot all L3 KDN data-plane + tiered-store metrics for `/v1/ops/telemetry` and `/metrics`.
    pub fn metrics_snapshot(&self) -> KdnDataPlaneMetrics {
        let store = self.tiered_store();
        self.metrics.snapshot(store.as_deref())
    }

    /// Execute full Prefill-as-a-Service orchestration:
    /// 1. Run `lmkdn::PrefillTransferPlan::decide(...)` with live link bandwidth/RTT.
    /// 2. If `OriginPrefillToEdge` is chosen and both an `OriginPrefill` and an `EdgeDecode`
    ///    replica exist for the model:
    ///    - Transfer missing `LMKDN001` chunks over `lmkdn::TcpKvTransport` (from Origin TCP KDN
    ///      endpoint or local `TieredKvStore` -> Edge TCP KDN endpoint, with `SwaRecomputeHint`),
    ///      OR perform HTTP Origin prefill warm-up if Origin has no TCP KDN endpoint.
    ///    - Record L1/L1.5/L2/L3 hits, wire bytes, compression savings, and `SwaRecomputeHint` metrics.
    ///    - Hand off to the selected `EdgeDecode` replica lease.
    /// 3. If KDN transfer fails or peers are unreachable, automatically fall back to a healthy
    ///    colocated/edge replica lease so user requests never fail due to KDN transport issues.
    pub async fn orchestrate_prefill_to_edge(
        &self,
        router: &KdnRouter,
        req: KdnOrchestrationRequest,
    ) -> Result<KdnOrchestrationOutcome, super::traits::BackendError> {
        let link = req.link.clone().unwrap_or_default();
        let (profile, decision) = self.evaluate_plan(
            &req.route.model_id,
            None,
            req.total_prompt_tokens,
            req.cached_edge_tokens,
            &link,
        );

        match decision.clone() {
            PrefillOffloadDecision::LocalEdge { .. } => {
                self.metrics
                    .prefill_local_edge_decisions_total
                    .fetch_add(1, Ordering::Relaxed);
                let lease = router.select_and_lease(&req.route).await?;
                return Ok(KdnOrchestrationOutcome {
                    decision,
                    decode_lease: lease,
                    origin_replica_id: None,
                    transfer_policy: None,
                    swa_hint: None,
                    push_report: None,
                    used_fallback: false,
                    fallback_reason: None,
                });
            }
            PrefillOffloadDecision::OriginPrefillToEdge {
                policy,
                swa_hint,
                ..
            } => {
                self.metrics
                    .prefill_offload_decisions_total
                    .fetch_add(1, Ordering::Relaxed);
                match policy {
                    TransferPolicy::FullLossless => {
                        self.metrics
                            .policy_full_lossless_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    TransferPolicy::ElideSwaTailLossless => {
                        self.metrics
                            .policy_elide_swa_tail_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    TransferPolicy::AsymmetricWan => {
                        self.metrics
                            .policy_asymmetric_wan_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                if let Some(ref hint) = swa_hint {
                    self.metrics
                        .swa_recompute_hints_total
                        .fetch_add(1, Ordering::Relaxed);
                    self.metrics
                        .swa_recompute_tokens_total
                        .fetch_add(hint.swa_tail_tokens as u64, Ordering::Relaxed);
                }

                // Locate a healthy OriginPrefill replica and a healthy EdgeDecode replica.
                let origin_opt = router
                    .select_origin_prefill_lease(&req.route)
                    .await
                    .ok();
                let edge_opt = router.select_edge_decode_lease(&req.route).await.ok();

                let (Some(origin_lease), Some(edge_lease)) = (origin_opt, edge_opt) else {
                    // Single-role topology: fall back gracefully to standard KdnRouter selection.
                    self.metrics
                        .prefill_fallbacks_colocated_total
                        .fetch_add(1, Ordering::Relaxed);
                    let lease = router.select_and_lease(&req.route).await?;
                    return Ok(KdnOrchestrationOutcome {
                        decision,
                        decode_lease: lease,
                        origin_replica_id: None,
                        transfer_policy: Some(policy),
                        swa_hint,
                        push_report: None,
                        used_fallback: true,
                        fallback_reason: Some(
                            "origin_prefill or edge_decode replica pair not both present; using colocated execution".into(),
                        ),
                    });
                };

                let origin_rid = origin_lease.replica_id.clone();
                let origin_node = origin_lease.node_id.clone();
                let edge_node = edge_lease.node_id.clone();

                // Register any discovered KDN TCP addresses from BackendCapabilities.
                if let Some(ref addr_str) = origin_lease.capabilities.kdn_tcp_addr {
                    if let Ok(sock) = addr_str.parse::<SocketAddr>() {
                        self.register_peer(origin_node.clone(), sock);
                    }
                }
                if let Some(ref addr_str) = edge_lease.capabilities.kdn_tcp_addr {
                    if let Ok(sock) = addr_str.parse::<SocketAddr>() {
                        self.register_peer(edge_node.clone(), sock);
                    }
                }

                // Derive content-addressed ChunkIds using real `lmkdn::PrefixChainHasher`.
                let chunk_ids = self.resolve_chunk_ids(&profile, &req);
                let cold_tokens = req
                    .total_prompt_tokens
                    .saturating_sub(req.cached_edge_tokens);
                let raw_bf16_estimate =
                    profile.estimate_wire_bytes(cold_tokens, TransferPolicy::FullLossless) as u64;

                let origin_has_tcp = origin_lease.capabilities.kdn_tcp_addr.is_some();
                let edge_has_tcp = edge_lease.capabilities.kdn_tcp_addr.is_some();

                if edge_has_tcp && !chunk_ids.is_empty() {
                    let transport = Arc::clone(&self.transport);
                    let local_store = self.tiered_store();
                    let metrics = Arc::clone(&self.metrics);
                    let origin_node_c = origin_node.clone();
                    let edge_node_c = edge_node.clone();
                    let swa_hint_c = swa_hint.clone();
                    let chunk_ids_c = chunk_ids.clone();

                    let transfer_res: lmkdn::Result<PipelinePushReport> =
                        tokio::task::spawn_blocking(move || {
                            transport.push_chunked_prefill(
                                &edge_node_c,
                                &chunk_ids_c,
                                true,
                                swa_hint_c,
                                |_idx, cid| {
                                    // 1. Check local gateway TieredKvStore first (L1.5 -> L2 -> L3)
                                    if let Some(ref store) = local_store {
                                        if let Ok(Some(tier)) = store.locate(&cid) {
                                            if let Ok(Some(frame)) = store.get(&cid) {
                                                // TieredKvStore tracks its own L1.5/L2/L3 hits;
                                                // only record L1 separately if ever returned.
                                                if tier == KvTier::L1Device {
                                                    metrics
                                                        .l1_hits_total
                                                        .fetch_add(1, Ordering::Relaxed);
                                                }
                                                return Ok(frame);
                                            }
                                        }
                                    }
                                    // 2. Pull sealed LMKDN001 chunk from OriginPrefill TCP server
                                    if origin_has_tcp {
                                        if let Some(frame) =
                                            transport.pull_chunk(&origin_node_c, &cid)?
                                        {
                                            metrics
                                                .l15_hits_total
                                                .fetch_add(1, Ordering::Relaxed);
                                            // Opportunistically cache into local gateway TieredKvStore
                                            if let Some(ref store) = local_store {
                                                let _ = store.put(&frame);
                                            }
                                            return Ok(frame);
                                        }
                                    }
                                    metrics.kv_misses_total.fetch_add(1, Ordering::Relaxed);
                                    Err(lmkdn::KdnError::NotFound(format!(
                                        "origin '{origin_node_c}' missing chunk {}",
                                        cid.short_hex()
                                    )))
                                },
                            )
                        })
                        .await
                        .map_err(|e| lmkdn::KdnError::Transport(format!("kdn worker join error: {e}")))
                        .and_then(|inner| inner);

                    match transfer_res {
                        Ok(report) => {
                            let wire_bytes = report.total_wire_bytes as u64;
                            self.metrics
                                .prefill_offloads_succeeded_total
                                .fetch_add(1, Ordering::Relaxed);
                            self.metrics
                                .kdn_chunks_transferred_total
                                .fetch_add(report.transferred_chunks as u64, Ordering::Relaxed);
                            self.metrics
                                .kdn_chunks_deduplicated_total
                                .fetch_add(report.deduplicated_chunks as u64, Ordering::Relaxed);
                            self.metrics
                                .kdn_wire_bytes_transferred_total
                                .fetch_add(wire_bytes, Ordering::Relaxed);
                            if report.transferred_chunks > 0 {
                                let raw_ref = raw_bf16_estimate.max(wire_bytes);
                                self.metrics
                                    .kdn_raw_bytes_before_compression_total
                                    .fetch_add(raw_ref, Ordering::Relaxed);
                                self.metrics
                                    .kdn_compression_bytes_saved_total
                                    .fetch_add(raw_ref.saturating_sub(wire_bytes), Ordering::Relaxed);
                            } else if report.deduplicated_chunks > 0 {
                                // 100% deduplicated on Edge -> L1.5/L2 hit on Edge, 0 wire bytes!
                                self.metrics
                                    .l15_hits_total
                                    .fetch_add(report.deduplicated_chunks as u64, Ordering::Relaxed);
                            }
                            drop(origin_lease);
                            return Ok(KdnOrchestrationOutcome {
                                decision,
                                decode_lease: edge_lease,
                                origin_replica_id: Some(origin_rid),
                                transfer_policy: Some(policy),
                                swa_hint,
                                push_report: Some(report),
                                used_fallback: false,
                                fallback_reason: None,
                            });
                        }
                        Err(err) => {
                            tracing::warn!(
                                origin = %origin_rid,
                                edge = %edge_lease.replica_id,
                                error = %err,
                                "LMKDN TCP KV transfer failed; falling back safely to colocated/edge execution"
                            );
                            self.metrics
                                .prefill_fallbacks_colocated_total
                                .fetch_add(1, Ordering::Relaxed);
                            drop(origin_lease);
                            return Ok(KdnOrchestrationOutcome {
                                decision,
                                decode_lease: edge_lease,
                                origin_replica_id: Some(origin_rid),
                                transfer_policy: Some(policy),
                                swa_hint,
                                push_report: None,
                                used_fallback: true,
                                fallback_reason: Some(err.to_string()),
                            });
                        }
                    }
                }

                // HTTP-only Origin warm-up path (no TCP KDN socket configured on Edge yet):
                // Send a lightweight 1-token prefill warm-up to Origin if body supplied, then hand off to Edge.
                if let Some(raw_body) = req.prefill_http_body {
                    let warm_body = prepare_prefill_warmup_body(&raw_body);
                    match origin_lease
                        .backend
                        .chat_completions(warm_body, Some("application/json".into()))
                        .await
                    {
                        Ok(_) => {
                            self.metrics
                                .prefill_offloads_succeeded_total
                                .fetch_add(1, Ordering::Relaxed);
                            drop(origin_lease);
                            return Ok(KdnOrchestrationOutcome {
                                decision,
                                decode_lease: edge_lease,
                                origin_replica_id: Some(origin_rid),
                                transfer_policy: Some(policy),
                                swa_hint,
                                push_report: None,
                                used_fallback: false,
                                fallback_reason: None,
                            });
                        }
                        Err(err) => {
                            self.metrics
                                .prefill_fallbacks_colocated_total
                                .fetch_add(1, Ordering::Relaxed);
                            drop(origin_lease);
                            return Ok(KdnOrchestrationOutcome {
                                decision,
                                decode_lease: edge_lease,
                                origin_replica_id: Some(origin_rid),
                                transfer_policy: Some(policy),
                                swa_hint,
                                push_report: None,
                                used_fallback: true,
                                fallback_reason: Some(err.message),
                            });
                        }
                    }
                }

                // No TCP KDN endpoint and no HTTP prefill body: hand off cleanly to Origin directly.
                self.metrics
                    .prefill_fallbacks_colocated_total
                    .fetch_add(1, Ordering::Relaxed);
                drop(edge_lease);
                Ok(KdnOrchestrationOutcome {
                    decision,
                    decode_lease: origin_lease,
                    origin_replica_id: Some(origin_rid),
                    transfer_policy: Some(policy),
                    swa_hint,
                    push_report: None,
                    used_fallback: true,
                    fallback_reason: Some(
                        "no LMKDN TCP endpoint configured on edge; running colocated on origin".into(),
                    ),
                })
            }
        }
    }

    fn resolve_chunk_ids(&self, profile: &KvProfile, req: &KdnOrchestrationRequest) -> Vec<ChunkId> {
        if let Some(ref explicit) = req.explicit_chunk_ids {
            return explicit.clone();
        }
        let Ok(hasher) = PrefixChainHasher::new(
            &req.route.model_id,
            &profile.profile_id,
            profile.block_tokens,
        ) else {
            return Vec::new();
        };
        if let Some(ref toks) = req.prompt_token_ids {
            let blocks = hasher.hash_all_full_blocks(toks);
            if !blocks.is_empty() {
                return blocks;
            }
            if !toks.is_empty() {
                return vec![hasher.hash_exact_prefix(toks)];
            }
        }
        if let Some(ref key) = req.route.prefix_key {
            if !key.is_empty() {
                let pseudo_tokens: Vec<i32> = key.as_bytes().iter().map(|&b| b as i32).collect();
                return vec![hasher.hash_exact_prefix(&pseudo_tokens)];
            }
        }
        Vec::new()
    }
}

fn prepare_prefill_warmup_body(raw_body: &[u8]) -> Vec<u8> {
    if let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(raw_body) {
        if let Some(obj) = v.as_object_mut() {
            obj.insert("stream".into(), json!(false));
            obj.insert("max_tokens".into(), json!(1));
            obj.insert("x_ominix_prefill_only".into(), json!(true));
        }
        serde_json::to_vec(&v).unwrap_or_else(|_| raw_body.to_vec())
    } else {
        raw_body.to_vec()
    }
}

/// Helper to build a synthetic verified `LMKDN001` chunk frame (used in tests & benchmarks).
#[cfg(test)]
pub(crate) fn build_test_dsv41_frame(chunk_id: ChunkId, model_id: &str) -> KdnChunkFrame {
    use lmkdn::{
        codec::{f32_to_bf16, quantize_nvfp4_gs16_bf16},
        pack_indexer_int2, pack_nvfp4_gs16, KvTensorRole, WireDType,
    };

    let raw_long: Vec<u16> = (0..128 * 512)
        .map(|i| f32_to_bf16(((i % 137) as f32 - 68.0) * 0.03))
        .collect();
    let long_grid = quantize_nvfp4_gs16_bf16(&raw_long).unwrap();
    let long_wire = pack_nvfp4_gs16(&long_grid).unwrap();

    let idx_raw: Vec<u16> = (0..128 * 128)
        .map(|i| f32_to_bf16(((i % 61) as f32 - 30.0) * 0.05))
        .collect();
    let idx_wire = pack_indexer_int2(&idx_raw).unwrap();

    let mut frame = KdnChunkFrame::new(
        chunk_id,
        model_id,
        "dsv41-mla-c2-v1",
        0,
        256,
        true,
    );
    frame.push_tensor(
        KvTensorRole::LongKv,
        2,
        vec![128, 512],
        WireDType::NvFp4Gs16,
        &long_wire,
    );
    frame.push_tensor(
        KvTensorRole::IndexerKey,
        2,
        vec![128, 128],
        WireDType::Int2Asymmetric,
        &idx_wire,
    );
    frame
}

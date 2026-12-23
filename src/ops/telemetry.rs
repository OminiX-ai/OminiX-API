//! 4-Layer Telemetry Engine (PRD §1.5), Prometheus `/metrics` exposition,
//! and real-time anomaly detection feeding `OpsEngine` & `OpsLoop`.

use std::sync::atomic::Ordering;

use serde::{Deserialize, Serialize};

use crate::backend::{KdnDataPlaneMetrics, KdnReplicaSnapshot, KdnRouterMetrics};
use crate::cluster::{ClusterPod, InterNodeLink, NodeLifecycleState};
use crate::handlers::oasp::{OaspRuntimeStats, OaspTraceSummary};
use crate::state::AppState;

use super::{now_ms, IncidentSeverity, OPS_API_VERSION};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHardwareTelemetry {
    pub node_id: String,
    pub state: NodeLifecycleState,
    pub arch: String,
    pub chip: String,
    pub device_count: usize,
    pub total_mem_gb: f64,
    pub wired_gb: f64,
    pub free_reclaimable_gb: f64,
    pub gpu_util_pct: f32,
    pub workers_count: usize,
    pub disk_models_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L1HardwareLayer {
    pub nodes: Vec<NodeHardwareTelemetry>,
    pub pods: Vec<ClusterPod>,
    pub links: Vec<InterNodeLink>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L2InferenceLayer {
    pub kdn_replicas: Vec<KdnReplicaSnapshot>,
    pub cluster_total_loads: u64,
    pub cluster_total_evictions: u64,
    pub cluster_total_scale_outs: u64,
    pub cluster_contention_deferrals: u64,
    pub cluster_wired_cap_rejections: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L3KdnLayer {
    pub total_kv_entries: usize,
    pub total_ram_entries: usize,
    pub total_disk_entries: usize,
    pub total_l3_entries: usize,
    pub router_metrics: KdnRouterMetrics,
    pub data_plane: KdnDataPlaneMetrics,
    pub cluster_prefix_affinity_hits: u64,
    pub cluster_requests_routed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L4AgentLayer {
    pub active_responses: usize,
    pub stored_responses: usize,
    pub oasp: OaspRuntimeStats,
    /// Real live OASP session/task/context traces (empty `[]` when no OASP sessions have run yet).
    pub traces: Vec<OaspTraceSummary>,
}

/// Complete 4-layer observability snapshot served by `GET /v1/ops/telemetry` and WS stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub api_version: String,
    pub ts_ms: u64,
    pub cluster_epoch: u64,
    pub l1_hardware: L1HardwareLayer,
    pub l2_inference: L2InferenceLayer,
    pub l3_kdn: L3KdnLayer,
    pub l4_agent: L4AgentLayer,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedAnomaly {
    pub kind: String,
    pub severity: IncidentSeverity,
    pub target: String,
    pub summary: String,
}

/// Collect a consistent 4-layer telemetry snapshot from live `AppState`.
pub async fn collect_telemetry_snapshot(state: &AppState) -> TelemetrySnapshot {
    let topo = state.topology_registry.snapshot().await;
    let nodes: Vec<NodeHardwareTelemetry> = topo
        .nodes
        .iter()
        .map(|n| NodeHardwareTelemetry {
            node_id: n.node_id.clone(),
            state: n.state,
            arch: n.hardware.arch.clone(),
            chip: n.hardware.chip.clone(),
            device_count: n.hardware.device_count,
            total_mem_gb: n.memory.total_gb.max(n.hardware.total_mem_gb),
            wired_gb: n.memory.wired_gb,
            free_reclaimable_gb: n.memory.free_reclaimable_gb,
            gpu_util_pct: n.gpu_util_pct,
            workers_count: n.workers.len(),
            disk_models_count: n.disk_models.len(),
        })
        .collect();

    let (kdn_replicas, router_metrics) = state.kdn_router.snapshots().await;
    let data_plane = state.kdn_router.data_plane_metrics();
    let total_kv_entries: usize = kdn_replicas.iter().map(|r| r.kv_entries).sum();
    let total_ram_entries: usize = kdn_replicas.iter().map(|r| r.kv_ram_entries).sum();
    let total_disk_entries: usize = kdn_replicas.iter().map(|r| r.kv_disk_entries).sum();
    let total_l3_entries: usize = kdn_replicas.iter().map(|r| r.kv_l3_entries).sum();

    let cluster_metrics = match state.cluster.as_ref() {
        Some(c) => c.metrics_snapshot().await,
        None => Default::default(),
    };

    let active_responses = state.active_responses.load(Ordering::Relaxed);
    let stored_responses = state.response_store.read().await.len();
    let oasp = state.oasp_runtime.stats_snapshot().await;
    let traces = state.oasp_runtime.recent_traces(50).await;

    TelemetrySnapshot {
        api_version: OPS_API_VERSION.to_string(),
        ts_ms: now_ms(),
        cluster_epoch: topo.cluster_epoch,
        l1_hardware: L1HardwareLayer {
            nodes,
            pods: topo.pods,
            links: topo.links,
        },
        l2_inference: L2InferenceLayer {
            kdn_replicas,
            cluster_total_loads: cluster_metrics.total_loads,
            cluster_total_evictions: cluster_metrics.total_evictions,
            cluster_total_scale_outs: cluster_metrics.total_scale_outs,
            cluster_contention_deferrals: cluster_metrics.total_contention_deferrals,
            cluster_wired_cap_rejections: cluster_metrics.total_wired_cap_rejections,
        },
        l3_kdn: L3KdnLayer {
            total_kv_entries,
            total_ram_entries,
            total_disk_entries,
            total_l3_entries,
            router_metrics,
            data_plane,
            cluster_prefix_affinity_hits: cluster_metrics.total_prefix_affinity_hits,
            cluster_requests_routed: cluster_metrics.total_requests_routed,
        },
        l4_agent: L4AgentLayer {
            active_responses,
            stored_responses,
            oasp,
            traces,
        },
    }
}

/// Evaluate live telemetry against operational guardrails to surface actionable anomalies.
pub fn detect_anomalies(snap: &TelemetrySnapshot, wired_warn_gb: f64) -> Vec<DetectedAnomaly> {
    let mut anomalies = Vec::new();

    for n in &snap.l1_hardware.nodes {
        if n.state == NodeLifecycleState::Offline {
            anomalies.push(DetectedAnomaly {
                kind: "node_offline".into(),
                severity: IncidentSeverity::Critical,
                target: n.node_id.clone(),
                summary: format!("Node '{}' heartbeat expired (state=offline)", n.node_id),
            });
        }
        if n.wired_gb >= wired_warn_gb {
            let sev = if n.wired_gb >= wired_warn_gb + 15.0 {
                IncidentSeverity::Critical
            } else {
                IncidentSeverity::Warning
            };
            anomalies.push(DetectedAnomaly {
                kind: "wired_memory_pressure".into(),
                severity: sev,
                target: n.node_id.clone(),
                summary: format!(
                    "Node '{}' wired memory {:.1} GiB exceeds threshold {:.1} GiB (free reclaimable {:.1} GiB)",
                    n.node_id, n.wired_gb, wired_warn_gb, n.free_reclaimable_gb
                ),
            });
        }
    }

    for r in &snap.l2_inference.kdn_replicas {
        if !r.healthy {
            anomalies.push(DetectedAnomaly {
                kind: "replica_unhealthy".into(),
                severity: IncidentSeverity::Critical,
                target: r.replica_id.clone(),
                summary: format!(
                    "Replica '{}' on node '{}' is unhealthy (consecutive_failures={})",
                    r.replica_id, r.node_id, r.consecutive_failures
                ),
            });
        } else if r.active_slots >= r.max_slots && r.waiting_count > 0 {
            anomalies.push(DetectedAnomaly {
                kind: "slot_saturation".into(),
                severity: IncidentSeverity::Warning,
                target: r.replica_id.clone(),
                summary: format!(
                    "Replica '{}' saturated ({}/{} slots, {} waiting)",
                    r.replica_id, r.active_slots, r.max_slots, r.waiting_count
                ),
            });
        }
    }

    for link in &snap.l1_hardware.links {
        if link.packet_loss_pct >= 1.0 {
            anomalies.push(DetectedAnomaly {
                kind: "interconnect_packet_loss".into(),
                severity: IncidentSeverity::Critical,
                target: format!("{}->{}", link.from_node, link.to_node),
                summary: format!(
                    "Link {} -> {} reporting {:.2}% packet loss (rtt={:.1}ms, bw={:.1}Gbps)",
                    link.from_node, link.to_node, link.packet_loss_pct, link.rtt_ms, link.bandwidth_gbps
                ),
            });
        }
    }

    anomalies
}

/// Render standard Prometheus text exposition format (`text/plain; version=0.0.4`).
pub fn render_prometheus(snap: &TelemetrySnapshot) -> String {
    let mut out = String::with_capacity(2048);

    out.push_str("# HELP ominix_cluster_epoch Monotonically increasing cluster topology epoch.\n");
    out.push_str("# TYPE ominix_cluster_epoch gauge\n");
    out.push_str(&format!("ominix_cluster_epoch {}\n", snap.cluster_epoch));

    out.push_str("# HELP ominix_node_ready Node readiness state (1=ready, 0=other).\n");
    out.push_str("# TYPE ominix_node_ready gauge\n");
    out.push_str("# HELP ominix_node_wired_gib Node wired memory in GiB.\n");
    out.push_str("# TYPE ominix_node_wired_gib gauge\n");
    out.push_str("# HELP ominix_node_free_reclaimable_gib Node free+reclaimable memory in GiB.\n");
    out.push_str("# TYPE ominix_node_free_reclaimable_gib gauge\n");
    for n in &snap.l1_hardware.nodes {
        let ready = usize::from(n.state == NodeLifecycleState::Ready);
        out.push_str(&format!(
            "ominix_node_ready{{node=\"{}\",arch=\"{}\"}} {}\n",
            n.node_id, n.arch, ready
        ));
        out.push_str(&format!(
            "ominix_node_wired_gib{{node=\"{}\"}} {:.2}\n",
            n.node_id, n.wired_gb
        ));
        out.push_str(&format!(
            "ominix_node_free_reclaimable_gib{{node=\"{}\"}} {:.2}\n",
            n.node_id, n.free_reclaimable_gb
        ));
    }

    out.push_str("# HELP ominix_replica_healthy KDN backend replica health (1=healthy, 0=unhealthy).\n");
    out.push_str("# TYPE ominix_replica_healthy gauge\n");
    out.push_str("# HELP ominix_replica_active_slots Active inference slots per replica.\n");
    out.push_str("# TYPE ominix_replica_active_slots gauge\n");
    out.push_str("# HELP ominix_replica_kv_entries Cached KV directory entries per replica.\n");
    out.push_str("# TYPE ominix_replica_kv_entries gauge\n");
    for r in &snap.l2_inference.kdn_replicas {
        out.push_str(&format!(
            "ominix_replica_healthy{{replica=\"{}\",node=\"{}\",arch=\"{}\"}} {}\n",
            r.replica_id,
            r.node_id,
            r.arch.as_str(),
            usize::from(r.healthy && !r.draining)
        ));
        out.push_str(&format!(
            "ominix_replica_active_slots{{replica=\"{}\",node=\"{}\"}} {}\n",
            r.replica_id, r.node_id, r.active_slots
        ));
        out.push_str(&format!(
            "ominix_replica_kv_entries{{replica=\"{}\",node=\"{}\"}} {}\n",
            r.replica_id, r.node_id, r.kv_entries
        ));
    }

    out.push_str("# HELP ominix_kdn_routed_total Total requests routed by KdnRouter.\n");
    out.push_str("# TYPE ominix_kdn_routed_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_routed_total {}\n",
        snap.l3_kdn.router_metrics.total_routed
    ));
    out.push_str("# HELP ominix_kdn_kv_hits_total Live KV-directory warm hits.\n");
    out.push_str("# TYPE ominix_kdn_kv_hits_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_kv_hits_total {}\n",
        snap.l3_kdn.router_metrics.total_kv_directory_hits
    ));
    out.push_str("# HELP ominix_kdn_unhealthy_exclusions_total Unhealthy replica routing exclusions.\n");
    out.push_str("# TYPE ominix_kdn_unhealthy_exclusions_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_unhealthy_exclusions_total {}\n",
        snap.l3_kdn.router_metrics.total_unhealthy_exclusions
    ));

    let dp = &snap.l3_kdn.data_plane;
    out.push_str("# HELP ominix_kdn_tier_hits_total LMKDN KV cache hits by tier (l1/l15/l2/l3).\n");
    out.push_str("# TYPE ominix_kdn_tier_hits_total counter\n");
    out.push_str(&format!("ominix_kdn_tier_hits_total{{tier=\"l1\"}} {}\n", dp.l1_hits_total));
    out.push_str(&format!("ominix_kdn_tier_hits_total{{tier=\"l15\"}} {}\n", dp.l15_hits_total));
    out.push_str(&format!("ominix_kdn_tier_hits_total{{tier=\"l2\"}} {}\n", dp.l2_hits_total));
    out.push_str(&format!("ominix_kdn_tier_hits_total{{tier=\"l3\"}} {}\n", dp.l3_hits_total));
    out.push_str("# HELP ominix_kdn_kv_misses_total LMKDN KV cache misses.\n");
    out.push_str("# TYPE ominix_kdn_kv_misses_total counter\n");
    out.push_str(&format!("ominix_kdn_kv_misses_total {}\n", dp.kv_misses_total));
    out.push_str("# HELP ominix_kdn_chunks_transferred_total LMKDN001 chunks transferred over wire.\n");
    out.push_str("# TYPE ominix_kdn_chunks_transferred_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_chunks_transferred_total {}\n",
        dp.kdn_chunks_transferred_total
    ));
    out.push_str("# HELP ominix_kdn_chunks_deduplicated_total LMKDN001 chunks skipped via probe_missing dedup.\n");
    out.push_str("# TYPE ominix_kdn_chunks_deduplicated_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_chunks_deduplicated_total {}\n",
        dp.kdn_chunks_deduplicated_total
    ));
    out.push_str("# HELP ominix_kdn_wire_bytes_transferred_total Total LMKDN wire bytes transferred.\n");
    out.push_str("# TYPE ominix_kdn_wire_bytes_transferred_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_wire_bytes_transferred_total {}\n",
        dp.kdn_wire_bytes_transferred_total
    ));
    out.push_str("# HELP ominix_kdn_compression_bytes_saved_total Wire bytes saved by LMKDN FP4/Int2/SWA compression.\n");
    out.push_str("# TYPE ominix_kdn_compression_bytes_saved_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_compression_bytes_saved_total {}\n",
        dp.kdn_compression_bytes_saved_total
    ));
    out.push_str("# HELP ominix_kdn_prefill_offloads_total Prefill-as-a-Service offload decisions & outcomes.\n");
    out.push_str("# TYPE ominix_kdn_prefill_offloads_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_prefill_offloads_total{{outcome=\"decided\"}} {}\n",
        dp.prefill_offload_decisions_total
    ));
    out.push_str(&format!(
        "ominix_kdn_prefill_offloads_total{{outcome=\"succeeded\"}} {}\n",
        dp.prefill_offloads_succeeded_total
    ));
    out.push_str(&format!(
        "ominix_kdn_prefill_offloads_total{{outcome=\"fallback_colocated\"}} {}\n",
        dp.prefill_fallbacks_colocated_total
    ));
    out.push_str(&format!(
        "ominix_kdn_prefill_offloads_total{{outcome=\"local_edge\"}} {}\n",
        dp.prefill_local_edge_decisions_total
    ));
    out.push_str("# HELP ominix_kdn_transfer_policy_total Selected LMKDN TransferPolicy counts.\n");
    out.push_str("# TYPE ominix_kdn_transfer_policy_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_transfer_policy_total{{policy=\"full_lossless\"}} {}\n",
        dp.policy_full_lossless_total
    ));
    out.push_str(&format!(
        "ominix_kdn_transfer_policy_total{{policy=\"elide_swa_tail_lossless\"}} {}\n",
        dp.policy_elide_swa_tail_total
    ));
    out.push_str(&format!(
        "ominix_kdn_transfer_policy_total{{policy=\"asymmetric_wan\"}} {}\n",
        dp.policy_asymmetric_wan_total
    ));
    out.push_str("# HELP ominix_kdn_swa_recompute_hints_total SWA tail recompute handoff hints emitted.\n");
    out.push_str("# TYPE ominix_kdn_swa_recompute_hints_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_swa_recompute_hints_total {}\n",
        dp.swa_recompute_hints_total
    ));
    out.push_str("# HELP ominix_kdn_swa_recompute_tokens_total Cumulative SWA tail tokens scheduled for local edge recompute.\n");
    out.push_str("# TYPE ominix_kdn_swa_recompute_tokens_total counter\n");
    out.push_str(&format!(
        "ominix_kdn_swa_recompute_tokens_total {}\n",
        dp.swa_recompute_tokens_total
    ));

    out.push_str("# HELP ominix_oasp_contexts_total Active OASP prefix contexts.\n");
    out.push_str("# TYPE ominix_oasp_contexts_total gauge\n");
    out.push_str(&format!(
        "ominix_oasp_contexts_total {}\n",
        snap.l4_agent.oasp.contexts_total
    ));
    out.push_str("# HELP ominix_oasp_tasks_active Active OASP tasks.\n");
    out.push_str("# TYPE ominix_oasp_tasks_active gauge\n");
    out.push_str(&format!(
        "ominix_oasp_tasks_active {}\n",
        snap.l4_agent.oasp.tasks_active
    ));
    out.push_str("# HELP ominix_active_responses In-flight Responses API requests.\n");
    out.push_str("# TYPE ominix_active_responses gauge\n");
    out.push_str(&format!(
        "ominix_active_responses {}\n",
        snap.l4_agent.active_responses
    ));

    out
}

//! Global Cluster Topology Registry (`ClusterTopologyRegistry`, PRD §1.6).
//!
//! Manages dynamic node lifecycle (`Joining -> Ready -> Cordoned -> Draining -> Offline | Left`),
//! monotonically increasing `cluster_epoch`, automatic multi-node RoCE Pod aggregation
//! (arbitrary 1/2/4/8+ node Pods — zero hardcoded 8x/16x enums), inter-node link telemetry,
//! and real-time broadcast streaming for Dashboard `/v1/ops/topology/stream`.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, RwLock};

use super::node_agent::{
    DiskModelRecord, HardwareFingerprint, MemoryTelemetry, NodeHeartbeatPayload, NodeJoinPayload,
    NodeStatus, WorkerInfo,
};
use super::policy::{ClusterConfig, NodeConfig};

const DEFAULT_HEARTBEAT_TTL_MS: u64 = 15_000;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Dynamic lifecycle state of a registered cluster node (PRD §1.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeLifecycleState {
    Joining,
    Ready,
    Cordoned,
    Draining,
    Offline,
    Left,
}

impl NodeLifecycleState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Joining => "joining",
            Self::Ready => "ready",
            Self::Cordoned => "cordoned",
            Self::Draining => "draining",
            Self::Offline => "offline",
            Self::Left => "left",
        }
    }

    pub fn is_schedulable(self) -> bool {
        matches!(self, Self::Ready)
    }
}

/// Full live record for a single physical node in the global topology graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredNode {
    pub node_id: String,
    pub agent_url: String,
    pub worker_host: String,
    #[serde(skip_serializing)]
    pub token: Option<String>,
    pub state: NodeLifecycleState,
    pub roles: Vec<String>,
    pub dedicated_elastic: bool,
    pub preference_penalty_gb: f64,
    pub port_range_start: u16,
    pub port_range_end: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub soft_wired_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hard_wired_gb: Option<f64>,
    pub hardware: HardwareFingerprint,
    pub memory: MemoryTelemetry,
    pub gpu_util_pct: f32,
    pub disk_models: Vec<DiskModelRecord>,
    pub workers: Vec<WorkerInfo>,
    pub joined_at_ms: u64,
    pub last_heartbeat_ms: u64,
    pub heartbeat_ttl_ms: u64,
    pub dynamic: bool,
}

impl RegisteredNode {
    pub fn to_node_config(&self) -> NodeConfig {
        NodeConfig {
            node_id: self.node_id.clone(),
            agent_url: self.agent_url.clone(),
            worker_host: Some(self.worker_host.clone()),
            total_mem_gb: self.hardware.total_mem_gb.max(self.memory.total_gb).max(1.0),
            soft_wired_gb: self.soft_wired_gb,
            hard_wired_gb: self.hard_wired_gb,
            port_range_start: self.port_range_start,
            port_range_end: self.port_range_end,
            token: self.token.clone(),
            roles: self.roles.clone(),
            dedicated_elastic: self.dedicated_elastic,
            preference_penalty_gb: self.preference_penalty_gb,
        }
    }
}

/// Auto-assembled multi-node Pod grouped dynamically by `roce_fabric_id` (PRD §1.6).
/// Works identically for 1-node EP8, 2-node EP16, 4-node EP32, or arbitrary N-node Pods.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterPod {
    pub pod_id: String,
    pub fabric_id: String,
    pub arch: String,
    pub member_nodes: Vec<String>,
    pub ready_nodes: usize,
    pub total_devices: usize,
    pub total_mem_gb: f64,
    pub state: String,
}

/// Measured or auto-derived inter-node interconnect telemetry (HCCS / TB5 / RoCE / KDN / WAN).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterNodeLink {
    pub from_node: String,
    pub to_node: String,
    pub rtt_ms: f64,
    pub bandwidth_gbps: f64,
    #[serde(default)]
    pub packet_loss_pct: f64,
    pub measured_at_ms: u64,
    /// Link transport class (`"roce" | "tb5_rdma" | "lan" | "kdn" | "wan"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport: Option<String>,
    /// Optional human-readable fabric label for Topology UIs (e.g., `"200 GbE RoCE"`, `"80 Gbps TB5 RDMA"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Versioned topology graph snapshot broadcast to Dashboard & OpsLoop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologySnapshot {
    pub api_version: String,
    pub cluster_epoch: u64,
    pub ts_ms: u64,
    pub nodes: Vec<RegisteredNode>,
    pub pods: Vec<ClusterPod>,
    pub links: Vec<InterNodeLink>,
}

struct RegistryInner {
    nodes: HashMap<String, RegisteredNode>,
    links: HashMap<(String, String), InterNodeLink>,
}

/// Thread-safe dynamic node registry & global cluster topology graph.
pub struct ClusterTopologyRegistry {
    epoch: AtomicU64,
    heartbeat_ttl_ms: u64,
    inner: RwLock<RegistryInner>,
    tx: broadcast::Sender<TopologySnapshot>,
}

impl Default for ClusterTopologyRegistry {
    fn default() -> Self {
        Self::new(DEFAULT_HEARTBEAT_TTL_MS)
    }
}

impl ClusterTopologyRegistry {
    pub fn new(heartbeat_ttl_ms: u64) -> Self {
        let (tx, _) = broadcast::channel(128);
        Self {
            epoch: AtomicU64::new(1),
            heartbeat_ttl_ms: heartbeat_ttl_ms.max(1_000),
            inner: RwLock::new(RegistryInner {
                nodes: HashMap::new(),
                links: HashMap::new(),
            }),
            tx,
        }
    }

    pub fn current_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TopologySnapshot> {
        self.tx.subscribe()
    }

    /// Seed static nodes declared in `ClusterConfig` (preserves backward compatibility).
    pub async fn seed_from_cluster_config(&self, cfg: &ClusterConfig) {
        let now = now_ms();
        {
            let mut inner = self.inner.write().await;
            for n in &cfg.nodes {
                inner.nodes.entry(n.node_id.clone()).or_insert_with(|| RegisteredNode {
                    node_id: n.node_id.clone(),
                    agent_url: n.agent_url.clone(),
                    worker_host: n.resolved_worker_host(),
                    token: n.token.clone(),
                    state: NodeLifecycleState::Ready,
                    roles: n.roles.clone(),
                    dedicated_elastic: n.dedicated_elastic,
                    preference_penalty_gb: n.preference_penalty_gb,
                    port_range_start: n.port_range_start,
                    port_range_end: n.port_range_end,
                    soft_wired_gb: n.soft_wired_gb,
                    hard_wired_gb: n.hard_wired_gb,
                    hardware: HardwareFingerprint {
                        arch: "mlx".to_string(),
                        chip: "Apple Silicon".to_string(),
                        device_count: 1,
                        total_mem_gb: n.total_mem_gb,
                        hbm_per_device_gb: n.total_mem_gb,
                        ..HardwareFingerprint::default()
                    },
                    memory: MemoryTelemetry {
                        total_gb: n.total_mem_gb,
                        free_gb: n.total_mem_gb,
                        free_reclaimable_gb: n.total_mem_gb,
                        ..MemoryTelemetry::default()
                    },
                    gpu_util_pct: 0.0,
                    disk_models: Vec::new(),
                    workers: Vec::new(),
                    joined_at_ms: now,
                    last_heartbeat_ms: now,
                    heartbeat_ttl_ms: self.heartbeat_ttl_ms,
                    dynamic: false,
                });
            }
        }
        self.bump_and_broadcast().await;
    }

    /// Register or re-join a node dynamically (`POST /v1/cluster/nodes/join`).
    pub async fn join_node(&self, payload: NodeJoinPayload) -> Result<(RegisteredNode, TopologySnapshot), (u16, String)> {
        if payload.node_id.trim().is_empty() {
            return Err((400, "node_id must not be empty".to_string()));
        }
        if payload.agent_url.trim().is_empty() {
            return Err((400, "agent_url must not be empty".to_string()));
        }
        let worker_host = payload
            .worker_host
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                reqwest::Url::parse(&payload.agent_url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_string))
            })
            .unwrap_or_else(|| "127.0.0.1".to_string());

        let now = now_ms();
        let node = RegisteredNode {
            node_id: payload.node_id.trim().to_string(),
            agent_url: payload.agent_url.trim().trim_end_matches('/').to_string(),
            worker_host,
            token: payload.token,
            state: NodeLifecycleState::Ready,
            roles: payload.roles,
            dedicated_elastic: payload.dedicated_elastic,
            preference_penalty_gb: payload.preference_penalty_gb,
            port_range_start: payload.port_range_start,
            port_range_end: payload.port_range_end,
            soft_wired_gb: payload.soft_wired_gb,
            hard_wired_gb: payload.hard_wired_gb,
            hardware: payload.hardware,
            memory: payload.memory,
            gpu_util_pct: 0.0,
            disk_models: payload.disk_models,
            workers: payload.workers,
            joined_at_ms: now,
            last_heartbeat_ms: now,
            heartbeat_ttl_ms: self.heartbeat_ttl_ms,
            dynamic: true,
        };
        {
            let mut inner = self.inner.write().await;
            inner.nodes.insert(node.node_id.clone(), node.clone());
        }
        let snap = self.bump_and_broadcast().await;
        Ok((node, snap))
    }

    /// Record a periodic node heartbeat (`POST /v1/cluster/nodes/{node_id}/heartbeat`).
    /// Automatically restores an `Offline` node back to `Ready` on re-contact.
    pub async fn record_heartbeat(
        &self,
        node_id: &str,
        hb: NodeHeartbeatPayload,
    ) -> Result<RegisteredNode, (u16, String)> {
        let now = now_ms();
        let (updated, state_changed) = {
            let mut inner = self.inner.write().await;
            let Some(node) = inner.nodes.get_mut(node_id) else {
                return Err((404, format!("node '{node_id}' not registered")));
            };
            let prev_state = node.state;
            node.memory = hb.memory;
            node.gpu_util_pct = hb.gpu_util_pct;
            node.workers = hb.workers;
            if let Some(dm) = hb.disk_models {
                node.disk_models = dm;
            }
            if let Some(hw) = hb.hardware {
                node.hardware = hw;
            }
            node.last_heartbeat_ms = if hb.ts_ms > 0 { hb.ts_ms } else { now };
            if matches!(node.state, NodeLifecycleState::Joining | NodeLifecycleState::Offline) {
                node.state = NodeLifecycleState::Ready;
            }
            (node.clone(), prev_state != node.state)
        };
        if state_changed {
            self.bump_and_broadcast().await;
        }
        Ok(updated)
    }

    /// Mirror live telemetry polled by `ClusterScheduler` (`GET /node/status`) into the
    /// topology registry so `/v1/ops/topology`, `/v1/ops/telemetry`, and `/metrics` reflect
    /// real `wired_gb`, `free_reclaimable_gb`, `workers`, and `disk_models` for both static
    /// (`cluster.json`) and dynamically joined nodes.
    pub async fn sync_polled_node_status(&self, node_id: &str, status: &NodeStatus) -> bool {
        let now = now_ms();
        let (found, structural_change) = {
            let mut inner = self.inner.write().await;
            let Some(node) = inner.nodes.get_mut(node_id) else {
                return false;
            };
            let prev_state = node.state;
            let prev_workers: Vec<String> =
                node.workers.iter().map(|w| w.worker_id.clone()).collect();
            let prev_disk_models: Vec<String> = node
                .disk_models
                .iter()
                .map(|m| m.model_id.clone())
                .collect();

            // Support both modern `NodeStatus.memory` payloads and older `ominix-node` builds
            // that only populate top-level `total_mem_gb` / `wired_gb` / `free_reclaimable_gb`.
            let mem = if status.memory.total_gb > 0.0
                || status.memory.wired_gb > 0.0
                || status.memory.free_reclaimable_gb > 0.0
            {
                status.memory.clone()
            } else {
                MemoryTelemetry {
                    total_gb: status.total_mem_gb.max(node.hardware.total_mem_gb),
                    wired_gb: status.wired_gb,
                    active_gb: status.active_gb,
                    free_gb: status.free_reclaimable_gb,
                    free_reclaimable_gb: status.free_reclaimable_gb,
                    ..MemoryTelemetry::default()
                }
            };

            node.memory = mem;
            node.gpu_util_pct = status.gpu_util_pct;
            node.workers = status.workers.clone();
            if !status.disk_models.is_empty() {
                node.disk_models = status.disk_models.clone();
            }
            if let Some(ref hw) = status.hardware {
                node.hardware = hw.clone();
            } else if status.total_mem_gb > 0.0 {
                node.hardware.total_mem_gb = status.total_mem_gb;
            }
            node.last_heartbeat_ms = if status.ts_ms > 0 { status.ts_ms } else { now };
            if matches!(
                node.state,
                NodeLifecycleState::Joining | NodeLifecycleState::Offline
            ) {
                node.state = NodeLifecycleState::Ready;
            }

            let new_workers: Vec<String> =
                node.workers.iter().map(|w| w.worker_id.clone()).collect();
            let new_disk_models: Vec<String> = node
                .disk_models
                .iter()
                .map(|m| m.model_id.clone())
                .collect();
            let changed = prev_state != node.state
                || prev_workers != new_workers
                || prev_disk_models != new_disk_models;
            (true, changed)
        };

        if structural_change {
            self.bump_and_broadcast().await;
        }
        found
    }

    /// Mark a polled node as `Offline` when repeated `/node/status` polls fail,
    /// without overriding explicit operator `Cordoned` / `Draining` states.
    pub async fn mark_polled_node_unreachable(&self, node_id: &str) -> bool {
        let changed = {
            let mut inner = self.inner.write().await;
            let Some(node) = inner.nodes.get_mut(node_id) else {
                return false;
            };
            if matches!(
                node.state,
                NodeLifecycleState::Ready | NodeLifecycleState::Joining
            ) {
                node.state = NodeLifecycleState::Offline;
                true
            } else {
                false
            }
        };
        if changed {
            self.bump_and_broadcast().await;
        }
        changed
    }

    /// Cordon or uncordon a node (`Ready <-> Cordoned`).
    pub async fn set_cordoned(
        &self,
        node_id: &str,
        cordoned: bool,
    ) -> Result<(RegisteredNode, TopologySnapshot), (u16, String)> {
        let updated = {
            let mut inner = self.inner.write().await;
            let Some(node) = inner.nodes.get_mut(node_id) else {
                return Err((404, format!("node '{node_id}' not registered")));
            };
            node.state = if cordoned {
                NodeLifecycleState::Cordoned
            } else {
                NodeLifecycleState::Ready
            };
            node.clone()
        };
        let snap = self.bump_and_broadcast().await;
        Ok((updated, snap))
    }

    /// Begin graceful drain (`Ready | Cordoned -> Draining`).
    pub async fn begin_drain(
        &self,
        node_id: &str,
    ) -> Result<(RegisteredNode, TopologySnapshot), (u16, String)> {
        let updated = {
            let mut inner = self.inner.write().await;
            let Some(node) = inner.nodes.get_mut(node_id) else {
                return Err((404, format!("node '{node_id}' not registered")));
            };
            node.state = NodeLifecycleState::Draining;
            node.clone()
        };
        let snap = self.bump_and_broadcast().await;
        Ok((updated, snap))
    }

    /// Remove a node cleanly from the cluster (`POST /v1/cluster/nodes/{node_id}/leave`).
    pub async fn leave_node(&self, node_id: &str) -> Result<TopologySnapshot, (u16, String)> {
        {
            let mut inner = self.inner.write().await;
            if inner.nodes.remove(node_id).is_none() {
                return Err((404, format!("node '{node_id}' not registered")));
            }
            inner
                .links
                .retain(|(from, to), _| from != node_id && to != node_id);
        }
        Ok(self.bump_and_broadcast().await)
    }

    /// Mark any node whose heartbeat has expired beyond `heartbeat_ttl_ms` as `Offline`.
    pub async fn sweep_stale_nodes(&self, current_ms: u64) -> Vec<String> {
        let mut marked_offline = Vec::new();
        {
            let mut inner = self.inner.write().await;
            for node in inner.nodes.values_mut() {
                if !node.dynamic {
                    continue;
                }
                if matches!(
                    node.state,
                    NodeLifecycleState::Ready | NodeLifecycleState::Cordoned | NodeLifecycleState::Joining
                ) && current_ms.saturating_sub(node.last_heartbeat_ms) > node.heartbeat_ttl_ms
                {
                    node.state = NodeLifecycleState::Offline;
                    marked_offline.push(node.node_id.clone());
                }
            }
        }
        if !marked_offline.is_empty() {
            self.bump_and_broadcast().await;
        }
        marked_offline
    }

    /// Record or update an inter-node link measurement (RTT / bandwidth / loss).
    pub async fn record_link(&self, link: InterNodeLink) {
        {
            let mut inner = self.inner.write().await;
            inner
                .links
                .insert((link.from_node.clone(), link.to_node.clone()), link);
        }
        let _ = self.bump_and_broadcast().await;
    }

    pub async fn get_node(&self, node_id: &str) -> Option<RegisteredNode> {
        self.inner.read().await.nodes.get(node_id).cloned()
    }

    /// Build a consistent [`TopologySnapshot`] including auto-assembled RoCE Pods.
    pub async fn snapshot(&self) -> TopologySnapshot {
        let inner = self.inner.read().await;
        let mut nodes: Vec<RegisteredNode> = inner.nodes.values().cloned().collect();
        nodes.sort_by(|a, b| a.node_id.cmp(&b.node_id));

        // Group nodes sharing a `roce_fabric_id` into logical multi-node Pods (EP16/EP32/...).
        let mut fabric_groups: BTreeMap<String, Vec<&RegisteredNode>> = BTreeMap::new();
        for n in &nodes {
            if let Some(ref fid) = n.hardware.roce_fabric_id {
                fabric_groups.entry(fid.clone()).or_default().push(n);
            }
        }
        let pods: Vec<ClusterPod> = fabric_groups
            .into_iter()
            .map(|(fabric_id, members)| {
                let arch = members
                    .first()
                    .map(|m| m.hardware.arch.clone())
                    .unwrap_or_else(|| "ascend".to_string());
                let member_nodes: Vec<String> = members.iter().map(|m| m.node_id.clone()).collect();
                let ready_nodes = members
                    .iter()
                    .filter(|m| m.state == NodeLifecycleState::Ready)
                    .count();
                let total_devices: usize = members.iter().map(|m| m.hardware.device_count.max(1)).sum();
                let total_mem_gb: f64 = members.iter().map(|m| m.hardware.total_mem_gb).sum();
                let state = if ready_nodes == members.len() {
                    "ready"
                } else if ready_nodes > 0 {
                    "degraded"
                } else {
                    "offline"
                };
                ClusterPod {
                    pod_id: format!("pod-{fabric_id}"),
                    fabric_id,
                    arch,
                    member_nodes,
                    ready_nodes,
                    total_devices,
                    total_mem_gb,
                    state: state.to_string(),
                }
            })
            .collect();

        let now = now_ms();
        let mut links_map: HashMap<(String, String), InterNodeLink> = inner.links.clone();
        let has_explicit_pair = |map: &HashMap<(String, String), InterNodeLink>, a: &str, b: &str| {
            map.contains_key(&(a.to_string(), b.to_string()))
                || map.contains_key(&(b.to_string(), a.to_string()))
        };

        // 1. Auto-derive intra-Pod RoCE links between ready nodes sharing a `roce_fabric_id`.
        for pod in &pods {
            let ready_members: Vec<&RegisteredNode> = pod
                .member_nodes
                .iter()
                .filter_map(|nid| nodes.iter().find(|n| &n.node_id == nid))
                .filter(|n| n.state == NodeLifecycleState::Ready)
                .collect();
            for pair in ready_members.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                if !has_explicit_pair(&links_map, &a.node_id, &b.node_id) {
                    let bw = a
                        .hardware
                        .link_bandwidth_gbps
                        .or(b.hardware.link_bandwidth_gbps)
                        .unwrap_or(200.0);
                    links_map.insert(
                        (a.node_id.clone(), b.node_id.clone()),
                        InterNodeLink {
                            from_node: a.node_id.clone(),
                            to_node: b.node_id.clone(),
                            rtt_ms: 0.05,
                            bandwidth_gbps: bw,
                            packet_loss_pct: 0.0,
                            measured_at_ms: now,
                            transport: Some("roce".to_string()),
                            label: Some(format!("{bw:.0} GbE RoCE")),
                        },
                    );
                }
            }
        }

        // 2. Auto-derive intra-LAN / TB5 cluster links between ready Mac Studio (`mlx`) nodes.
        let ready_mlx: Vec<&RegisteredNode> = nodes
            .iter()
            .filter(|n| {
                n.state == NodeLifecycleState::Ready
                    && n.hardware.arch.eq_ignore_ascii_case("mlx")
            })
            .collect();
        if ready_mlx.len() >= 2 {
            // Prefer `ms001` as the hub/gateway node if present, else the first sorted ready MLX node.
            let hub = ready_mlx
                .iter()
                .copied()
                .find(|n| n.node_id == "ms001")
                .unwrap_or(ready_mlx[0]);
            for peer in &ready_mlx {
                if peer.node_id == hub.node_id {
                    continue;
                }
                if !has_explicit_pair(&links_map, &hub.node_id, &peer.node_id) {
                    let bw = peer
                        .hardware
                        .link_bandwidth_gbps
                        .or(hub.hardware.link_bandwidth_gbps)
                        .unwrap_or(80.0);
                    let is_tb5 = bw >= 40.0;
                    links_map.insert(
                        (hub.node_id.clone(), peer.node_id.clone()),
                        InterNodeLink {
                            from_node: hub.node_id.clone(),
                            to_node: peer.node_id.clone(),
                            rtt_ms: if is_tb5 { 0.15 } else { 0.5 },
                            bandwidth_gbps: bw,
                            packet_loss_pct: 0.0,
                            measured_at_ms: now,
                            transport: Some(if is_tb5 { "tb5_rdma" } else { "lan" }.to_string()),
                            label: Some(if is_tb5 {
                                format!("{bw:.0} Gbps TB5 RDMA")
                            } else {
                                format!("{bw:.0} GbE LAN")
                            }),
                        },
                    );
                }
            }
        }

        // 3. Auto-derive cross-architecture KDN Origin->Edge link between Ascend origin_prefill
        //    pod master (e.g. `bms-910b-01`) and MLX gateway (`ms001` or first ready MLX node).
        let ready_ascend_origin = nodes
            .iter()
            .find(|n| {
                n.state == NodeLifecycleState::Ready
                    && n.hardware.arch.eq_ignore_ascii_case("ascend")
                    && n.roles.iter().any(|r| {
                        r.eq_ignore_ascii_case("origin_prefill")
                            || r.eq_ignore_ascii_case("prefill")
                            || r.eq_ignore_ascii_case("origin")
                    })
            })
            .or_else(|| {
                nodes.iter().find(|n| {
                    n.state == NodeLifecycleState::Ready
                        && n.hardware.arch.eq_ignore_ascii_case("ascend")
                })
            });
        let ready_mlx_gateway = ready_mlx
            .iter()
            .copied()
            .find(|n| n.node_id == "ms001")
            .or_else(|| ready_mlx.first().copied());
        if let (Some(origin), Some(edge_gw)) = (ready_ascend_origin, ready_mlx_gateway) {
            if !has_explicit_pair(&links_map, &origin.node_id, &edge_gw.node_id) {
                links_map.insert(
                    (origin.node_id.clone(), edge_gw.node_id.clone()),
                    InterNodeLink {
                        from_node: origin.node_id.clone(),
                        to_node: edge_gw.node_id.clone(),
                        rtt_ms: 1.0,
                        bandwidth_gbps: 10.0,
                        packet_loss_pct: 0.0,
                        measured_at_ms: now,
                        transport: Some("kdn".to_string()),
                        label: Some("10 GbE KDN Origin→Edge".to_string()),
                    },
                );
            }
        }

        let mut links: Vec<InterNodeLink> = links_map.into_values().collect();
        links.sort_by(|a, b| {
            a.from_node
                .cmp(&b.from_node)
                .then_with(|| a.to_node.cmp(&b.to_node))
        });

        TopologySnapshot {
            api_version: "v1".to_string(),
            cluster_epoch: self.current_epoch(),
            ts_ms: now,
            nodes,
            pods,
            links,
        }
    }

    async fn bump_and_broadcast(&self) -> TopologySnapshot {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        let snap = self.snapshot().await;
        let _ = self.tx.send(snap.clone());
        snap
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::node_agent::{
        discover_control_plane_udp, scan_local_disk_models, spawn_control_plane_udp_beacon,
    };
    use std::time::Duration;

    #[tokio::test]
    async fn dynamic_join_roce_pod_assembly_heartbeat_timeout_and_drain_leave() {
        let reg = ClusterTopologyRegistry::new(2_000);
        let mut rx = reg.subscribe();

        // 1. Two 8x910B nodes join dynamically with shared roce_fabric_id -> auto-assembled 16-NPU EP16 Pod!
        for (nid, host) in [("bms-910b-01", "192.168.23.132"), ("bms-910b-02", "192.168.23.184")] {
            let (node, snap) = reg
                .join_node(NodeJoinPayload {
                    node_id: nid.into(),
                    agent_url: format!("http://{host}:8090"),
                    worker_host: Some(host.into()),
                    token: None,
                    roles: vec!["origin_prefill".into(), "dsv41".into()],
                    dedicated_elastic: false,
                    preference_penalty_gb: 0.0,
                    port_range_start: 8014,
                    port_range_end: 8080,
                    soft_wired_gb: None,
                    hard_wired_gb: None,
                    hardware: HardwareFingerprint {
                        arch: "ascend".into(),
                        chip: "Ascend 910B1".into(),
                        device_count: 8,
                        total_mem_gb: 512.0,
                        hbm_per_device_gb: 64.0,
                        nvme_free_gb: 2000.0,
                        roce_fabric_id: Some("roce-dc1".into()),
                        link_bandwidth_gbps: Some(200.0),
                        supported_engines: vec!["dsv41-ascend-serve".into()],
                    },
                    memory: MemoryTelemetry::default(),
                    disk_models: vec![DiskModelRecord {
                        model_id: "NemoChonk-Flash-422B-A24B-Preview".into(),
                        path: "/data/models/NemoChonk-Flash-422B-A24B-Preview".into(),
                        size_bytes: 258_000_000_000,
                        format: "safetensors".into(),
                        context_window: Some(262_144),
                        has_vision: false,
                    }],
                    workers: vec![],
                })
                .await
                .unwrap();
            assert_eq!(node.state, NodeLifecycleState::Ready);
            assert!(snap.cluster_epoch >= 2);
        }

        let snap = reg.snapshot().await;
        assert_eq!(snap.nodes.len(), 2);
        assert_eq!(snap.pods.len(), 1);
        assert_eq!(snap.pods[0].total_devices, 16);
        assert_eq!(snap.pods[0].state, "ready");
        assert!(rx.try_recv().is_ok());

        // 2. Heartbeat expiration marks silent nodes Offline and degrades Pod
        let future_ms = now_ms() + 10_000;
        let off = reg.sweep_stale_nodes(future_ms).await;
        assert_eq!(off.len(), 2);
        let snap_off = reg.snapshot().await;
        assert_eq!(snap_off.pods[0].state, "offline");

        // 3. Heartbeat revives bms-910b-01 -> Ready automatically!
        let revived = reg
            .record_heartbeat(
                "bms-910b-01",
                NodeHeartbeatPayload {
                    ts_ms: now_ms(),
                    memory: MemoryTelemetry::default(),
                    gpu_util_pct: 42.0,
                    workers: vec![],
                    disk_models: None,
                    hardware: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(revived.state, NodeLifecycleState::Ready);
        assert_eq!(reg.snapshot().await.pods[0].state, "degraded");

        // 4. Cordon -> Drain -> Leave
        let (cord, _) = reg.set_cordoned("bms-910b-01", true).await.unwrap();
        assert_eq!(cord.state, NodeLifecycleState::Cordoned);
        let (draining, _) = reg.begin_drain("bms-910b-01").await.unwrap();
        assert_eq!(draining.state, NodeLifecycleState::Draining);
        let after_leave = reg.leave_node("bms-910b-01").await.unwrap();
        assert_eq!(after_leave.nodes.len(), 1);

        // 5. LAN UDP discovery beacon round-trip
        let (addr, beacon_task) =
            spawn_control_plane_udp_beacon("127.0.0.1:0", "http://10.0.0.1:8000".into())
                .await
                .unwrap();
        let discovered = discover_control_plane_udp(&addr.to_string(), Duration::from_secs(1))
            .await
            .expect("UDP discovery returns control plane URL");
        assert_eq!(discovered, "http://10.0.0.1:8000");
        beacon_task.abort();

        // 6. Local disk model scanner derives context_window & vision strictly from config.json
        let tmp = tempfile::tempdir().unwrap();
        let mdir = tmp.path().join("Mistral-5-Flash");
        std::fs::create_dir_all(&mdir).unwrap();
        std::fs::write(
            mdir.join("config.json"),
            r#"{"text_config":{"max_position_embeddings":262144},"vision_config":{"image_size":512}}"#,
        )
        .unwrap();
        std::fs::write(mdir.join("model.safetensors"), b"fake").unwrap();
        let scanned = scan_local_disk_models(&[tmp.path().to_path_buf()]);
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].model_id, "Mistral-5-Flash");
        assert_eq!(scanned[0].context_window, Some(262_144));
        assert!(scanned[0].has_vision);
    }

    #[tokio::test]
    async fn auto_derives_roce_tb5_and_kdn_links_without_overwriting_measured_overrides() {
        let reg = ClusterTopologyRegistry::new(15_000);

        // 1. Join 2 ready Ascend 910B nodes sharing `roce-dc1` (origin_prefill)
        for (nid, host) in [
            ("bms-910b-01", "192.168.23.132"),
            ("bms-910b-02", "192.168.23.184"),
        ] {
            reg.join_node(NodeJoinPayload {
                node_id: nid.into(),
                agent_url: format!("http://{host}:8090"),
                worker_host: Some(host.into()),
                token: None,
                roles: vec!["origin_prefill".into()],
                dedicated_elastic: false,
                preference_penalty_gb: 0.0,
                port_range_start: 8014,
                port_range_end: 8080,
                soft_wired_gb: None,
                hard_wired_gb: None,
                hardware: HardwareFingerprint {
                    arch: "ascend".into(),
                    chip: "Ascend 910B1".into(),
                    device_count: 8,
                    total_mem_gb: 512.0,
                    hbm_per_device_gb: 64.0,
                    nvme_free_gb: 2000.0,
                    roce_fabric_id: Some("roce-dc1".into()),
                    link_bandwidth_gbps: Some(200.0),
                    supported_engines: vec!["dsv41-ascend-serve".into()],
                },
                memory: MemoryTelemetry::default(),
                disk_models: vec![],
                workers: vec![],
            })
            .await
            .unwrap();
        }

        // 2. Join 3 ready Apple Silicon MLX nodes (ms001 hub + ms002, ms003 peers)
        for (nid, host) in [
            ("ms001", "192.168.23.11"),
            ("ms002", "192.168.23.12"),
            ("ms003", "192.168.23.13"),
        ] {
            reg.join_node(NodeJoinPayload {
                node_id: nid.into(),
                agent_url: format!("http://{host}:18091"),
                worker_host: Some(host.into()),
                token: None,
                roles: vec!["edge_decode".into()],
                dedicated_elastic: false,
                preference_penalty_gb: 0.0,
                port_range_start: 8010,
                port_range_end: 8050,
                soft_wired_gb: Some(185.0),
                hard_wired_gb: Some(200.0),
                hardware: HardwareFingerprint {
                    arch: "mlx".into(),
                    chip: "Apple M3 Ultra".into(),
                    device_count: 1,
                    total_mem_gb: 256.0,
                    hbm_per_device_gb: 256.0,
                    nvme_free_gb: 1200.0,
                    roce_fabric_id: None,
                    link_bandwidth_gbps: Some(80.0),
                    supported_engines: vec!["dsv41-serve".into()],
                },
                memory: MemoryTelemetry::default(),
                disk_models: vec![],
                workers: vec![],
            })
            .await
            .unwrap();
        }

        let snap = reg.snapshot().await;
        // Expect 1 RoCE link + 2 TB5 links + 1 KDN Origin->Edge link = 4 total links
        assert_eq!(snap.links.len(), 4, "links={:?}", snap.links);

        let roce = snap
            .links
            .iter()
            .find(|l| l.from_node == "bms-910b-01" && l.to_node == "bms-910b-02")
            .expect("auto-derived RoCE link");
        assert_eq!(roce.transport.as_deref(), Some("roce"));
        assert!((roce.bandwidth_gbps - 200.0).abs() < 1e-6);
        assert!((roce.rtt_ms - 0.05).abs() < 1e-6);

        let tb5_2 = snap
            .links
            .iter()
            .find(|l| l.from_node == "ms001" && l.to_node == "ms002")
            .expect("auto-derived ms001->ms002 TB5 link");
        assert_eq!(tb5_2.transport.as_deref(), Some("tb5_rdma"));
        assert!((tb5_2.bandwidth_gbps - 80.0).abs() < 1e-6);

        let tb5_3 = snap
            .links
            .iter()
            .find(|l| l.from_node == "ms001" && l.to_node == "ms003")
            .expect("auto-derived ms001->ms003 TB5 link");
        assert_eq!(tb5_3.transport.as_deref(), Some("tb5_rdma"));

        let kdn = snap
            .links
            .iter()
            .find(|l| l.from_node == "bms-910b-01" && l.to_node == "ms001")
            .expect("auto-derived KDN Origin->Edge link");
        assert_eq!(kdn.transport.as_deref(), Some("kdn"));
        assert!((kdn.bandwidth_gbps - 10.0).abs() < 1e-6);
        assert!((kdn.rtt_ms - 1.0).abs() < 1e-6);

        // 3. Explicit measured override via `record_link` MUST NOT be overwritten or duplicated
        reg.record_link(InterNodeLink {
            from_node: "bms-910b-01".into(),
            to_node: "ms001".into(),
            rtt_ms: 1.35,
            bandwidth_gbps: 9.4,
            packet_loss_pct: 0.01,
            measured_at_ms: now_ms(),
            transport: Some("kdn".into()),
            label: Some("Measured 9.4 Gbps KDN".into()),
        })
        .await;

        let snap2 = reg.snapshot().await;
        assert_eq!(snap2.links.len(), 4);
        let kdn_measured = snap2
            .links
            .iter()
            .find(|l| l.from_node == "bms-910b-01" && l.to_node == "ms001")
            .unwrap();
        assert!((kdn_measured.bandwidth_gbps - 9.4).abs() < 1e-6);
        assert!((kdn_measured.rtt_ms - 1.35).abs() < 1e-6);
        assert_eq!(kdn_measured.label.as_deref(), Some("Measured 9.4 Gbps KDN"));
    }
}

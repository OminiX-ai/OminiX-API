//! Dynamic Cluster Node Lifecycle HTTP handlers (PRD §1.6):
//! - `GET  /v1/cluster/nodes`
//! - `GET  /v1/cluster/topology`
//! - `POST /v1/cluster/nodes/join`
//! - `POST /v1/cluster/nodes/{id}/heartbeat`
//! - `POST /v1/cluster/nodes/{id}/cordon`
//! - `POST /v1/cluster/nodes/{id}/drain`
//! - `POST /v1/cluster/nodes/{id}/leave`

use salvo::prelude::*;
use serde::Deserialize;
use serde_json::json;

use crate::backend::{ArchKind, ModelModality};
use crate::cluster::node_agent::{
    NodeHeartbeatPayload, NodeJoinPayload, NodeLeavePayload, NodeStatus,
};
use crate::error::render_error;

use super::helpers::get_state;

/// GET /v1/cluster/nodes — List all registered cluster nodes (static + dynamically joined).
#[handler]
pub async fn list_nodes(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let snap = state.topology_registry.snapshot().await;
    res.render(Json(json!({
        "api_version": snap.api_version,
        "cluster_epoch": snap.cluster_epoch,
        "ts_ms": snap.ts_ms,
        "nodes": snap.nodes,
        "pods": snap.pods,
    })));
    Ok(())
}

/// GET /v1/cluster/topology — Full global topology graph (nodes, auto-assembled RoCE pods, links).
#[handler]
pub async fn get_topology(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let snap = state.topology_registry.snapshot().await;
    res.render(Json(snap));
    Ok(())
}

/// POST /v1/cluster/nodes/join — Dynamically register or re-join an `ominix-node` into the cluster.
#[handler]
pub async fn join_node(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let payload: NodeJoinPayload = req.parse_json().await.map_err(|e| {
        tracing::warn!("Invalid /v1/cluster/nodes/join JSON: {e}");
        StatusError::bad_request()
    })?;

    match state.topology_registry.join_node(payload).await {
        Ok((node, snap)) => {
            // Propagate node disk models into the unified ModelCatalog.
            let arch = ArchKind::parse(&node.hardware.arch);
            for dm in &node.disk_models {
                let footprint_gb = (dm.size_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
                let modality = if dm.has_vision {
                    ModelModality::Vlm
                } else {
                    ModelModality::Llm
                };
                state
                    .model_catalog
                    .record_disk_model(
                        &node.node_id,
                        &dm.model_id,
                        arch.clone(),
                        footprint_gb,
                        dm.context_window,
                        dm.has_vision,
                        modality,
                    )
                    .await;
            }
            // Register dynamically joined node into ClusterScheduler for immediate elastic placement.
            if let Some(cluster) = state.cluster.as_ref() {
                let status = NodeStatus {
                    node_id: node.node_id.clone(),
                    ts_ms: node.last_heartbeat_ms,
                    total_mem_gb: node.memory.total_gb.max(node.hardware.total_mem_gb),
                    wired_gb: node.memory.wired_gb,
                    active_gb: node.memory.active_gb,
                    free_reclaimable_gb: node.memory.free_reclaimable_gb,
                    gpu_util_pct: node.gpu_util_pct,
                    memory: node.memory.clone(),
                    workers: node.workers.clone(),
                    hardware: Some(node.hardware.clone()),
                    disk_models: node.disk_models.clone(),
                };
                let disk_ids: Vec<String> = node
                    .disk_models
                    .iter()
                    .map(|d| d.model_id.clone())
                    .collect();
                cluster
                    .upsert_dynamic_node(
                        node.to_node_config(),
                        Some(status),
                        node.hardware.arch.clone(),
                        disk_ids,
                    )
                    .await;
            }
            state.kdn_router.set_node_draining(&node.node_id, false).await;

            res.render(Json(json!({
                "ok": true,
                "cluster_epoch": snap.cluster_epoch,
                "node": node,
                "pods": snap.pods,
            })));
        }
        Err((code, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
            render_error(res, sc, &msg, "node_join_error");
        }
    }
    Ok(())
}

/// POST /v1/cluster/nodes/{id}/heartbeat — Receive node health, memory, workers, and disk models.
#[handler]
pub async fn node_heartbeat(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let node_id = req.param::<String>("id").unwrap_or_default();
    let payload: NodeHeartbeatPayload = req.parse_json().await.map_err(|e| {
        tracing::warn!("Invalid heartbeat JSON for node '{node_id}': {e}");
        StatusError::bad_request()
    })?;

    match state
        .topology_registry
        .record_heartbeat(&node_id, payload)
        .await
    {
        Ok(node) => {
            if let Some(cluster) = state.cluster.as_ref() {
                let status = NodeStatus {
                    node_id: node.node_id.clone(),
                    ts_ms: node.last_heartbeat_ms,
                    total_mem_gb: node.memory.total_gb.max(node.hardware.total_mem_gb),
                    wired_gb: node.memory.wired_gb,
                    active_gb: node.memory.active_gb,
                    free_reclaimable_gb: node.memory.free_reclaimable_gb,
                    gpu_util_pct: node.gpu_util_pct,
                    memory: node.memory.clone(),
                    workers: node.workers.clone(),
                    hardware: Some(node.hardware.clone()),
                    disk_models: node.disk_models.clone(),
                };
                cluster.record_node_heartbeat_status(&node.node_id, status).await;
            }
            res.render(Json(json!({
                "ok": true,
                "node_id": node.node_id,
                "state": node.state,
                "cluster_epoch": state.topology_registry.current_epoch(),
            })));
        }
        Err((code, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::NOT_FOUND);
            render_error(res, sc, &msg, "node_heartbeat_error");
        }
    }
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
struct CordonRequest {
    #[serde(default = "default_true")]
    cordoned: bool,
}

fn default_true() -> bool {
    true
}

/// POST /v1/cluster/nodes/{id}/cordon — Stop scheduling new workloads onto a node (or uncordon).
#[handler]
pub async fn cordon_node(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let node_id = req.param::<String>("id").unwrap_or_default();
    let raw = req
        .payload_with_max_size(64 * 1024)
        .await
        .map_err(|_| StatusError::bad_request())?;
    let body: CordonRequest = if raw.is_empty() {
        CordonRequest { cordoned: true }
    } else {
        serde_json::from_slice(raw).map_err(|_| StatusError::bad_request())?
    };

    match state
        .topology_registry
        .set_cordoned(&node_id, body.cordoned)
        .await
    {
        Ok((node, snap)) => {
            if let Some(cluster) = state.cluster.as_ref() {
                cluster.set_node_schedulable(&node_id, !body.cordoned).await;
            }
            state.kdn_router.set_node_draining(&node_id, body.cordoned).await;
            res.render(Json(json!({
                "ok": true,
                "node_id": node.node_id,
                "state": node.state,
                "cluster_epoch": snap.cluster_epoch,
            })));
        }
        Err((code, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::NOT_FOUND);
            render_error(res, sc, &msg, "node_cordon_error");
        }
    }
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
struct DrainRequest {
    #[serde(default)]
    force: bool,
}

/// POST /v1/cluster/nodes/{id}/drain — Cordon node, stop new routes, and unload idle/managed workers.
#[handler]
pub async fn drain_node(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let node_id = req.param::<String>("id").unwrap_or_default();
    let raw = req
        .payload_with_max_size(64 * 1024)
        .await
        .map_err(|_| StatusError::bad_request())?;
    let body: DrainRequest = if raw.is_empty() {
        DrainRequest::default()
    } else {
        serde_json::from_slice(raw).map_err(|_| StatusError::bad_request())?
    };

    match state.topology_registry.begin_drain(&node_id).await {
        Ok((node, snap)) => {
            let kdn_drained = state.kdn_router.set_node_draining(&node_id, true).await;
            let (evicted, remaining_active) = if let Some(cluster) = state.cluster.as_ref() {
                cluster.drain_node_workers(&node_id, body.force).await
            } else {
                (Vec::new(), 0)
            };
            res.render(Json(json!({
                "ok": true,
                "node_id": node.node_id,
                "state": node.state,
                "cluster_epoch": snap.cluster_epoch,
                "evicted_replicas": evicted,
                "kdn_replicas_drained": kdn_drained,
                "remaining_active_slots": remaining_active,
            })));
        }
        Err((code, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::NOT_FOUND);
            render_error(res, sc, &msg, "node_drain_error");
        }
    }
    Ok(())
}

/// POST /v1/cluster/nodes/{id}/leave — Gracefully remove a node from the cluster topology & scheduler.
#[handler]
pub async fn leave_node(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let node_id = req.param::<String>("id").unwrap_or_default();
    let raw = req
        .payload_with_max_size(64 * 1024)
        .await
        .map_err(|_| StatusError::bad_request())?;
    let body: NodeLeavePayload = if raw.is_empty() {
        NodeLeavePayload::default()
    } else {
        serde_json::from_slice(raw).map_err(|_| StatusError::bad_request())?
    };

    let evicted = if let Some(cluster) = state.cluster.as_ref() {
        cluster.remove_dynamic_node(&node_id, body.force).await
    } else {
        Vec::new()
    };
    state.kdn_router.set_node_draining(&node_id, true).await;

    match state.topology_registry.leave_node(&node_id).await {
        Ok(snap) => {
            res.render(Json(json!({
                "ok": true,
                "node_id": node_id,
                "reason": body.reason,
                "evicted_replicas": evicted,
                "cluster_epoch": snap.cluster_epoch,
                "remaining_nodes": snap.nodes.len(),
            })));
        }
        Err((code, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::NOT_FOUND);
            render_error(res, sc, &msg, "node_leave_error");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use salvo::prelude::*;
    use serde_json::{json, Value};
    use tokio::sync::{broadcast, mpsc, oneshot, RwLock};

    use crate::cluster::node_agent::{
        build_node_agent_router, DiskModelRecord, HardwareFingerprint, MemoryTelemetry,
        NodeAgentConfig, NodeAgentRuntime, NodeJoinPayload, StartWorkerRequest, WorkerHandle,
        WorkerInfo,
    };
    use crate::cluster::policy::{ClusterConfig, ModelPolicy};
    use crate::cluster::{ClusterScheduler, ClusterTopologyRegistry};
    use crate::inference::InferenceRequest;
    use crate::server_config::ServerConfig;
    use crate::state::AppState;
    use crate::types::ResponseStore;

    #[tokio::test]
    async fn dynamic_node_join_singleflight_load_cordon_drain_and_leave() {
        let spawn_count = Arc::new(AtomicUsize::new(0));
        let spawn_count_cb = Arc::clone(&spawn_count);

        // Mock ominix-node daemon
        let node_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let node_rt = Arc::new(NodeAgentRuntime::with_hooks(
            NodeAgentConfig {
                node_id: "dyn-mac-05".into(),
                advertise_host: "127.0.0.1".into(),
                port_range_start: 0,
                port_range_end: 0,
                total_mem_gb: Some(256.0),
                hard_wired_gb: 200.0,
                token: None,
            },
            Arc::new(|workers: &[WorkerInfo]| {
                let extra: f64 = workers.iter().map(|w| w.est_wired_gb).sum();
                MemoryTelemetry {
                    total_gb: 256.0,
                    wired_gb: 80.0 + extra,
                    active_gb: 30.0,
                    free_reclaimable_gb: 146.0 - extra,
                    ..MemoryTelemetry::default()
                }
            }),
            Some(Arc::new(
                move |_wid: String, port: u16, _req: StartWorkerRequest| {
                    let counter = Arc::clone(&spawn_count_cb);
                    Box::pin(async move {
                        counter.fetch_add(1, Ordering::AcqRel);
                        let (stop_tx, stop_rx) = oneshot::channel::<()>();
                        #[handler]
                        async fn h_ok(res: &mut Response) {
                            res.render(Json(json!({"status": "ok"})));
                        }
                        let router = Router::new().push(Router::with_path("health").get(h_ok));
                        let join = tokio::spawn(async move {
                            tokio::time::sleep(Duration::from_millis(80)).await;
                            let acc = TcpListener::new(format!("127.0.0.1:{port}")).bind().await;
                            let srv = Server::new(acc);
                            tokio::select! {
                                _ = srv.serve(router) => {}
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
                },
            )),
        ));
        let node_acc = TcpListener::new(format!("127.0.0.1:{node_port}"))
            .bind()
            .await;
        let node_task = tokio::spawn(async move {
            Server::new(node_acc)
                .serve(build_node_agent_router(node_rt))
                .await;
        });
        tokio::time::sleep(Duration::from_millis(20)).await;

        // Start ClusterScheduler with ZERO static nodes!
        let sched = ClusterScheduler::new(ClusterConfig {
            nodes: vec![],
            models: vec![ModelPolicy {
                model_id: "Qwen4-35B-A3B".into(),
                enabled: true,
                aliases: vec![],
                modality: "llm".into(),
                endpoints: vec![],
                pinned: false,
                min_replicas: 0,
                max_replicas: 2,
                idle_ttl_secs: 600,
                min_resident_secs: 60,
                est_wired_gb: 24.0,
                tp_size: 1,
                launch_cmd: vec!["mock".into()],
                launch_env: HashMap::new(),
                health_path: "/health".into(),
                startup_timeout_secs: 10,
                max_slots: 4,
                scale_out_queue_depth: None,
                scale_out_sustain_ms: None,
                preferred_nodes: vec![],
                allowed_nodes: vec![],
                static_upstreams: vec![],
                is_primary_distributed: false,
                local_in_process: false,
                max_model_len: Some(262_144),
                max_output_tokens: None,
                supported_arch: vec!["mlx".into()],
                latency_class: None,
                kdn_profile_id: None,
                vision: false,
            }],
            ..ClusterConfig::default()
        });

        let (inf_tx, _inf_rx) = mpsc::channel::<InferenceRequest>(8);
        let (training_tx, _training_rx) = mpsc::channel(1);
        let (progress_tx, _) = broadcast::channel(1);
        let (download_tx, _download_rx) = mpsc::channel(1);
        let (download_progress_tx, _) = broadcast::channel(1);
        let state = AppState {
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
            topology_registry: Arc::new(ClusterTopologyRegistry::default()),
            ops: Arc::new(crate::ops::OpsEngine::default()),
        };

        let api_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let api_acc = TcpListener::new(format!("127.0.0.1:{api_port}"))
            .bind()
            .await;
        let api_task = tokio::spawn(async move {
            Server::new(api_acc)
                .serve(crate::router::build_router(state))
                .await;
        });
        tokio::time::sleep(Duration::from_millis(25)).await;

        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://127.0.0.1:{api_port}");

        // 1. Dynamically join `dyn-mac-05` with zero config edits!
        let join_resp: Value = http
            .post(format!("{base}/v1/cluster/nodes/join"))
            .json(&NodeJoinPayload {
                node_id: "dyn-mac-05".into(),
                agent_url: format!("http://127.0.0.1:{node_port}"),
                worker_host: Some("127.0.0.1".into()),
                token: None,
                roles: vec!["elastic".into()],
                dedicated_elastic: false,
                preference_penalty_gb: 0.0,
                port_range_start: 8014,
                port_range_end: 8080,
                soft_wired_gb: None,
                hard_wired_gb: Some(200.0),
                hardware: HardwareFingerprint {
                    arch: "mlx".into(),
                    chip: "Apple M5 Ultra".into(),
                    device_count: 1,
                    total_mem_gb: 256.0,
                    ..HardwareFingerprint::default()
                },
                memory: MemoryTelemetry {
                    total_gb: 256.0,
                    wired_gb: 80.0,
                    free_reclaimable_gb: 146.0,
                    ..MemoryTelemetry::default()
                },
                disk_models: vec![DiskModelRecord {
                    model_id: "Qwen4-35B-A3B".into(),
                    path: "/Users/Shared/models/Qwen4-35B-A3B".into(),
                    size_bytes: 22_000_000_000,
                    format: "mlx".into(),
                    context_window: Some(262_144),
                    has_vision: false,
                }],
                workers: vec![],
            })
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(join_resp["ok"], true);

        // 2. Fire 3 concurrent cold POST /v1/models/load requests -> Single-Flight spawns EXACTLY 1 worker!
        let mut futs = Vec::new();
        for _ in 0..3 {
            let c = http.clone();
            let u = format!("{base}/v1/models/load");
            futs.push(tokio::spawn(async move {
                c.post(u)
                    .json(&json!({"model": "Qwen4-35B-A3B"}))
                    .send()
                    .await
                    .unwrap()
                    .json::<Value>()
                    .await
                    .unwrap()
            }));
        }
        let mut coalesced_hits = 0usize;
        for f in futs {
            let res = f.await.unwrap();
            assert_eq!(res["ok"], true);
            assert_eq!(res["state"], "ready");
            if res["coalesced"] == true {
                coalesced_hits += 1;
            }
        }
        assert_eq!(
            spawn_count.load(Ordering::Acquire),
            1,
            "Single-Flight must coalesce 3 concurrent cold loads into 1 spawn"
        );
        assert!(coalesced_hits >= 1);

        // 3. Cordon -> Drain evicts the worker -> Leave removes node cleanly
        let cordon_resp: Value = http
            .post(format!("{base}/v1/cluster/nodes/dyn-mac-05/cordon"))
            .json(&json!({"cordoned": true}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(cordon_resp["state"], "cordoned");

        let drain_resp: Value = http
            .post(format!("{base}/v1/cluster/nodes/dyn-mac-05/drain"))
            .json(&json!({"force": false}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(drain_resp["state"], "draining");
        assert_eq!(drain_resp["evicted_replicas"].as_array().unwrap().len(), 1);

        let leave_resp: Value = http
            .post(format!("{base}/v1/cluster/nodes/dyn-mac-05/leave"))
            .json(&json!({"reason": "maintenance"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(leave_resp["ok"], true);
        assert_eq!(leave_resp["remaining_nodes"], 0);

        api_task.abort();
        node_task.abort();
    }
}

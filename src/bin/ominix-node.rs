//! `ominix-node` — Lightweight per-Mac worker manager daemon (ADR 0005 Phase 1).
//!
//! Exposes:
//! - `GET  /health`             — liveness probe
//! - `GET  /node/status`        — real macOS `vm_stat` wired/free GB + active worker table
//! - `POST /node/workers/start` — spawn isolated model worker process + poll `/health`
//! - `POST /node/workers/stop`  — gracefully stop a managed worker (`SIGTERM` -> `SIGKILL`)
//!
//! Configuration via environment variables (or CLI flags `--host`, `--port`, `--node-id`):
//! - `OMINIX_NODE_ID`            (default: short hostname)
//! - `OMINIX_NODE_HOST`          (default: `0.0.0.0`)
//! - `OMINIX_NODE_PORT`          (default: `8090`)
//! - `OMINIX_NODE_ADVERTISE_HOST`(default: `127.0.0.1` or `OMINIX_NODE_HOST` if concrete)
//! - `OMINIX_NODE_PORT_START`    (default: `8014`)
//! - `OMINIX_NODE_PORT_END`      (default: `8080`)
//! - `OMINIX_NODE_HARD_WIRED_GB` (default: `200.0`)
//! - `OMINIX_NODE_TOTAL_MEM_GB`  (optional override; defaults to `sysctl hw.memsize`)
//! - `OMINIX_NODE_TOKEN`         (optional Bearer auth token)

#[path = "../cluster/node_agent.rs"]
mod node_agent;

use std::sync::Arc;

use salvo::prelude::*;

use node_agent::{
    build_node_agent_router, discover_control_plane_udp, ControlPlaneClient, NodeAgentConfig,
    NodeAgentRuntime, NodeHeartbeatPayload, NodeLeavePayload,
};

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

#[tokio::main]
async fn main() -> eyre::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "ominix_node=info".into()),
        )
        .init();

    let args: Vec<String> = std::env::args().collect();

    let mut cfg = NodeAgentConfig::default();
    if let Some(id) = parse_arg(&args, "--node-id") {
        cfg.node_id = id;
    }
    if let Some(models_dir) = parse_arg(&args, "--models-dir") {
        if !models_dir.trim().is_empty() {
            std::env::set_var("OMINIX_MODELS_DIR", models_dir.trim());
        }
    }

    let listen_host = parse_arg(&args, "--host")
        .or_else(|| std::env::var("OMINIX_NODE_HOST").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "0.0.0.0".to_string());

    let listen_port: u16 = parse_arg(&args, "--port")
        .or_else(|| std::env::var("OMINIX_NODE_PORT").ok())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(8090);

    cfg.advertise_host = parse_arg(&args, "--advertise-host")
        .or_else(|| std::env::var("OMINIX_NODE_ADVERTISE_HOST").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| match listen_host.as_str() {
            "0.0.0.0" | "::" => "127.0.0.1".to_string(),
            h => h.to_string(),
        });

    if let Ok(v) = std::env::var("OMINIX_NODE_PORT_START") {
        if let Ok(p) = v.trim().parse::<u16>() {
            cfg.port_range_start = p;
        }
    }
    if let Ok(v) = std::env::var("OMINIX_NODE_PORT_END") {
        if let Ok(p) = v.trim().parse::<u16>() {
            cfg.port_range_end = p;
        }
    }
    if let Ok(v) = std::env::var("OMINIX_NODE_HARD_WIRED_GB") {
        if let Ok(g) = v.trim().parse::<f64>() {
            cfg.hard_wired_gb = g;
        }
    }
    if let Ok(v) = std::env::var("OMINIX_NODE_TOTAL_MEM_GB") {
        if let Ok(g) = v.trim().parse::<f64>() {
            cfg.total_mem_gb = Some(g);
        }
    }
    cfg.token = std::env::var("OMINIX_NODE_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let runtime = Arc::new(NodeAgentRuntime::new(cfg.clone()));
    let initial = runtime.status().await;

    tracing::info!(
        node_id = %cfg.node_id,
        listen = %format!("{listen_host}:{listen_port}"),
        wired_gb = format!("{:.1}", initial.wired_gb),
        free_reclaimable_gb = format!("{:.1}", initial.free_reclaimable_gb),
        total_mem_gb = format!("{:.1}", initial.total_mem_gb),
        hard_wired_gb = format!("{:.1}", cfg.hard_wired_gb),
        disk_models = initial.disk_models.len(),
        "Starting ominix-node daemon"
    );

    let router = build_node_agent_router(runtime.clone());
    let listen_addr = if listen_host.contains(':') && !listen_host.starts_with('[') {
        format!("[{listen_host}]:{listen_port}")
    } else {
        format!("{listen_host}:{listen_port}")
    };
    let acceptor = TcpListener::new(&listen_addr).bind().await;
    let server = Server::new(acceptor);

    let control_plane_url = parse_arg(&args, "--control-plane")
        .or_else(|| std::env::var("OMINIX_CONTROL_PLANE_URL").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let control_plane_token = std::env::var("OMINIX_CONTROL_PLANE_TOKEN")
        .or_else(|_| std::env::var("OMINIX_API_KEY"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let discovered_cp = if control_plane_url.is_none() {
        if let Ok(udp_target) = std::env::var("OMINIX_DISCOVERY_UDP_ADDR") {
            discover_control_plane_udp(udp_target.trim(), std::time::Duration::from_secs(2)).await
        } else {
            None
        }
    } else {
        None
    };
    let cp_url = control_plane_url.or(discovered_cp);

    let roles: Vec<String> = std::env::var("OMINIX_NODE_ROLES")
        .ok()
        .map(|r| {
            r.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let cp_client = ControlPlaneClient::new();
    let hb_task = if let Some(ref base_url) = cp_url {
        let join_payload = runtime.build_join_payload(listen_port, roles).await;
        match cp_client
            .join(base_url, control_plane_token.as_deref(), &join_payload)
            .await
        {
            Ok(_) => tracing::info!(control_plane = %base_url, node_id = %cfg.node_id, "Joined OminiX-API control plane"),
            Err(e) => tracing::warn!(control_plane = %base_url, error = %e, "Initial control plane join failed; will retry on heartbeat"),
        }
        let rt_hb = runtime.clone();
        let cp_hb = cp_client.clone();
        let url_hb = base_url.clone();
        let tok_hb = control_plane_token.clone();
        let nid_hb = cfg.node_id.clone();
        let interval_ms = std::env::var("OMINIX_HEARTBEAT_INTERVAL_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(2_000)
            .max(500);
        Some(tokio::spawn(async move {
            let mut tick = tokio::time::interval(std::time::Duration::from_millis(interval_ms));
            tick.tick().await;
            loop {
                tick.tick().await;
                let st = rt_hb.status().await;
                let hb = NodeHeartbeatPayload {
                    ts_ms: st.ts_ms,
                    memory: st.memory,
                    gpu_util_pct: st.gpu_util_pct,
                    workers: st.workers,
                    disk_models: Some(st.disk_models),
                    hardware: st.hardware,
                };
                if let Err(e) = cp_hb.heartbeat(&url_hb, tok_hb.as_deref(), &nid_hb, &hb).await {
                    tracing::debug!(error = %e, "Control plane heartbeat failed");
                }
            }
        }))
    } else {
        None
    };

    tokio::select! {
        _ = server.serve(router) => {}
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("Received shutdown signal; stopping managed workers");
        }
    }
    if let Some(h) = hb_task {
        h.abort();
    }
    runtime.shutdown_all_workers().await;
    if let Some(ref base_url) = cp_url {
        let _ = cp_client
            .leave(
                base_url,
                control_plane_token.as_deref(),
                &cfg.node_id,
                &NodeLeavePayload {
                    reason: Some("graceful_shutdown".into()),
                    force: false,
                },
            )
            .await;
    }
    Ok(())
}

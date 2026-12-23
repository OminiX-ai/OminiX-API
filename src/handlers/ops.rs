//! Versioned `/v1/ops/*` Control Plane REST + WebSocket APIs for the separate
//! Dashboard repository, plus Prometheus `GET /metrics` (PRD §1.5 & §1.7).

use std::time::Duration;

use salvo::prelude::*;
use salvo::websocket::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::render_error;
use crate::ops::{
    collect_telemetry_snapshot, execute_ops_tool, handle_natural_language_ops, list_ops_tools,
    render_prometheus, run_ops_loop_cycle_once, ApprovalStatus, OpsAgentRequest,
    OpsToolCallRequest, OPS_API_VERSION,
};
use crate::state::AppState;

use super::helpers::get_state;

/// GET /metrics — Prometheus text exposition (`text/plain; version=0.0.4`)
#[handler]
pub async fn prometheus_metrics(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let snap = collect_telemetry_snapshot(state).await;
    let body = render_prometheus(&snap);
    res.headers_mut().insert(
        salvo::http::header::CONTENT_TYPE,
        "text/plain; version=0.0.4; charset=utf-8".parse().unwrap(),
    );
    let _ = res.write_body(body);
    Ok(())
}

/// GET /v1/ops/version — Versioned Ops API contract manifest for independent Dashboard negotiation.
#[handler]
pub async fn ops_version(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    res.render(Json(json!({
        "api_version": OPS_API_VERSION,
        "service": "ominix-api",
        "version": crate::version::full_version(),
        "cluster_epoch": state.topology_registry.current_epoch(),
        "ops_loop": {
            "runtime": "octos",
            "octos_bin": state.ops.config.octos_bin,
            "octos_api_type": state.ops.config.octos_api_type,
            "enabled": state.ops.config.enabled,
            "primary_model": state.ops.config.primary_model,
            "escalation_model": state.ops.config.escalation_model,
            "auto_heal_tier1": state.ops.config.auto_heal_tier1,
            "oasp_socket": state.ops.config.oasp_socket,
        },
        "streams": [
            "/v1/ops/topology/stream",
            "/v1/ops/telemetry/stream",
            "/v1/ops/incidents/stream"
        ],
        "endpoints": [
            "/metrics",
            "/v1/ops/version",
            "/v1/ops/topology",
            "/v1/ops/telemetry",
            "/v1/ops/models",
            "/v1/ops/models/load",
            "/v1/ops/models/unload",
            "/v1/ops/incidents",
            "/v1/ops/approvals",
            "/v1/ops/audit",
            "/v1/ops/tools",
            "/v1/ops/tools/execute",
            "/v1/ops/mcp",
            "/v1/ops/agent/diagnose",
            "/v1/ops/agent/chat"
        ]
    })));
    Ok(())
}

/// GET /v1/ops/topology — Full global topology snapshot (nodes, pods, links, cluster_epoch).
#[handler]
pub async fn ops_topology(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let snap = state.topology_registry.snapshot().await;
    res.render(Json(snap));
    Ok(())
}

/// WS /v1/ops/topology/stream — Real-time topology stream for Dashboard map updates.
#[handler]
pub async fn ops_topology_stream(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?.clone();
    WebSocketUpgrade::new()
        .upgrade(req, res, |ws| handle_topology_ws(ws, state))
        .await
}

async fn handle_topology_ws(mut ws: WebSocket, state: AppState) {
    let mut rx = state.topology_registry.subscribe();
    let initial = state.topology_registry.snapshot().await;
    if ws
        .send(WsMessage::text(
            serde_json::to_string(&initial).unwrap_or_default(),
        ))
        .await
        .is_err()
    {
        return;
    }

    loop {
        tokio::select! {
            maybe_snap = rx.recv() => {
                match maybe_snap {
                    Ok(snap) => {
                        if ws.send(WsMessage::text(serde_json::to_string(&snap).unwrap_or_default())).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        let fresh = state.topology_registry.snapshot().await;
                        if ws.send(WsMessage::text(serde_json::to_string(&fresh).unwrap_or_default())).await.is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            maybe_in = ws.recv() => {
                match maybe_in {
                    Some(Ok(msg)) if msg.is_close() => break,
                    None | Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }
}

/// GET /v1/ops/telemetry — 4-layer observability snapshot (L1 hardware, L2 inference, L3 KDN, L4 OASP).
#[handler]
pub async fn ops_telemetry(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let snap = collect_telemetry_snapshot(state).await;
    res.render(Json(snap));
    Ok(())
}

/// WS /v1/ops/telemetry/stream — Real-time telemetry + OpsEvent stream for Dashboard.
#[handler]
pub async fn ops_telemetry_stream(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?.clone();
    WebSocketUpgrade::new()
        .upgrade(req, res, |ws| handle_telemetry_ws(ws, state))
        .await
}

async fn handle_telemetry_ws(mut ws: WebSocket, state: AppState) {
    let mut ev_rx = state.ops.subscribe_events();
    let mut tick = tokio::time::interval(Duration::from_secs(2));
    loop {
        tokio::select! {
            _ = tick.tick() => {
                let snap = collect_telemetry_snapshot(&state).await;
                let frame = json!({"kind": "telemetry", "payload": snap}).to_string();
                if ws.send(WsMessage::text(frame)).await.is_err() {
                    break;
                }
            }
            maybe_ev = ev_rx.recv() => {
                if let Ok(ev) = maybe_ev {
                    let frame = json!({"kind": "ops_event", "payload": ev}).to_string();
                    if ws.send(WsMessage::text(frame)).await.is_err() {
                        break;
                    }
                }
            }
            maybe_in = ws.recv() => {
                match maybe_in {
                    Some(Ok(msg)) if msg.is_close() => break,
                    None | Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }
}

/// GET /v1/ops/models — Unified multi-model / multi-modal catalog view for Dashboard heatmaps.
#[handler]
pub async fn ops_models(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    if let Some(cluster) = state.cluster.as_ref() {
        for entry in cluster.catalog_entries().await {
            state.model_catalog.upsert(entry).await;
        }
    }
    let catalog = state.model_catalog.list().await;
    let kdn = state.kdn_router.snapshot_json().await;
    res.render(Json(json!({
        "api_version": OPS_API_VERSION,
        "models": catalog,
        "kdn": kdn,
    })));
    Ok(())
}

#[derive(Debug, Deserialize)]
struct OpsModelLoadReq {
    #[serde(alias = "model")]
    model_id: String,
    #[serde(default)]
    node_id: Option<String>,
}

/// POST /v1/ops/models/load — Trigger Single-Flight on-demand model load from Dashboard.
#[handler]
pub async fn ops_model_load(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let body: OpsModelLoadReq = req.parse_json().await.map_err(|_| StatusError::bad_request())?;
    let result = execute_ops_tool(
        state,
        OpsToolCallRequest {
            tool: "model.load_on_node".into(),
            args: json!({"model_id": body.model_id, "node_id": body.node_id}),
            dry_run: false,
            actor: Some("dashboard".into()),
            approved_bypass: false,
        },
    )
    .await;
    if !result.ok {
        res.status_code(StatusCode::SERVICE_UNAVAILABLE);
    }
    res.render(Json(result));
    Ok(())
}

#[derive(Debug, Deserialize)]
struct OpsModelUnloadReq {
    #[serde(alias = "model")]
    model_id: String,
    #[serde(default)]
    node_id: Option<String>,
    #[serde(default)]
    force: bool,
}

/// POST /v1/ops/models/unload — Gracefully unload a model replica from Dashboard.
#[handler]
pub async fn ops_model_unload(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let body: OpsModelUnloadReq = req.parse_json().await.map_err(|_| StatusError::bad_request())?;
    let result = execute_ops_tool(
        state,
        OpsToolCallRequest {
            tool: "model.unload".into(),
            args: json!({"model_id": body.model_id, "node_id": body.node_id, "force": body.force}),
            dry_run: false,
            actor: Some("dashboard".into()),
            approved_bypass: false,
        },
    )
    .await;
    if !result.ok {
        res.status_code(StatusCode::BAD_REQUEST);
    }
    res.render(Json(result));
    Ok(())
}

/// GET /v1/ops/incidents — List Ops incidents & diagnosis timelines.
#[handler]
pub async fn ops_list_incidents(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    res.render(Json(json!({
        "api_version": OPS_API_VERSION,
        "incidents": state.ops.list_incidents().await,
    })));
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
struct ResolveReq {
    #[serde(default)]
    note: Option<String>,
}

/// POST /v1/ops/incidents/{id}/resolve — Mark an Ops incident resolved.
#[handler]
pub async fn ops_resolve_incident(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let id = req.param::<String>("id").unwrap_or_default();
    let raw = req
        .payload_with_max_size(64 * 1024)
        .await
        .map_err(|_| StatusError::bad_request())?;
    let body: ResolveReq = if raw.is_empty() {
        ResolveReq::default()
    } else {
        serde_json::from_slice(raw).map_err(|_| StatusError::bad_request())?
    };
    match state.ops.resolve_incident(&id, body.note).await {
        Some(inc) => res.render(Json(json!({"ok": true, "incident": inc}))),
        None => render_error(
            res,
            StatusCode::NOT_FOUND,
            &format!("incident '{id}' not found"),
            "incident_not_found",
        ),
    }
    Ok(())
}

/// GET /v1/ops/approvals — List Tier 2 human approval tickets.
#[handler]
pub async fn ops_list_approvals(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    res.render(Json(json!({
        "api_version": OPS_API_VERSION,
        "approvals": state.ops.list_approvals().await,
    })));
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
struct ApprovalDecisionReq {
    #[serde(default)]
    decided_by: Option<String>,
}

/// POST /v1/ops/approvals/{id}/approve — Approve and execute a pending Tier 2 mutation.
#[handler]
pub async fn ops_approve(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let id = req.param::<String>("id").unwrap_or_default();
    let raw = req
        .payload_with_max_size(64 * 1024)
        .await
        .map_err(|_| StatusError::bad_request())?;
    let body: ApprovalDecisionReq = if raw.is_empty() {
        ApprovalDecisionReq::default()
    } else {
        serde_json::from_slice(raw).map_err(|_| StatusError::bad_request())?
    };
    let decided_by = body.decided_by.unwrap_or_else(|| "operator".to_string());

    let Some(ticket) = state.ops.get_approval(&id).await else {
        render_error(
            res,
            StatusCode::NOT_FOUND,
            &format!("approval '{id}' not found"),
            "approval_not_found",
        );
        return Ok(());
    };
    if ticket.status != ApprovalStatus::Pending {
        render_error(
            res,
            StatusCode::CONFLICT,
            &format!("approval '{id}' is already {:?}", ticket.status),
            "approval_not_pending",
        );
        return Ok(());
    }

    let exec_result = execute_ops_tool(
        state,
        OpsToolCallRequest {
            tool: ticket.tool.clone(),
            args: ticket.args.clone(),
            dry_run: false,
            actor: Some(format!("approved-by:{decided_by}")),
            approved_bypass: true,
        },
    )
    .await;
    let final_status = if exec_result.ok {
        ApprovalStatus::Executed
    } else {
        ApprovalStatus::Failed
    };
    let updated = state
        .ops
        .update_approval(
            &id,
            final_status,
            decided_by,
            Some(serde_json::to_value(&exec_result).unwrap_or(Value::Null)),
        )
        .await;
    res.render(Json(json!({
        "ok": exec_result.ok,
        "approval": updated,
        "execution": exec_result,
    })));
    Ok(())
}

/// POST /v1/ops/approvals/{id}/reject — Reject a pending Tier 2 mutation.
#[handler]
pub async fn ops_reject(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let id = req.param::<String>("id").unwrap_or_default();
    let raw = req
        .payload_with_max_size(64 * 1024)
        .await
        .map_err(|_| StatusError::bad_request())?;
    let body: ApprovalDecisionReq = if raw.is_empty() {
        ApprovalDecisionReq::default()
    } else {
        serde_json::from_slice(raw).map_err(|_| StatusError::bad_request())?
    };
    let decided_by = body.decided_by.unwrap_or_else(|| "operator".to_string());
    match state
        .ops
        .update_approval(&id, ApprovalStatus::Rejected, decided_by, None)
        .await
    {
        Some(updated) => res.render(Json(json!({"ok": true, "approval": updated}))),
        None => render_error(
            res,
            StatusCode::NOT_FOUND,
            &format!("approval '{id}' not found"),
            "approval_not_found",
        ),
    }
    Ok(())
}

/// GET /v1/ops/audit — Query recent AIOps audit log entries.
#[handler]
pub async fn ops_audit(req: &mut Request, depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let limit = req.query::<usize>("limit").unwrap_or(100);
    res.render(Json(json!({
        "api_version": OPS_API_VERSION,
        "entries": state.ops.list_audit(limit).await,
    })));
    Ok(())
}

/// GET /v1/ops/tools — List typed Ops tools and Tier 0/1/2 guardrail metadata.
#[handler]
pub async fn ops_tools_list(res: &mut Response) {
    res.render(Json(json!({
        "api_version": OPS_API_VERSION,
        "tools": list_ops_tools(),
    })));
}

/// POST /v1/ops/tools/execute — Execute or dry-run a typed Ops tool (Tier 2 queues approval).
#[handler]
pub async fn ops_tools_execute(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let body: OpsToolCallRequest = req.parse_json().await.map_err(|_| StatusError::bad_request())?;
    let result = execute_ops_tool(state, body).await;
    if !result.ok {
        res.status_code(StatusCode::BAD_REQUEST);
    }
    res.render(Json(result));
    Ok(())
}

/// POST /v1/ops/agent/diagnose — Run one `octos` `OpsLoop` detect->diagnose->plan->act/propose cycle.
#[handler]
pub async fn ops_agent_diagnose(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let report = run_ops_loop_cycle_once(state).await;
    res.render(Json(json!({
        "api_version": OPS_API_VERSION,
        "report": report,
    })));
    Ok(())
}

/// POST /v1/ops/agent/chat — Natural-language AIOps orchestration calling local cluster Qwen4/DeepSeek.
#[handler]
pub async fn ops_agent_chat(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let body: OpsAgentRequest = req.parse_json().await.map_err(|_| StatusError::bad_request())?;
    let response = handle_natural_language_ops(state, body).await;
    res.render(Json(response));
    Ok(())
}

/// POST /v1/ops/mcp — MCP JSON-RPC 2.0 HTTP Tool Bridge so `octos` sessions and external
/// agents can discover (`tools/list`) and invoke (`tools/call`) Tier 0/1/2 Ops tools under guardrails.
#[handler]
pub async fn ops_mcp_bridge(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let body: Value = req.parse_json().await.map_err(|_| StatusError::bad_request())?;
    let id = body.get("id").cloned().unwrap_or(Value::Null);
    let method = body
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();

    let reply = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {
                    "name": "ominix-ops-mcp",
                    "version": crate::version::full_version()
                },
                "capabilities": {
                    "tools": {"listChanged": false}
                }
            }
        }),
        "tools/list" => {
            let tools: Vec<Value> = list_ops_tools()
                .into_iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": t.parameters_schema,
                        "annotations": {
                            "tier": t.tier.as_str(),
                            "readOnlyHint": t.tier == crate::ops::OpsToolTier::Tier0ReadOnly,
                            "destructiveHint": t.tier == crate::ops::OpsToolTier::Tier2ApprovalRequired
                        }
                    })
                })
                .collect();
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tools }
            })
        }
        "tools/call" => {
            let params = body.get("params").cloned().unwrap_or_else(|| json!({}));
            let tool_name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let dry_run = arguments
                .get("dry_run")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let tool_res = execute_ops_tool(
                state,
                OpsToolCallRequest {
                    tool: tool_name,
                    args: arguments,
                    dry_run,
                    actor: Some("octos-mcp".into()),
                    approved_bypass: false,
                },
            )
            .await;
            let text_payload = serde_json::to_string(&tool_res).unwrap_or_default();
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "isError": !tool_res.ok,
                    "content": [{"type": "text", "text": text_payload}],
                    "structuredContent": tool_res
                }
            })
        }
        other => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("MCP method not found: '{other}'")
            }
        }),
    };

    res.render(Json(reply));
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    use std::time::Duration;

    use salvo::prelude::*;
    use serde_json::{json, Value};
    use tokio::sync::{broadcast, mpsc, RwLock};

    use crate::backend::{BackendCapabilities, HttpOpenAiBackend, KdnRouter, ModelCatalog};
    use crate::cluster::node_agent::{HardwareFingerprint, MemoryTelemetry, NodeJoinPayload};
    use crate::cluster::ClusterTopologyRegistry;
    use crate::inference::InferenceRequest;
    use crate::ops::{OpsEngine, OpsLoopConfig};
    use crate::server_config::ServerConfig;
    use crate::state::AppState;
    use crate::types::ResponseStore;

    #[tokio::test]
    async fn ops_v1_apis_prometheus_tier2_approval_and_octos_opsloop_calling_local_qwen4() {
        // 1. Spawn a mock local Qwen4 server responding to OpsLoop chat completions with a structured JSON plan!
        #[handler]
        async fn mock_health(res: &mut Response) {
            res.render(Json(json!({
                "status": "ok",
                "engine": "qwen4-mlx",
                "model": "Qwen4-35B-A3B-oQ4e-mtp"
            })));
        }
        #[handler]
        async fn mock_chat(res: &mut Response) {
            let plan = json!({
                "root_cause": "Node ms004 wired memory crossed 175 GiB safety threshold; safe to inspect topology and cordon if needed.",
                "actions": [
                    {"tool": "node.inspect_hardware", "args": {"node_id": "ms004"}, "reason": "Verify memory headroom"},
                    {"tool": "node.drain_and_leave", "args": {"node_id": "ms004"}, "reason": "Propose high-risk drain for operator review"}
                ]
            })
            .to_string();
            res.render(Json(json!({
                "id": "chatcmpl-ops-qwen4",
                "object": "chat.completion",
                "created": 1,
                "model": "Qwen4-35B-A3B-oQ4e-mtp",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": plan},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90}
            })));
        }

        let llm_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let llm_router = Router::new()
            .push(Router::with_path("health").get(mock_health))
            .push(Router::with_path("v1/chat/completions").post(mock_chat));
        let llm_acc = TcpListener::new(format!("127.0.0.1:{llm_port}")).bind().await;
        let llm_task = tokio::spawn(async move {
            Server::new(llm_acc).serve(llm_router).await;
        });
        tokio::time::sleep(Duration::from_millis(20)).await;

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let kdn = Arc::new(KdnRouter::new());
        kdn.register_backend(Arc::new(HttpOpenAiBackend::new(
            "qwen4-local-0",
            "ms004",
            format!("http://127.0.0.1:{llm_port}"),
            None,
            vec!["Qwen4-35B-A3B-oQ4e-mtp".into()],
            false,
            BackendCapabilities::default(),
            client.clone(),
        )))
        .await;
        kdn.refresh_all_health_and_kv(None).await;

        let topo = Arc::new(ClusterTopologyRegistry::default());
        topo.join_node(NodeJoinPayload {
            node_id: "ms004".into(),
            agent_url: "http://127.0.0.1:18094".into(),
            worker_host: Some("127.0.0.1".into()),
            token: None,
            roles: vec!["qwen4".into()],
            dedicated_elastic: false,
            preference_penalty_gb: 0.0,
            port_range_start: 8030,
            port_range_end: 8060,
            soft_wired_gb: Some(185.0),
            hard_wired_gb: Some(200.0),
            hardware: HardwareFingerprint {
                arch: "mlx".into(),
                chip: "Apple M3 Ultra".into(),
                device_count: 1,
                total_mem_gb: 256.0,
                ..HardwareFingerprint::default()
            },
            memory: MemoryTelemetry {
                total_gb: 256.0,
                wired_gb: 182.0, // Crosses 175 GiB warning threshold!
                free_reclaimable_gb: 30.0,
                ..MemoryTelemetry::default()
            },
            disk_models: vec![],
            workers: vec![],
        })
        .await
        .unwrap();

        let (inf_tx, _inf_rx) = mpsc::channel::<InferenceRequest>(4);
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
            ascend_config: None,
            ascend_tts_backend: None,
            response_store: Arc::new(RwLock::new(ResponseStore::default())),
            responses_upstream: None,
            active_responses: Arc::new(AtomicUsize::new(0)),
            oasp_runtime: Arc::new(crate::handlers::oasp::OaspRuntime::default()),
            cluster: None,
            model_catalog: Arc::new(ModelCatalog::new()),
            kdn_router: kdn,
            topology_registry: topo,
            ops: Arc::new(OpsEngine::new(OpsLoopConfig {
                octos_bin: None, // Exercise direct KdnRouter HTTP failover path in this test
                ..OpsLoopConfig::default()
            })),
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
        tokio::time::sleep(Duration::from_millis(20)).await;

        let base = format!("http://127.0.0.1:{api_port}");

        // 1. GET /metrics exposes Prometheus text format
        let prom = client
            .get(format!("{base}/metrics"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(prom.contains("ominix_cluster_epoch"));
        assert!(prom.contains("ominix_node_wired_gib{node=\"ms004\"} 182.00"));

        // 2. GET /v1/ops/version & /v1/ops/telemetry
        let ver: Value = client
            .get(format!("{base}/v1/ops/version"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ver["api_version"], "v1");
        assert_eq!(ver["ops_loop"]["runtime"], "octos");
        assert_eq!(ver["ops_loop"]["primary_model"], "Qwen4-35B-A3B-oQ4e-mtp");

        // 3. Trigger octos OpsLoop diagnose cycle:
        //    - Detects ms004 wired_memory_pressure
        //    - Calls local cluster Qwen4 model
        //    - Auto-executes Tier 0 `node.inspect_hardware`
        //    - Blocks Tier 2 `node.drain_and_leave` behind human approval ticket!
        let diag: Value = client
            .post(format!("{base}/v1/ops/agent/diagnose"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let report = &diag["report"];
        assert_eq!(report["anomalies_detected"], 1);
        let card = &report["diagnoses"][0];
        assert_eq!(card["model_used"], "Qwen4-35B-A3B-oQ4e-mtp");
        assert_eq!(card["runtime"], "octos-opsloop/kdn");
        let executed = card["executed_actions"].as_array().unwrap();
        assert_eq!(executed.len(), 2);
        assert_eq!(executed[0]["tool"], "node.inspect_hardware");
        assert_eq!(executed[0]["status"], "executed");
        assert_eq!(executed[1]["tool"], "node.drain_and_leave");
        assert_eq!(executed[1]["status"], "approval_required");
        let approval_id = executed[1]["approval_id"].as_str().unwrap().to_string();

        // 4. Node ms004 is STILL in topology because Tier 2 requires explicit human approval!
        let topo_before: Value = client
            .get(format!("{base}/v1/ops/topology"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(topo_before["nodes"].as_array().unwrap().len(), 1);

        // 5. Operator approves Tier 2 ticket -> executes cleanly and removes ms004!
        let approved: Value = client
            .post(format!("{base}/v1/ops/approvals/{approval_id}/approve"))
            .json(&json!({"decided_by": "sre-alice"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(approved["ok"], true);
        assert_eq!(approved["approval"]["status"], "executed");

        let topo_after: Value = client
            .get(format!("{base}/v1/ops/topology"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(topo_after["nodes"].as_array().unwrap().len(), 0);

        // 6. Audit log captured every action
        let audit: Value = client
            .get(format!("{base}/v1/ops/audit"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(audit["entries"].as_array().unwrap().len() >= 3);

        api_task.abort();
        llm_task.abort();
    }
}

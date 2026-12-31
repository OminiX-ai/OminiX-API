//! Transport-agnostic OASP/1.0-draft JSON-RPC 2.0 frame dispatcher shared by
//! WebSocket (`/v1/oasp/ws`) and Unix Domain Socket (`unix://~/.ominix/oasp.sock`).

use std::collections::HashSet;
use std::time::Duration;

use oasp_sdk::{OaspErrorCode, DEFAULT_PROFILES, OASP_PROTOCOL_VERSION};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::backend::ModelModality;
use crate::state::AppState;

use super::ctx::{
    handle_ctx_anchor_drop, handle_ctx_anchor_prefetch, handle_ctx_anchors, handle_ctx_drop,
    handle_ctx_fork, handle_ctx_hint, handle_ctx_inspect, handle_ctx_pin, handle_ctx_unpin,
};
use super::group::{
    handle_group_cancel, handle_group_create, handle_group_seal, handle_group_status,
};
use super::runtime::build_oasp_engine_state;
use super::task::{
    handle_task_attach, handle_task_cancel, handle_task_reprioritize, handle_task_submit,
};
use super::types::{
    class_for_priority, rpc_err, rpc_ok, PrincipalContext, DEFAULT_ENGINE_STATE_INTERVAL_MS,
};

/// Core transport-agnostic OASP/1.0-draft JSON-RPC frame handler shared by UDS and WebSocket connections.
pub async fn handle_oasp_frame(
    text: &str,
    state: &AppState,
    principal: &PrincipalContext,
    out_tx: &mpsc::UnboundedSender<String>,
    state_push_task: &mut Option<tokio::task::JoinHandle<()>>,
) {
    let frame: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => {
            let _ = out_tx.send(rpc_err(
                Value::Null,
                OaspErrorCode::ParseError,
                format!("parse error: {e}"),
                None,
            ));
            return;
        }
    };

    let id = frame.get("id").cloned();
    let method = frame.get("method").and_then(Value::as_str).unwrap_or("");
    let params = frame.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "oasp/hello" => {
            handle_hello(state, principal, &params, id, out_tx, state_push_task).await;
        }

        "engine/state.get" => {
            let snap = build_oasp_engine_state(state).await;
            let _ = out_tx.send(rpc_ok(id.unwrap_or(Value::Null), snap));
        }

        "ctx.fork" | "ctx.create" => {
            let req_id = id.unwrap_or(Value::Null);
            let st = state.clone();
            let prin = principal.clone();
            let tx = out_tx.clone();
            tokio::spawn(async move {
                let res = handle_ctx_fork(&st, &prin, &params).await;
                let msg = match res {
                    Ok(val) => rpc_ok(req_id, val),
                    Err((code, err_msg)) => rpc_err(req_id, code, err_msg, None),
                };
                let _ = tx.send(msg);
            });
        }

        "ctx.inspect" => {
            handle_ctx_inspect(state, principal, &params, id.unwrap_or(Value::Null), out_tx).await;
        }

        "ctx.pin" => {
            handle_ctx_pin(state, principal, &params, id.unwrap_or(Value::Null), out_tx).await;
        }

        "ctx.unpin" => {
            handle_ctx_unpin(state, principal, &params, id.unwrap_or(Value::Null), out_tx).await;
        }

        "ctx.hint" => {
            handle_ctx_hint(state, principal, &params, id, out_tx).await;
        }

        "ctx.drop" => {
            let req_id = id.unwrap_or(Value::Null);
            let st = state.clone();
            let prin = principal.clone();
            let tx = out_tx.clone();
            tokio::spawn(async move {
                handle_ctx_drop(st, prin, params, req_id, tx).await;
            });
        }

        "ctx.anchors" => {
            handle_ctx_anchors(state, principal, &params, id.unwrap_or(Value::Null), out_tx).await;
        }

        "ctx.anchor.prefetch" => {
            let req_id = id.unwrap_or(Value::Null);
            let st = state.clone();
            let prin = principal.clone();
            let tx = out_tx.clone();
            tokio::spawn(async move {
                handle_ctx_anchor_prefetch(&st, &prin, &params, req_id, &tx).await;
            });
        }

        "ctx.anchor.drop" => {
            handle_ctx_anchor_drop(state, principal, &params, id.unwrap_or(Value::Null), out_tx)
                .await;
        }

        "group.create" => {
            handle_group_create(state, principal, &params, id.unwrap_or(Value::Null), out_tx).await;
        }

        "group.seal" => {
            handle_group_seal(state, principal, &params, id.unwrap_or(Value::Null), out_tx).await;
        }

        "group.status" => {
            handle_group_status(state, principal, &params, id.unwrap_or(Value::Null), out_tx).await;
        }

        "group.cancel" => {
            let req_id = id.unwrap_or(Value::Null);
            let st = state.clone();
            let prin = principal.clone();
            let tx = out_tx.clone();
            tokio::spawn(async move {
                handle_group_cancel(st, prin, params, req_id, tx).await;
            });
        }

        "task.submit" => {
            let req_id = id.unwrap_or(Value::Null);
            let st = state.clone();
            let prin = principal.clone();
            let tx = out_tx.clone();
            tokio::spawn(async move {
                handle_task_submit(&st, &prin, params, req_id, tx).await;
            });
        }

        "task.reprioritize" => {
            handle_task_reprioritize(state, principal, &params, id.unwrap_or(Value::Null), out_tx)
                .await;
        }

        "task.cancel" => {
            let req_id = id.unwrap_or(Value::Null);
            let st = state.clone();
            let prin = principal.clone();
            let tx = out_tx.clone();
            tokio::spawn(async move {
                handle_task_cancel(st, prin, params, req_id, tx).await;
            });
        }

        "task.attach" => {
            handle_task_attach(state, principal, &params, id.unwrap_or(Value::Null), out_tx).await;
        }

        _ => {
            if let Some(req_id) = id {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::MethodNotFound,
                    format!("method not found: '{method}'"),
                    None,
                ));
            }
        }
    }
}

async fn handle_hello(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    id: Option<Value>,
    out_tx: &mpsc::UnboundedSender<String>,
    state_push_task: &mut Option<tokio::task::JoinHandle<()>>,
) {
    let requested: Vec<String> = params
        .get("profiles")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let accepted: Vec<&str> = if requested.is_empty() {
        DEFAULT_PROFILES.to_vec()
    } else {
        DEFAULT_PROFILES
            .iter()
            .copied()
            .filter(|p| requested.iter().any(|r| r == p))
            .collect()
    };
    let interval_ms = params
        .pointer("/telemetry/engine_state_interval_ms")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_ENGINE_STATE_INTERVAL_MS);
    if interval_ms > 0 && state_push_task.is_none() {
        let st_push = state.clone();
        let tx_push = out_tx.clone();
        let dur = Duration::from_millis(interval_ms.clamp(100, 10_000));
        *state_push_task = Some(tokio::spawn(async move {
            let mut tick = tokio::time::interval(dur);
            tick.tick().await;
            loop {
                tick.tick().await;
                let snap = build_oasp_engine_state(&st_push).await;
                let notif = json!({
                    "jsonrpc": "2.0",
                    "method": "engine/state",
                    "params": snap,
                });
                if tx_push.send(notif.to_string()).is_err() {
                    break;
                }
            }
        }));
    }

    let eng_state = build_oasp_engine_state(state).await;
    let epoch = eng_state
        .get("engine_epoch_id")
        .and_then(Value::as_str)
        .unwrap_or(&state.oasp_runtime.engine_epoch_id)
        .to_string();

    let mut models = Vec::new();
    let mut seen_models = HashSet::new();

    if let Some(cluster) = state.cluster.as_ref() {
        for adv in cluster.model_advertisements().await {
            seen_models.insert(adv.model_id.clone());
            let oasp_mod = if adv.vision && adv.modality.eq_ignore_ascii_case("llm") {
                oasp_sdk::Modality::Vlm
            } else {
                ModelModality::parse(&adv.modality).to_oasp_modality()
            };
            let mut m_json = json!({
                "id": adv.model_id,
                "modality": oasp_mod,
                "state": adv.state,
                "vision": adv.vision,
                "replicas": adv.replicas,
                "max_replicas": adv.max_replicas,
                "pinned": adv.pinned,
                "est_wired_gb": adv.est_wired_gb,
                "tp_size": adv.tp_size,
                "kv_tiers": ["l1", "l1.5", "l2"],
                "preemption_modes": ["pause_in_slot"],
                "supports_constraints": ["json_object", "json_schema"],
            });
            if let Some(ctx) = adv.max_model_len {
                m_json["context_window"] = json!(ctx);
            }
            if let Some(mout) = adv.max_output_tokens {
                m_json["max_output_tokens"] = json!(mout);
            }
            models.push(m_json);
        }
    }

    let (kdn_snaps, _) = state.kdn_router.snapshots().await;
    for r in kdn_snaps.into_iter().filter(|r| r.healthy && !r.draining) {
        for mid in r.models {
            if seen_models.insert(mid.clone()) {
                let oasp_mod = if r.vision {
                    oasp_sdk::Modality::Vlm
                } else {
                    oasp_sdk::Modality::Llm
                };
                let mut m_json = json!({
                    "id": mid,
                    "modality": oasp_mod,
                    "state": "loaded",
                    "vision": r.vision,
                    "kv_tiers": ["l1", "l1.5", "l2"],
                    "preemption_modes": ["pause_in_slot"],
                    "supports_constraints": ["json_object", "json_schema"],
                });
                if let Some(ctx) = r.context_window {
                    m_json["context_window"] = json!(ctx);
                }
                if let Some(mout) = r.max_output_tokens {
                    m_json["max_output_tokens"] = json!(mout);
                }
                models.push(m_json);
            }
        }
    }

    if let Some(replicas) = eng_state.get("replicas").and_then(Value::as_array) {
        for r in replicas {
            let ctx_win = r.get("context_window").and_then(Value::as_u64);
            if let Some(ms) = r.get("models").and_then(Value::as_array) {
                for m in ms {
                    if let Some(mid) = m.as_str() {
                        if seen_models.insert(mid.to_string()) {
                            let mut entry = json!({
                                "id": mid,
                                "modality": "llm",
                                "state": "loaded",
                                "kv_tiers": ["l1", "l1.5", "l2"],
                                "preemption_modes": ["pause_in_slot"],
                            });
                            if let Some(win) = ctx_win {
                                entry["context_window"] = json!(win);
                            }
                            models.push(entry);
                        }
                    }
                }
            }
        }
    }

    if let Some(base_url) = crate::handlers::robotics::imagewam_upstream_url() {
        for m in crate::handlers::robotics::probe_imagewam_models(&base_url).await {
            if let Some(mid) = m.get("id").and_then(Value::as_str) {
                if seen_models.insert(mid.to_string()) {
                    models.push(json!({
                        "id": mid,
                        "modality": "wam",
                        "state": m.get("state").and_then(Value::as_str).unwrap_or("loaded"),
                        "backend": "imagewam-mlx",
                        "backbone": m.get("backbone").cloned().unwrap_or(Value::Null),
                        "action_dim": m.get("action_dim").and_then(Value::as_u64).unwrap_or(14),
                        "action_horizon": m.get("action_horizon").and_then(Value::as_u64).unwrap_or(16),
                        "quant": m.get("quant").and_then(Value::as_str).unwrap_or("q8"),
                        "default_class": "control",
                        "endpoints": ["/v1/oasp/ws", "/v1/robotics/predict_action", "/v1/robotics/encode_prompt"],
                    }));
                }
            }
        }
    }

    if let Some(base_url) = crate::handlers::video::h3_upstream_url() {
        let loaded = crate::handlers::video::probe_h3_health(&base_url).await;
        if loaded || crate::handlers::video::h3_configured() {
            if seen_models.insert("minimax-h3".to_string()) {
                models.push(json!({
                    "id": "minimax-h3",
                    "modality": "video",
                    "state": if loaded { "loaded" } else { "on_demand" },
                    "backend": "minimax-h3-mlx",
                    "tp_size": 4,
                    "default_class": "batch",
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["video", "audio"],
                    "endpoints": ["/v1/oasp/ws", "/v1/videos/generations", "/v1/videos/files/{path}"],
                }));
            }
        }
    }

    if crate::handlers::video::magi2_configured() {
        if seen_models.insert("magi-2".to_string()) {
            let loaded = match crate::handlers::video::magi2_upstream_url() {
                Some(u) => crate::handlers::video::probe_magi2_health(&u).await,
                None => false,
            };
            models.push(json!({
                "id": "magi-2",
                "modality": "video",
                "state": if loaded { "loaded" } else { "on_demand" },
                "backend": "magi2-mlx",
                "tp_size": 4,
                "default_class": "batch",
                "input_modalities": ["text", "image", "audio", "video"],
                "output_modalities": ["video", "audio"],
                "endpoints": ["/v1/oasp/ws", "/v1/videos/generations", "/v1/videos/files/{path}"],
            }));
        }
    }

    if let Some(base_url) = crate::handlers::search::searxng_upstream_url() {
        if crate::handlers::search::probe_searxng_health(&base_url).await {
            if seen_models.insert("searxng".to_string()) {
                models.push(json!({
                    "id": "searxng",
                    "modality": "search",
                    "state": "loaded",
                    "backend": "searxng",
                    "default_class": "agent",
                    "endpoints": ["/v1/oasp/ws", "/v1/search", "/v1/search/searxng"],
                }));
            }
        }
    }

    if let Some(base_url) = crate::handlers::search::agent_reach_upstream_url() {
        if let Some(channels) = crate::handlers::search::probe_agent_reach_health(&base_url).await {
            if seen_models.insert("agent-reach".to_string()) {
                models.push(json!({
                    "id": "agent-reach",
                    "modality": "agent_search",
                    "state": "loaded",
                    "backend": "agent-reach-api",
                    "channels": channels,
                    "default_class": "agent",
                    "endpoints": [
                        "/v1/oasp/ws",
                        "/v1/agent-reach/search",
                        "/v1/agent-reach/read",
                        "/v1/agent-reach/action",
                        "/v1/agent-reach/channels",
                        "/v1/agent-reach/doctor",
                        "/v1/agent-search"
                    ],
                }));
            }
        }
    }

    let _ = out_tx.send(rpc_ok(
        id.unwrap_or(Value::Null),
        json!({
            "protocol": OASP_PROTOCOL_VERSION,
            "engine_epoch_id": epoch,
            "principal_id": principal.id,
            "server": {"name": "ominix-api", "version": crate::version::full_version()},
            "accepted_profiles": accepted,
            "limits": {
                "replay_capacity_events": state.oasp_runtime.replay_capacity_events,
                "replay_ttl_ms": state.oasp_runtime.replay_ttl_ms,
                "idempotency_ttl_ms": state.oasp_runtime.idempotency_ttl_ms,
                "max_class": class_for_priority(principal.max_priority),
                "max_priority": principal.max_priority,
            },
            "models": models,
            "engine_state": eng_state,
        }),
    ));
}

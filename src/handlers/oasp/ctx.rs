//! OASP/1.0-draft Context Tree primitives (`ctx.fork`, `ctx.inspect`, `ctx.pin`,
//! `ctx.unpin`, `ctx.hint`, `ctx.drop`) aligned with `oasp_sdk::protocol`.

use oasp_sdk::OaspErrorCode;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::backend::{extract_prefix_key_from_oasp, KdnRouteRequest};
use crate::cluster::AcquireOptions;
use crate::handlers::responses::{execute_responses_local, should_use_upstream};
use crate::state::AppState;

use super::types::{
    next_id, now_ms, parse_acl_share_with, rpc_err, rpc_ok, ContextRecord, PrincipalContext,
};

pub(super) async fn handle_ctx_inspect(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let raw_ctx_id = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
    let ctx_id = state.oasp_runtime.resolve_ctx_id(raw_ctx_id).await;
    let rec = state.oasp_runtime.contexts.read().await.get(&ctx_id).cloned();
    let msg = match rec {
        Some(r) => {
            if !principal.can_access(&r.owner_principal, &r.shared_with) {
                rpc_err(
                    req_id,
                    OaspErrorCode::PermissionDenied,
                    format!("permission denied for ctx_id '{ctx_id}'"),
                    None,
                )
            } else {
                rpc_ok(
                    req_id,
                    json!({
                        "ctx_id": r.ctx_id,
                        "parent_ctx_id": r.parent_ctx_id,
                        "owner_principal_id": r.owner_principal,
                        "model": r.model,
                        "token_count": r.token_count,
                        "tier": r.tier,
                        "replica_id": r.replica_id,
                        "pinned_until_ms": r.pinned_until_ms,
                        "children_count": r.children.len(),
                        "created_at_ms": r.created_at_ms,
                        "anchors": r.anchors,
                    }),
                )
            }
        }
        None => rpc_err(
            req_id,
            OaspErrorCode::ContextNotFound,
            format!("ctx_id '{ctx_id}' not found"),
            None,
        ),
    };
    let _ = out_tx.send(msg);
}

pub(super) async fn handle_ctx_pin(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let ctx_id = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
    let ttl_ms = params
        .get("ttl_ms")
        .and_then(Value::as_u64)
        .unwrap_or(120_000)
        .min(600_000);
    let tier = params.get("tier").and_then(Value::as_str).unwrap_or("l1");
    let until = now_ms().saturating_add(ttl_ms);

    let mut contexts = state.oasp_runtime.contexts.write().await;
    let msg = if let Some(rec) = contexts.get_mut(ctx_id) {
        if !principal.can_access(&rec.owner_principal, &rec.shared_with) {
            rpc_err(
                req_id,
                OaspErrorCode::PermissionDenied,
                format!("permission denied for ctx_id '{ctx_id}'"),
                None,
            )
        } else if rec.token_count > principal.max_pinned_tokens {
            rpc_err(
                req_id,
                OaspErrorCode::PermissionDenied,
                "pin exceeds principal max_pinned_tokens ceiling",
                None,
            )
        } else {
            rec.pinned_until_ms = Some(until);
            let anchor_id = rec.anchor_id.clone();
            let replica_id = rec.replica_id.clone();
            drop(contexts);
            if let Some(ref aid) = anchor_id {
                state.response_store.write().await.pin(aid, ttl_ms);
            }
            if let Some(cluster) = state.cluster.as_ref() {
                cluster
                    .register_ctx_pin(ctx_id.to_string(), replica_id.clone(), until)
                    .await;
            }
            if let Some(ascend) = state.ascend_cluster.clone() {
                let key = anchor_id.clone().unwrap_or_else(|| ctx_id.to_string());
                tokio::spawn(async move {
                    let _ = ascend.pin_engine_ctx(&key, ttl_ms).await;
                });
            }
            if let Some(backend) = state.kdn_router.get_backend(&replica_id).await {
                if backend.capabilities().supports_kv_pin {
                    let target_id = anchor_id.as_deref().unwrap_or(ctx_id);
                    let _ = backend.pin_context(target_id, ttl_ms).await;
                }
            }
            rpc_ok(
                req_id,
                json!({"ok": true, "ctx_id": ctx_id, "tier": tier, "pinned_until_ms": until}),
            )
        }
    } else {
        rpc_err(
            req_id,
            OaspErrorCode::ContextNotFound,
            format!("ctx_id '{ctx_id}' not found"),
            None,
        )
    };
    let _ = out_tx.send(msg);
}

pub(super) async fn handle_ctx_unpin(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let ctx_id = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
    let mut contexts = state.oasp_runtime.contexts.write().await;
    let msg = if let Some(rec) = contexts.get_mut(ctx_id) {
        if !principal.can_access(&rec.owner_principal, &rec.shared_with) {
            rpc_err(
                req_id,
                OaspErrorCode::PermissionDenied,
                format!("permission denied for ctx_id '{ctx_id}'"),
                None,
            )
        } else {
            rec.pinned_until_ms = None;
            let anchor_id = rec.anchor_id.clone();
            let replica_id = rec.replica_id.clone();
            drop(contexts);
            if let Some(ref aid) = anchor_id {
                state.response_store.write().await.unpin(aid);
            }
            if let Some(cluster) = state.cluster.as_ref() {
                cluster.remove_ctx_pin(ctx_id).await;
            }
            if let Some(ascend) = state.ascend_cluster.as_ref() {
                let key = anchor_id.as_deref().unwrap_or(ctx_id);
                ascend.unpin_engine_ctx(key, false).await;
            }
            if let Some(backend) = state.kdn_router.get_backend(&replica_id).await {
                if backend.capabilities().supports_kv_pin {
                    let target_id = anchor_id.as_deref().unwrap_or(ctx_id);
                    let _ = backend.unpin_context(target_id).await;
                }
            }
            rpc_ok(req_id, json!({"ok": true, "ctx_id": ctx_id}))
        }
    } else {
        rpc_err(
            req_id,
            OaspErrorCode::ContextNotFound,
            format!("ctx_id '{ctx_id}' not found"),
            None,
        )
    };
    let _ = out_tx.send(msg);
}

pub(super) async fn handle_ctx_hint(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    id: Option<Value>,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let ctx_id = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
    let hint_state = params.get("state").and_then(Value::as_str).unwrap_or("");
    let mut contexts = state.oasp_runtime.contexts.write().await;
    if let Some(rec) = contexts.get_mut(ctx_id) {
        if !principal.can_access(&rec.owner_principal, &rec.shared_with) {
            if let Some(req_id) = id {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::PermissionDenied,
                    format!("permission denied for ctx_id '{ctx_id}'"),
                    None,
                ));
            }
            return;
        }
        let prev_tier = rec.tier.clone();
        match hint_state {
            "tool_wait" => {
                if rec.tier == "l1" {
                    rec.tier = "l1.5".to_string();
                }
            }
            "prefetch" | "active" => {
                rec.tier = "l1".to_string();
            }
            "cold" => {
                rec.tier = "l2".to_string();
            }
            _ => {}
        }
        let cur_tier = rec.tier.clone();
        let anchor_id = rec.anchor_id.clone();
        let replica_id = rec.replica_id.clone();
        let token_count = rec.token_count;
        let eta_ms = params
            .get("eta_ms")
            .and_then(Value::as_u64)
            .unwrap_or(60_000)
            .min(600_000);
        drop(contexts);
        if let Some(ascend) = state.ascend_cluster.clone() {
            let key = anchor_id.unwrap_or_else(|| ctx_id.to_string());
            match hint_state {
                "tool_wait" | "prefetch" | "active" => {
                    tokio::spawn(async move {
                        let _ = ascend.pin_engine_ctx(&key, eta_ms).await;
                    });
                }
                "cold" => {
                    tokio::spawn(async move {
                        let _ = ascend.unpin_engine_ctx(&key, false).await;
                    });
                }
                _ => {}
            }
        }
        if prev_tier != cur_tier {
            let notif = json!({
                "jsonrpc": "2.0",
                "method": "kv/residency",
                "params": {
                    "ctx_id": ctx_id,
                    "replica_id": replica_id,
                    "prev_tier": prev_tier,
                    "tier": cur_tier,
                    "token_count": token_count,
                    "ts_ms": now_ms(),
                }
            });
            let _ = out_tx.send(notif.to_string());
        }
        if let Some(req_id) = id {
            let _ = out_tx.send(rpc_ok(
                req_id,
                json!({"ok": true, "ctx_id": ctx_id, "current_tier": cur_tier}),
            ));
        }
    } else if let Some(req_id) = id {
        let _ = out_tx.send(rpc_err(
            req_id,
            OaspErrorCode::ContextNotFound,
            format!("ctx_id '{ctx_id}' not found"),
            None,
        ));
    }
}

pub(super) async fn handle_ctx_drop(
    state: AppState,
    principal: PrincipalContext,
    params: Value,
    req_id: Value,
    out_tx: mpsc::UnboundedSender<String>,
) {
    let ctx_id = params
        .get("ctx_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let cascade = params
        .get("cascade")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let outcome = {
        let mut contexts = state.oasp_runtime.contexts.write().await;
        match contexts.get(&ctx_id) {
            None => Err((
                OaspErrorCode::ContextNotFound,
                format!("ctx_id '{ctx_id}' not found"),
            )),
            Some(r) if !principal.can_access(&r.owner_principal, &r.shared_with) => Err((
                OaspErrorCode::PermissionDenied,
                format!("permission denied for ctx_id '{ctx_id}'"),
            )),
            Some(_) => {
                let mut to_drop = vec![ctx_id.clone()];
                if cascade {
                    let mut idx = 0;
                    while idx < to_drop.len() {
                        if let Some(rec) = contexts.get(&to_drop[idx]) {
                            for ch in &rec.children {
                                if !to_drop.contains(ch) {
                                    to_drop.push(ch.clone());
                                }
                            }
                        }
                        idx += 1;
                    }
                }
                let mut anchors: Vec<(String, String)> = Vec::new();
                let mut freed = 0u64;
                for d in &to_drop {
                    if let Some(rec) = contexts.remove(d) {
                        freed = freed.saturating_add(rec.token_count);
                        if let Some(a) = rec.anchor_id {
                            anchors.push((a, rec.replica_id));
                        }
                    }
                }
                Ok((to_drop, anchors, freed))
            }
        }
    };

    match outcome {
        Err((code, msg)) => {
            let _ = out_tx.send(rpc_err(req_id, code, msg, None));
        }
        Ok((dropped_ids, anchors, freed_tokens)) => {
            if let Some(cluster) = state.cluster.as_ref() {
                for did in &dropped_ids {
                    cluster.remove_ctx_pin(did).await;
                }
            }
            if let Some(ascend) = state.ascend_cluster.as_ref() {
                for did in &dropped_ids {
                    ascend.unpin_engine_ctx(did, true).await;
                }
            }
            for (aid, rid) in anchors {
                state.response_store.write().await.remove(&aid);
                if let Some(ascend) = state.ascend_cluster.as_ref() {
                    ascend.unpin_engine_ctx(&aid, true).await;
                }
                if let Some(cluster) = state.cluster.as_ref() {
                    if let Some(up) = cluster.upstream_for_replica(&rid).await {
                        let _ = up.delete_id(&aid).await;
                    }
                }
                if let Some(backend) = state.kdn_router.get_backend(&rid).await {
                    let _ = backend.delete_response(&aid).await;
                } else if let Some(up) = state.responses_upstream.as_ref() {
                    let _ = up.delete_id(&aid).await;
                }
            }
            let _ = out_tx.send(rpc_ok(
                req_id,
                json!({
                    "deleted": true,
                    "dropped_ids": dropped_ids,
                    "freed_tokens_est": freed_tokens,
                }),
            ));
        }
    }
}

pub(super) async fn handle_ctx_fork(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
) -> Result<Value, (OaspErrorCode, String)> {
    let ikey = params
        .get("idempotency_key")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    if let Some(k) = ikey {
        if let Some(cached) = state
            .oasp_runtime
            .lookup_idempotent(&principal.id, "ctx", k)
            .await
        {
            return Ok(cached);
        }
    }

    let raw_parent = params
        .get("parent_ctx_id")
        .or_else(|| params.get("anchor_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let parent_ctx_id = match raw_parent {
        Some(p) => Some(state.oasp_runtime.resolve_ctx_id(&p).await),
        None => None,
    };
    let parent_rec = if let Some(ref pid) = parent_ctx_id {
        let found = state.oasp_runtime.contexts.read().await.get(pid).cloned();
        match found {
            None => {
                return Err((
                    OaspErrorCode::ContextNotFound,
                    format!("parent_ctx_id '{pid}' not found"),
                ));
            }
            Some(r) if !principal.can_access(&r.owner_principal, &r.shared_with) => {
                return Err((
                    OaspErrorCode::PermissionDenied,
                    format!("permission denied for parent_ctx_id '{pid}'"),
                ));
            }
            Some(r) => Some(r),
        }
    } else {
        None
    };

    let model = params
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| parent_rec.as_ref().map(|p| p.model.clone()))
        .unwrap_or_else(|| "default".to_string());
    let warm = params.get("warm").and_then(Value::as_str).unwrap_or("eager");
    let pin_ttl_ms = params.pointer("/pin/ttl_ms").and_then(Value::as_u64);
    let shared_with = parse_acl_share_with(params);

    let mut body = json!({
        "model": model,
        "generate": false,
        "store": true,
    });
    if let Some(items) = params.get("items").or_else(|| params.get("input")) {
        body["input"] = items.clone();
    }
    if let Some(inst) = params.get("instructions") {
        body["instructions"] = inst.clone();
    }
    if let Some(tools) = params.get("tools") {
        body["tools"] = tools.clone();
    }
    if let Some(effort) = params.get("reasoning_effort").and_then(Value::as_str) {
        body["reasoning"] = json!({"effort": effort});
    } else if let Some(r) = params.get("reasoning") {
        body["reasoning"] = r.clone();
    }
    if let Some(prev_anchor) = parent_rec.as_ref().and_then(|p| p.anchor_id.as_ref()) {
        body["previous_response_id"] = json!(prev_anchor);
    }
    if let Some(bounds) = params.get("semantic_boundaries") {
        body["x_ominix_cache"]["semantic_boundaries"] = bounds.clone();
    }
    if let Some(auto) = params.get("semantic_auto") {
        body["x_ominix_cache"]["semantic_auto"] = auto.clone();
    }
    if let Some(ttl) = pin_ttl_ms {
        body["x_ominix_cache"]["pin_ttl_ms"] = json!(ttl);
    }

    let mut selected_replica_id: Option<String> = None;
    let (anchor_id, token_count, cached_tokens, tier, semantic_cp) = if warm == "none" {
        (None, 0u64, 0u64, "cold".to_string(), Value::Null)
    } else if let Some(cluster) = state
        .ascend_cluster
        .as_ref()
        .filter(|c| c.routes_model(&model))
    {
        let (rid, aid, in_tok, cached, tier, cp) = cluster
            .execute_oasp_ctx_fork(
                state,
                parent_rec.as_ref().and_then(|p| p.anchor_id.as_deref()),
                parent_rec.as_ref().map(|p| p.replica_id.as_str()),
                &body,
                warm,
            )
            .await
            .map_err(|(code, msg)| {
                let ec = match code {
                    -32010 => OaspErrorCode::ContextNotFound,
                    -32602 => OaspErrorCode::InvalidParams,
                    _ => OaspErrorCode::UpstreamError,
                };
                (ec, msg)
            })?;
        selected_replica_id = Some(rid);
        (aid, in_tok, cached, tier, cp)
    } else if let Some(cluster) = state
        .cluster
        .as_ref()
        .filter(|_| true)
    {
        if cluster.routes_model(&model).await {
            let prefix_key = extract_prefix_key_from_oasp(params, parent_ctx_id.as_deref());
            let opts = AcquireOptions {
                prefix_key,
                preferred_replica_id: parent_rec.as_ref().map(|p| p.replica_id.clone()),
                strict_replica_pin: body.get("previous_response_id").is_some(),
                schedule_class: "interactive".to_string(),
                priority: 220,
            };
            let lease = cluster
                .acquire_replica(&model, opts, None)
                .await
                .map_err(|e| (OaspErrorCode::UpstreamError, e.to_string()))?;
            selected_replica_id = Some(lease.replica_id.clone());
            let up = lease.responses_upstream();
            let (status, val) = up
                .post_json(&body)
                .await
                .map_err(|(s, m)| {
                    (
                        if s == 404 {
                            OaspErrorCode::ContextNotFound
                        } else {
                            OaspErrorCode::UpstreamError
                        },
                        m,
                    )
                })?;
            drop(lease);
            extract_fork_response(status, val, warm, "cluster upstream ctx.fork failed")?
        } else {
            warm_via_kdn_upstream_or_local(
                state,
                &model,
                &body,
                params,
                parent_ctx_id.as_deref(),
                parent_rec.as_ref(),
                warm,
                &mut selected_replica_id,
            )
            .await?
        }
    } else {
        warm_via_kdn_upstream_or_local(
            state,
            &model,
            &body,
            params,
            parent_ctx_id.as_deref(),
            parent_rec.as_ref(),
            warm,
            &mut selected_replica_id,
        )
        .await?
    };

    let ctx_id = next_id("ctx");
    let replica_id = if let Some(rid) = selected_replica_id {
        rid
    } else if let Some(cluster) = state
        .ascend_cluster
        .as_ref()
        .filter(|c| c.routes_model(&model))
    {
        let (_, rep) = cluster
            .select_replica(parent_ctx_id.as_deref().or(Some(ctx_id.as_str())))
            .await;
        rep.id.clone()
    } else if state.responses_upstream.is_some() {
        "ds4f-0".to_string()
    } else if state.sglang_router.is_some() {
        "sglang-0".to_string()
    } else {
        "mlx-local-0".to_string()
    };
    let pinned_until_ms = pin_ttl_ms.map(|ttl| now_ms().saturating_add(ttl.min(600_000)));
    if let (Some(cluster), Some(until)) = (state.cluster.as_ref(), pinned_until_ms) {
        cluster
            .register_ctx_pin(ctx_id.clone(), replica_id.clone(), until)
            .await;
    }
    let mut anchors: Vec<Value> = semantic_cp
        .get("anchors")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if anchors.is_empty() {
        if let Some(bounds) = params.get("semantic_boundaries").and_then(Value::as_array) {
            for b in bounds {
                if let Some(bid) = b
                    .get("boundary_id")
                    .or_else(|| b.get("anchor_id"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let pos = b
                        .get("token_offset")
                        .or_else(|| b.get("prefix_token_estimate"))
                        .and_then(Value::as_u64)
                        .unwrap_or(token_count)
                        .min(token_count);
                    anchors.push(json!({
                        "boundary_id": bid,
                        "ctx_id": ctx_id,
                        "token_pos": pos,
                        "aligned_tokens": pos,
                        "kind": b.get("kind").cloned().unwrap_or(Value::Null),
                        "tier": b.get("tier").cloned().unwrap_or_else(|| json!(tier)),
                        "has_state": b.get("keep_state").and_then(Value::as_bool).unwrap_or(true),
                        "auto_detected": false,
                    }));
                }
            }
        }
    } else {
        for a in &mut anchors {
            if let Some(obj) = a.as_object_mut() {
                obj.insert("ctx_id".to_string(), json!(ctx_id));
            }
        }
    }
    let rec = ContextRecord {
        ctx_id: ctx_id.clone(),
        parent_ctx_id: parent_ctx_id.clone(),
        owner_principal: principal.id.clone(),
        shared_with,
        anchor_id,
        model: model.clone(),
        token_count,
        tier: tier.clone(),
        replica_id: replica_id.clone(),
        pinned_until_ms,
        created_at_ms: now_ms(),
        children: Vec::new(),
        anchors: anchors.clone(),
    };
    {
        let mut contexts = state.oasp_runtime.contexts.write().await;
        if let Some(ref pid) = parent_ctx_id {
            if let Some(parent) = contexts.get_mut(pid) {
                parent.children.push(ctx_id.clone());
            }
        }
        contexts.insert(ctx_id.clone(), rec);
    }
    state
        .oasp_runtime
        .register_anchors(&ctx_id, &anchors)
        .await;

    let mut out = json!({
        "ctx_id": ctx_id,
        "parent_ctx_id": parent_ctx_id,
        "owner_principal_id": principal.id,
        "model": model,
        "token_count": token_count,
        "cached_tokens": cached_tokens,
        "tier": tier,
        "replica_id": replica_id,
        "pinned_until_ms": pinned_until_ms,
        "deduplicated": false,
        "anchors": anchors,
    });
    if !semantic_cp.is_null() {
        out["semantic_checkpoint"] = semantic_cp;
    }
    if let Some(k) = ikey {
        state
            .oasp_runtime
            .store_idempotent(&principal.id, "ctx", k, &out)
            .await;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
async fn warm_via_kdn_upstream_or_local(
    state: &AppState,
    model: &str,
    body: &Value,
    params: &Value,
    parent_ctx_id: Option<&str>,
    parent_rec: Option<&ContextRecord>,
    warm: &str,
    selected_replica_id: &mut Option<String>,
) -> Result<(Option<String>, u64, u64, String, Value), (OaspErrorCode, String)> {
    if !state.kdn_router.is_empty().await && state.kdn_router.has_route_for_model(model).await {
        let route_req = KdnRouteRequest {
            model_id: model.to_string(),
            prefix_key: extract_prefix_key_from_oasp(params, parent_ctx_id),
            preferred_replica_id: parent_rec.map(|p| p.replica_id.clone()),
            strict_preferred: body.get("previous_response_id").is_some(),
            estimated_prompt_tokens: None,
            require_vision: false,
            link: None,
        };
        if let Ok(lease) = state.kdn_router.select_and_lease(&route_req).await {
            if lease.capabilities.supports_responses_api {
                *selected_replica_id = Some(lease.replica_id.clone());
                let (status, val) = lease.backend.responses_json(body.clone()).await.map_err(|e| {
                    (
                        if e.status == 404 {
                            OaspErrorCode::ContextNotFound
                        } else {
                            OaspErrorCode::UpstreamError
                        },
                        e.message,
                    )
                })?;
                drop(lease);
                return extract_fork_response(status, val, warm, "kdn upstream ctx.fork failed");
            }
        }
    }

    if let Some(up) = should_use_upstream(state, body) {
        let (status, val) = up.post_json(body).await.map_err(|(s, m)| {
            (
                if s == 404 {
                    OaspErrorCode::ContextNotFound
                } else {
                    OaspErrorCode::UpstreamError
                },
                m,
            )
        })?;
        return extract_fork_response(status, val, warm, "upstream ctx.fork failed");
    }

    let (val, _) = execute_responses_local(state, body).await.map_err(|(s, m)| {
        (
            if s == 404 {
                OaspErrorCode::ContextNotFound
            } else {
                OaspErrorCode::UpstreamError
            },
            m,
        )
    })?;
    let aid = val.get("id").and_then(Value::as_str).map(str::to_string);
    let in_tok = val
        .pointer("/usage/input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached = val
        .pointer("/usage/input_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cp = val
        .pointer("/usage/semantic_checkpoint")
        .cloned()
        .unwrap_or(Value::Null);
    Ok((aid, in_tok, cached, "l1".to_string(), cp))
}

fn extract_fork_response(
    status: u16,
    val: Value,
    warm: &str,
    default_err: &str,
) -> Result<(Option<String>, u64, u64, String, Value), (OaspErrorCode, String)> {
    if status != 200 {
        let code = if status == 404 {
            OaspErrorCode::ContextNotFound
        } else {
            OaspErrorCode::UpstreamError
        };
        let msg = val
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or(default_err)
            .to_string();
        return Err((code, msg));
    }
    let aid = val.get("id").and_then(Value::as_str).map(str::to_string);
    let in_tok = val
        .pointer("/usage/input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached = val
        .pointer("/usage/input_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let tier = if warm == "eager" {
        "l1".to_string()
    } else {
        val.pointer("/usage/kv_tier")
            .and_then(Value::as_str)
            .unwrap_or("cold")
            .to_string()
    };
    let cp = val
        .pointer("/usage/semantic_checkpoint")
        .cloned()
        .unwrap_or(Value::Null);
    Ok((aid, in_tok, cached, tier, cp))
}

/// Generic `ctx.anchors` RPC: list semantic boundary anchors visible to `principal`
/// (optionally filtered by `ctx_id`), combining gateway records with live native engine anchors.
pub(super) async fn handle_ctx_anchors(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let filter_ctx = params
        .get("ctx_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let mut anchors: Vec<Value> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    {
        let contexts = state.oasp_runtime.contexts.read().await;
        for rec in contexts.values() {
            if !principal.can_access(&rec.owner_principal, &rec.shared_with) {
                continue;
            }
            if let Some(fc) = filter_ctx {
                if rec.ctx_id != fc {
                    continue;
                }
            }
            for a in &rec.anchors {
                if let Some(bid) = a.get("boundary_id").and_then(Value::as_str) {
                    if seen.insert(bid.to_string()) {
                        anchors.push(a.clone());
                    }
                }
            }
        }
    }
    if let Some(ascend) = state.ascend_cluster.as_ref() {
        for a in ascend.list_engine_anchors(filter_ctx).await {
            if let Some(bid) = a.get("boundary_id").and_then(Value::as_str) {
                if seen.insert(bid.to_string()) {
                    anchors.push(a);
                }
            }
        }
    }
    // Also federate live anchors from MLX / KDN cluster backends (e.g. dsv41-serve pairA/pairB, glm54-serve, glm53-serve).
    if let Ok(client) = reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(1500))
        .build()
    {
        let backends = state.kdn_router.healthy_backends().await;
        for b in backends {
            let Some(base) = b.base_url() else { continue };
            let url = match filter_ctx {
                Some(fc) => format!("{}/v1/oasp/anchors?ctx_id={}", base.trim_end_matches('/'), fc),
                None => format!("{}/v1/oasp/anchors", base.trim_end_matches('/')),
            };
            if let Ok(resp) = client.get(&url).send().await {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        if let Some(arr) = val.get("anchors").and_then(Value::as_array) {
                            for a in arr {
                                if let Some(bid) = a.get("boundary_id").and_then(Value::as_str) {
                                    if seen.insert(bid.to_string()) {
                                        anchors.push(a.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let _ = out_tx.send(rpc_ok(req_id, json!({ "anchors": anchors })));
}

/// Generic `ctx.anchor.prefetch` RPC: promote a semantic anchor from L2/L1.5 back to L1 device KV.
pub(super) async fn handle_ctx_anchor_prefetch(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let t0 = std::time::Instant::now();
    let boundary_id = params
        .get("boundary_id")
        .or_else(|| params.get("anchor_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let raw_ctx_id = params
        .get("ctx_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let pin_ttl_ms = params.get("pin_ttl_ms").and_then(Value::as_u64);

    let resolved_cid = if let Some(ref cid) = raw_ctx_id {
        Some(state.oasp_runtime.resolve_ctx_id(cid).await)
    } else if let Some(ref bid) = boundary_id {
        state.oasp_runtime.anchor_index.read().await.get(bid).cloned()
    } else {
        None
    };

    if let Some(ref cid) = resolved_cid {
        if let Some(rec) = state.oasp_runtime.contexts.read().await.get(cid) {
            if !principal.can_access(&rec.owner_principal, &rec.shared_with) {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::PermissionDenied,
                    format!("permission denied for ctx_id '{cid}'"),
                    None,
                ));
                return;
            }
        }
    }

    if let Some(ascend) = state.ascend_cluster.as_ref() {
        let engine_cid = match resolved_cid.as_deref() {
            Some(cid) => {
                let aid = state
                    .oasp_runtime
                    .contexts
                    .read()
                    .await
                    .get(cid)
                    .and_then(|r| r.anchor_id.clone());
                aid.or_else(|| Some(cid.to_string()))
            }
            None => None,
        };
        if let Some(mut val) = ascend
            .prefetch_engine_anchor(boundary_id.as_deref(), engine_cid.as_deref(), pin_ttl_ms)
            .await
        {
            if let Some(ref cid) = resolved_cid {
                val["ctx_id"] = json!(cid);
            }
            let _ = out_tx.send(rpc_ok(req_id, val));
            return;
        }
    }

    // Also try MLX / KDN cluster backends (dsv41-serve / glm54-serve / glm53-serve) when present.
    if let Some(ref bid) = boundary_id {
        if let Ok(client) = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
        {
            let mut body = json!({ "boundary_id": bid });
            if let Some(ttl) = pin_ttl_ms {
                body["pin_ttl_ms"] = json!(ttl);
            }
            for b in state.kdn_router.healthy_backends().await {
                let Some(base) = b.base_url() else { continue };
                let url = format!("{}/v1/oasp/anchor/prefetch", base.trim_end_matches('/'));
                if let Ok(resp) = client.post(&url).json(&body).send().await {
                    if resp.status().is_success() {
                        if let Ok(mut val) = resp.json::<Value>().await {
                            if val.get("ok").and_then(Value::as_bool) == Some(true) {
                                if let Some(ref cid) = resolved_cid {
                                    val["ctx_id"] = json!(cid);
                                }
                                let _ = out_tx.send(rpc_ok(req_id, val));
                                return;
                            }
                        }
                    }
                }
            }
        }
    }

    let _ = out_tx.send(rpc_ok(
        req_id,
        json!({
            "ok": resolved_cid.is_some(),
            "boundary_id": boundary_id,
            "ctx_id": resolved_cid,
            "hydrated_chunks": 0,
            "hydrated_tokens": 0,
            "tier": if resolved_cid.is_some() { "l1" } else { "cold" },
            "elapsed_ms": t0.elapsed().as_millis() as u64,
        }),
    ));
}

/// Generic `ctx.anchor.drop` RPC: drop (and optionally unpin) a semantic boundary anchor.
pub(super) async fn handle_ctx_anchor_drop(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let boundary_id = params
        .get("boundary_id")
        .or_else(|| params.get("anchor_id"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let unpin = params
        .get("unpin")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let owner_cid = state.oasp_runtime.anchor_index.read().await.get(&boundary_id).cloned();
    if let Some(ref cid) = owner_cid {
        if let Some(rec) = state.oasp_runtime.contexts.read().await.get(cid) {
            if !principal.can_access(&rec.owner_principal, &rec.shared_with) {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::PermissionDenied,
                    format!("permission denied for boundary_id '{boundary_id}'"),
                    None,
                ));
                return;
            }
        }
    }

    let mut deleted = state
        .oasp_runtime
        .anchor_index
        .write()
        .await
        .remove(&boundary_id)
        .is_some();
    if let Some(ref cid) = owner_cid {
        if let Some(rec) = state.oasp_runtime.contexts.write().await.get_mut(cid) {
            rec.anchors
                .retain(|a| a.get("boundary_id").and_then(Value::as_str) != Some(boundary_id.as_str()));
        }
    }
    if let Some(ascend) = state.ascend_cluster.as_ref() {
        if ascend.drop_engine_anchor(&boundary_id, unpin).await {
            deleted = true;
        }
    }
    if !boundary_id.is_empty() {
        if let Ok(client) = reqwest::Client::builder()
            .timeout(std::time::Duration::from_millis(1500))
            .build()
        {
            let body = json!({ "boundary_id": boundary_id, "unpin": unpin });
            for b in state.kdn_router.healthy_backends().await {
                let Some(base) = b.base_url() else { continue };
                let url = format!("{}/v1/oasp/anchor/drop", base.trim_end_matches('/'));
                if let Ok(resp) = client.post(&url).json(&body).send().await {
                    if resp.status().is_success() {
                        if let Ok(val) = resp.json::<Value>().await {
                            if val.get("deleted").and_then(Value::as_bool) == Some(true) {
                                deleted = true;
                            }
                        }
                    }
                }
            }
        }
    }
    let _ = out_tx.send(rpc_ok(
        req_id,
        json!({
            "ok": true,
            "deleted": deleted,
            "boundary_id": boundary_id,
        }),
    ));
}

/// HTTP `GET /v1/oasp/anchors[?ctx_id=...]` — list registered semantic boundary anchors.
#[salvo::handler]
pub async fn oasp_anchors_http(
    req: &mut salvo::Request,
    depot: &mut salvo::Depot,
    res: &mut salvo::Response,
) -> Result<(), salvo::http::StatusError> {
    let state = crate::handlers::helpers::get_state(depot)?;
    let ctx_id = req.query::<String>("ctx_id");
    let (tx, mut rx) = mpsc::unbounded_channel();
    let params = match ctx_id {
        Some(c) => json!({ "ctx_id": c }),
        None => json!({}),
    };
    handle_ctx_anchors(state, &PrincipalContext::local_default(), &params, json!(1), &tx).await;
    if let Some(raw) = rx.recv().await {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            res.render(salvo::writing::Json(
                v.get("result").cloned().unwrap_or(json!({"anchors": []})),
            ));
            return Ok(());
        }
    }
    res.render(salvo::writing::Json(json!({"anchors": []})));
    Ok(())
}

/// HTTP `POST /v1/oasp/anchor/prefetch` — promote a semantic anchor from L2/L1.5 into L1 device KV.
#[salvo::handler]
pub async fn oasp_anchor_prefetch_http(
    req: &mut salvo::Request,
    depot: &mut salvo::Depot,
    res: &mut salvo::Response,
) -> Result<(), salvo::http::StatusError> {
    let state = crate::handlers::helpers::get_state(depot)?;
    let body: Value = req.parse_json().await.unwrap_or_else(|_| json!({}));
    let (tx, mut rx) = mpsc::unbounded_channel();
    handle_ctx_anchor_prefetch(state, &PrincipalContext::local_default(), &body, json!(1), &tx).await;
    if let Some(raw) = rx.recv().await {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            res.render(salvo::writing::Json(
                v.get("result").cloned().unwrap_or(v),
            ));
            return Ok(());
        }
    }
    res.render(salvo::writing::Json(json!({"ok": false})));
    Ok(())
}

/// HTTP `POST /v1/oasp/anchor/drop` — drop (and optionally unpin) a semantic anchor.
#[salvo::handler]
pub async fn oasp_anchor_drop_http(
    req: &mut salvo::Request,
    depot: &mut salvo::Depot,
    res: &mut salvo::Response,
) -> Result<(), salvo::http::StatusError> {
    let state = crate::handlers::helpers::get_state(depot)?;
    let body: Value = req.parse_json().await.unwrap_or_else(|_| json!({}));
    let (tx, mut rx) = mpsc::unbounded_channel();
    handle_ctx_anchor_drop(state, &PrincipalContext::local_default(), &body, json!(1), &tx).await;
    if let Some(raw) = rx.recv().await {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            res.render(salvo::writing::Json(
                v.get("result").cloned().unwrap_or(v),
            ));
            return Ok(());
        }
    }
    res.render(salvo::writing::Json(json!({"ok": false})));
    Ok(())
}

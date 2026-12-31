//! OASP/1.0-draft Task primitives (`task.submit`, `task.reprioritize`, `task.cancel`,
//! `task.attach`) aligned 100% with `oasp_sdk::protocol` & §13 error codes.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use oasp_sdk::OaspErrorCode;
use salvo::http::StatusCode;
use salvo::prelude::*;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::backend::{extract_prefix_key_from_oasp, KdnRouteRequest};
use crate::cluster::{AcquireOptions, AdmissionEventCallback, AdmissionStatus};
use crate::error::render_error;
use crate::handlers::helpers::get_state;
use crate::handlers::responses::should_use_upstream;
use crate::state::AppState;

use super::exec::{
    run_kdn_oasp_task, run_local_oasp_asr_task, run_local_oasp_task, run_local_oasp_tts_task,
    run_oasp_agent_search_task, run_oasp_search_task, run_oasp_video_task, run_oasp_wam_task,
    run_upstream_oasp_task,
};
use super::types::{
    class_default_priority, classify_upstream_error, next_id, parse_acl_share_with, rpc_err,
    rpc_ok, validate_output_constraint, PrincipalContext, TaskRecord, TaskSubscriber,
};

pub(super) async fn handle_task_reprioritize(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let tid = params
        .get("task_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let req_class = params.get("class").and_then(Value::as_str).unwrap_or("agent");
    let req_prio = params
        .get("priority")
        .and_then(Value::as_u64)
        .map(|p| p.min(255) as u8)
        .or_else(|| {
            params
                .get("class")
                .and_then(Value::as_str)
                .map(class_default_priority)
        });
    let Some(raw_prio) = req_prio else {
        let _ = out_tx.send(rpc_err(
            req_id,
            OaspErrorCode::InvalidParams,
            "priority or class is required",
            None,
        ));
        return;
    };
    let (eff_class, eff_prio, clamped) = principal.clamp_schedule(req_class, raw_prio);
    let check = {
        let mut tasks = state.oasp_runtime.tasks.write().await;
        match tasks.get_mut(&tid) {
            None => Err((
                OaspErrorCode::TaskNotFound,
                format!("task_id '{tid}' not found"),
            )),
            Some(rec) if !principal.can_access(&rec.owner_principal, &rec.shared_with) => Err((
                OaspErrorCode::PermissionDenied,
                format!("permission denied for task_id '{tid}'"),
            )),
            Some(rec) => {
                rec.priority = eff_prio;
                rec.class = eff_class.clone();
                Ok(rec.replica_id.clone())
            }
        }
    };
    let replica_id = match check {
        Ok(rid) => rid,
        Err((code, msg)) => {
            let _ = out_tx.send(rpc_err(req_id, code, msg, None));
            return;
        }
    };
    if let Some(ascend) = state.ascend_cluster.as_ref().filter(|c| {
        replica_id
            .as_deref()
            .is_some_and(|rid| c.replica_index_by_id(rid).is_some())
            || (state.cluster.is_none() && state.responses_upstream.is_none())
    }) {
        let _ = ascend
            .reprioritize_task(replica_id.as_deref(), &tid, eff_prio, Some(&eff_class))
            .await;
    } else if let Some(rid) = replica_id.as_deref() {
        if let Some(cluster) = state.cluster.as_ref() {
            if let Some(up) = cluster.upstream_for_replica(rid).await {
                let _ = up.reprioritize_task(&tid, eff_prio, Some(&eff_class)).await;
            }
        }
        if let Some(backend) = state.kdn_router.get_backend(rid).await {
            let _ = backend
                .reprioritize_task(&tid, eff_prio, Some(eff_class.clone()))
                .await;
        }
    } else if let Some(up) = state.responses_upstream.as_ref() {
        let _ = up.reprioritize_task(&tid, eff_prio, Some(&eff_class)).await;
    }
    state
        .oasp_runtime
        .emit_task_event(
            &tid,
            json!({
                "type": "task.reprioritized",
                "priority": eff_prio,
                "class": eff_class,
                "clamped": clamped,
            }),
        )
        .await;
    let _ = out_tx.send(rpc_ok(
        req_id,
        json!({
            "task_id": tid,
            "priority": eff_prio,
            "class": eff_class,
            "clamped": clamped,
            "updated": true,
        }),
    ));
}

pub(super) async fn handle_task_cancel(
    state: AppState,
    principal: PrincipalContext,
    params: Value,
    req_id: Value,
    out_tx: mpsc::UnboundedSender<String>,
) {
    let tid = params
        .get("task_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let reason = params
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or("client_cancelled")
        .to_string();

    let perm = {
        let tasks = state.oasp_runtime.tasks.read().await;
        match tasks.get(&tid) {
            None => Err((
                OaspErrorCode::TaskNotFound,
                format!("task_id '{tid}' not found"),
            )),
            Some(r) if !principal.can_access(&r.owner_principal, &r.shared_with) => Err((
                OaspErrorCode::PermissionDenied,
                format!("permission denied for task_id '{tid}'"),
            )),
            Some(_) => Ok(()),
        }
    };
    if let Err((code, msg)) = perm {
        let _ = out_tx.send(rpc_err(req_id, code, msg, None));
        return;
    }
    let _ = state.oasp_runtime.cancel_task(&state, &tid, &reason).await;
    let _ = out_tx.send(rpc_ok(req_id, json!({"task_id": tid, "cancelled": true})));
}

pub(super) async fn handle_task_attach(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let tid = params.get("task_id").and_then(Value::as_str).unwrap_or("");
    let after_seq = params.get("after_seq").and_then(Value::as_u64).unwrap_or(0);
    // Atomic subscribe-before-snapshot under a single write lock: zero gaps, zero duplicates!
    let attach_res = {
        let mut tasks = state.oasp_runtime.tasks.write().await;
        match tasks.get_mut(tid) {
            None => Err((
                OaspErrorCode::TaskNotFound,
                format!("task_id '{tid}' not found"),
                None,
            )),
            Some(rec) if !principal.can_access(&rec.owner_principal, &rec.shared_with) => Err((
                OaspErrorCode::PermissionDenied,
                format!("permission denied for task_id '{tid}'"),
                None,
            )),
            Some(rec) => {
                if rec.earliest_seq > 1 && after_seq.saturating_add(1) < rec.earliest_seq {
                    Err((
                        OaspErrorCode::ReplayCursorExpired,
                        format!(
                            "replay cursor after_seq={after_seq} expired (earliest retained seq={})",
                            rec.earliest_seq
                        ),
                        Some(json!({
                            "earliest_seq": rec.earliest_seq,
                            "latest_seq": rec.next_seq,
                        })),
                    ))
                } else {
                    let watermark = rec.next_seq;
                    rec.subscribers.push(TaskSubscriber {
                        tx: out_tx.clone(),
                        min_live_seq: watermark,
                    });
                    let missed: Vec<Value> = rec
                        .events
                        .iter()
                        .filter(|e| {
                            let s = e["seq"].as_u64().unwrap_or(0);
                            s > after_seq && s <= watermark
                        })
                        .cloned()
                        .collect();
                    Ok((rec.state.clone(), rec.earliest_seq, watermark, missed))
                }
            }
        }
    };
    match attach_res {
        Ok((cur_state, earliest_seq, latest_seq, missed)) => {
            let _ = out_tx.send(rpc_ok(
                req_id,
                json!({
                    "task_id": tid,
                    "state": cur_state,
                    "earliest_seq": earliest_seq,
                    "latest_seq": latest_seq,
                    "replayed": missed.len(),
                }),
            ));
            for ev in missed {
                let notif = json!({"jsonrpc": "2.0", "method": "task/event", "params": ev});
                let _ = out_tx.send(notif.to_string());
            }
        }
        Err((code, msg, data)) => {
            let _ = out_tx.send(rpc_err(req_id, code, msg, data));
        }
    }
}

pub(super) async fn handle_task_submit(
    state: &AppState,
    principal: &PrincipalContext,
    params: Value,
    req_id: Value,
    out_tx: mpsc::UnboundedSender<String>,
) {
    let ikey = params
        .get("idempotency_key")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(ref k) = ikey {
        if let Some(cached) = state
            .oasp_runtime
            .lookup_idempotent(&principal.id, "task", k)
            .await
        {
            let _ = out_tx.send(rpc_ok(req_id, cached));
            return;
        }
    }

    let raw_modality = params
        .get("modality")
        .and_then(Value::as_str)
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| {
            let m = params
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if m.starts_with("imagewam") {
                "wam".to_string()
            } else if m == "minimax-h3" || m == "h3" || m == "pi-h3" || crate::handlers::video::is_magi2_model(&m) {
                "video".to_string()
            } else if m == "searxng" {
                "search".to_string()
            } else if m == "agent-reach" || m == "agent-search" {
                "agent_search".to_string()
            } else {
                "llm".to_string()
            }
        });
    let modality = match raw_modality.as_str() {
        "robotics" | "world_action_model" | "world-action-model" => "wam".to_string(),
        "realtime_h3" | "h3" | "minimax-h3" | "magi-2" | "magi2" | "video_gen" => "video".to_string(),
        "searxng" | "web_search" => "search".to_string(),
        "agent_reach" | "agent-reach" | "agent-search" | "web_read" => "agent_search".to_string(),
        other => other.to_string(),
    };
    if !matches!(
        modality.as_str(),
        "llm" | "vlm" | "asr" | "tts" | "wam" | "video" | "search" | "agent_search"
    ) {
        let _ = out_tx.send(rpc_err(
            req_id,
            OaspErrorCode::UnsupportedModality,
            format!(
                "modality '{modality}' is not supported on this OASP worker (supported: 'llm', 'vlm', 'asr', 'tts', 'wam', 'video', 'search', 'agent_search')"
            ),
            None,
        ));
        return;
    }

    // Validate optional structured output constraint before reserving group/task state (-32031).
    if let Some(constraint) = params.pointer("/generation/output_constraint") {
        if let Err(err_msg) = validate_output_constraint(constraint) {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::ConstraintInvalid,
                err_msg,
                None,
            ));
            return;
        }
    }

    // Validate required multimodal payload before reserving group membership / task state.
    let asr_file = if modality == "asr" {
        let f = params
            .get("file")
            .or_else(|| params.get("audio"))
            .or_else(|| params.pointer("/input/file"))
            .or_else(|| params.pointer("/input/audio"))
            .or_else(|| params.pointer("/delta/file"))
            .or_else(|| params.pointer("/delta/audio"))
            .or_else(|| params.get("delta"))
            .or_else(|| params.get("input"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        match f {
            Some(v) => Some(v),
            None => {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::InvalidParams,
                    "modality 'asr' requires 'file' or 'audio' (base64 audio or URL/path)",
                    None,
                ));
                return;
            }
        }
    } else {
        None
    };

    let tts_text = if modality == "tts" {
        let t = params
            .get("text")
            .or_else(|| params.pointer("/input/text"))
            .or_else(|| params.pointer("/delta/text"))
            .or_else(|| params.get("input"))
            .or_else(|| params.get("delta"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        match t {
            Some(v) => Some(v),
            None => {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::InvalidParams,
                    "modality 'tts' requires 'text' or 'input' string",
                    None,
                ));
                return;
            }
        }
    } else {
        None
    };

    let wam_payload = if modality == "wam" {
        let src = params.get("input").filter(|v| v.is_object()).unwrap_or(&params);
        let mut obj = src.as_object().cloned().unwrap_or_default();
        if let Some(m) = params.get("model").and_then(Value::as_str) {
            obj.entry("model".to_string()).or_insert_with(|| json!(m));
        }
        for key in ["prompt", "proprio", "head_b64", "left_wrist_b64", "right_wrist_b64", "tiled_image_b64", "image_b64", "steps", "seed"] {
            if !obj.contains_key(key) {
                if let Some(v) = params.get(key) {
                    obj.insert(key.to_string(), v.clone());
                }
            }
        }
        let has_image = obj.contains_key("head_b64")
            || obj.contains_key("tiled_image_b64")
            || obj.contains_key("image_b64");
        if !has_image || !obj.contains_key("prompt") {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::InvalidParams,
                "modality 'wam' requires 'prompt' and camera image ('head_b64'+'left_wrist_b64'+'right_wrist_b64' or 'tiled_image_b64')",
                None,
            ));
            return;
        }
        Some(Value::Object(obj))
    } else {
        None
    };

    let video_payload = if modality == "video" {
        let src = params
            .get("input")
            .filter(|v| v.is_object())
            .unwrap_or(&params);
        let mut obj = src.as_object().cloned().unwrap_or_default();
        if let Some(m) = params.get("model").and_then(Value::as_str) {
            obj.entry("model".to_string()).or_insert_with(|| json!(m));
        }
        if !obj.contains_key("prompt") {
            if let Some(p) = params
                .get("prompt")
                .or_else(|| params.get("input").filter(|v| v.is_string()))
                .or_else(|| params.get("delta").filter(|v| v.is_string()))
            {
                obj.insert("prompt".to_string(), p.clone());
            }
        }
        for key in [
            "width",
            "height",
            "frames",
            "steps",
            "seed",
            "out_dir",
            "sr",
            "sr_mode",
            "upscale_w",
            "upscale_h",
            "decoder",
            "image",
            "image_b64",
            "image_path",
            "response_format",
            "resolution",
            "aspect_ratio",
            "seconds",
            "duration",
            "fps",
            "teacache",
            "sage_attn",
            "sol_keep",
            "solver",
            "upscale_ane",
            "interp_fps",
            "force_interp",
            "out_width",
            "out_height",
            "out_mp4",
            "cond_path",
            "reference_groups",
            "ref_groups",
            "yield_on_llm",
            "yield_max_s",
        ] {
            if !obj.contains_key(key) {
                if let Some(v) = params.get(key) {
                    obj.insert(key.to_string(), v.clone());
                }
            }
        }
        let has_prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        let has_cond = obj
            .get("cond_path")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if !has_prompt && !has_cond {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::InvalidParams,
                "modality 'video' requires non-empty 'prompt' string or 'cond_path'",
                None,
            ));
            return;
        }
        Some(Value::Object(obj))
    } else {
        None
    };

    let search_payload = if modality == "search" {
        let src = params
            .get("input")
            .filter(|v| v.is_object())
            .unwrap_or(&params);
        let mut obj = src.as_object().cloned().unwrap_or_default();
        if !obj.contains_key("q") && !obj.contains_key("query") {
            if let Some(q) = params
                .get("q")
                .or_else(|| params.get("query"))
                .or_else(|| params.get("input").filter(|v| v.is_string()))
                .or_else(|| params.get("delta").filter(|v| v.is_string()))
            {
                obj.insert("q".to_string(), q.clone());
            }
        }
        for key in [
            "categories",
            "language",
            "pageno",
            "time_range",
            "safesearch",
            "engines",
            "limit",
        ] {
            if !obj.contains_key(key) {
                if let Some(v) = params.get(key) {
                    obj.insert(key.to_string(), v.clone());
                }
            }
        }
        let has_q = obj
            .get("q")
            .or_else(|| obj.get("query"))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if !has_q {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::InvalidParams,
                "modality 'search' requires non-empty 'q' or 'query' string",
                None,
            ));
            return;
        }
        Some(Value::Object(obj))
    } else {
        None
    };

    let agent_search_req = if modality == "agent_search" {
        let src = params
            .get("input")
            .filter(|v| v.is_object())
            .unwrap_or(&params);
        let mut obj = src.as_object().cloned().unwrap_or_default();
        for key in ["op", "query", "url", "channel", "action", "params", "limit", "backend", "timeout"] {
            if !obj.contains_key(key) {
                if let Some(v) = params.get(key) {
                    obj.insert(key.to_string(), v.clone());
                }
            }
        }
        if !obj.contains_key("query") && !obj.contains_key("url") {
            if let Some(s) = params
                .get("input")
                .or_else(|| params.get("delta"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if s.starts_with("http://") || s.starts_with("https://") {
                    obj.insert("url".to_string(), json!(s));
                } else {
                    obj.insert("query".to_string(), json!(s));
                }
            }
        }
        let op = obj
            .remove("op")
            .and_then(|v| v.as_str().map(|s| s.trim().to_ascii_lowercase()))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if obj.contains_key("action") {
                    "action".to_string()
                } else if obj.contains_key("url") {
                    "read".to_string()
                } else {
                    "search".to_string()
                }
            });
        if !matches!(op.as_str(), "search" | "read" | "action" | "channels" | "doctor") {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::InvalidParams,
                format!("unsupported agent_search op '{op}' (expected: search, read, action, channels, doctor)"),
                None,
            ));
            return;
        }
        if op == "search"
            && !obj
                .get("query")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::InvalidParams,
                "modality 'agent_search' op 'search' requires non-empty 'query'",
                None,
            ));
            return;
        }
        if op == "read"
            && !obj
                .get("url")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::InvalidParams,
                "modality 'agent_search' op 'read' requires non-empty 'url'",
                None,
            ));
            return;
        }
        Some((op, Value::Object(obj)))
    } else {
        None
    };

    let group_id = params
        .get("group_id")
        .and_then(Value::as_str)
        .map(str::to_string);

    // Reserve membership slot atomically under group write lock; reject sealed/terminal groups with -32014!
    let task_id = next_id("tsk");
    let (group_ctx, group_default_sched, group_sem) = if let Some(ref gid) = group_id {
        let mut groups = state.oasp_runtime.groups.write().await;
        let Some(g) = groups.get_mut(gid) else {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::GroupNotFound,
                format!("group_id '{gid}' not found"),
                None,
            ));
            return;
        };
        if !principal.can_access(&g.owner_principal, &g.shared_with) {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::PermissionDenied,
                format!("permission denied for group_id '{gid}'"),
                None,
            ));
            return;
        }
        if g.sealed
            || g.state != "open"
            || g.expected_members.is_some_and(|n| g.task_ids.len() >= n)
        {
            let _ = out_tx.send(rpc_err(
                req_id,
                OaspErrorCode::GroupClosed,
                format!(
                    "group '{gid}' is closed (state='{}', sealed={})",
                    g.state, g.sealed
                ),
                None,
            ));
            return;
        }
        g.task_ids.push(task_id.clone());
        if g.expected_members.is_some_and(|n| g.task_ids.len() >= n) {
            g.sealed = true;
            g.state = "sealed".to_string();
        }
        (
            g.shared_ctx_id.clone(),
            g.default_schedule.clone(),
            g.semaphore.clone(),
        )
    } else {
        (None, None, None)
    };

    let ctx_id = params
        .get("ctx_id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or(group_ctx);

    let ctx_id = match ctx_id {
        Some(raw) => Some(state.oasp_runtime.resolve_ctx_id(&raw).await),
        None => None,
    };

    let ctx_rec = if let Some(ref cid) = ctx_id {
        let found = state.oasp_runtime.contexts.read().await.get(cid).cloned();
        match found {
            None => {
                if let Some(ref gid) = group_id {
                    if let Some(g) = state.oasp_runtime.groups.write().await.get_mut(gid) {
                        g.task_ids.retain(|t| t != &task_id);
                    }
                }
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::ContextNotFound,
                    format!("ctx_id '{cid}' not found"),
                    None,
                ));
                return;
            }
            Some(r) if !principal.can_access(&r.owner_principal, &r.shared_with) => {
                if let Some(ref gid) = group_id {
                    if let Some(g) = state.oasp_runtime.groups.write().await.get_mut(gid) {
                        g.task_ids.retain(|t| t != &task_id);
                    }
                }
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::PermissionDenied,
                    format!("permission denied for ctx_id '{cid}'"),
                    None,
                ));
                return;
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
        .or_else(|| ctx_rec.as_ref().map(|c| c.model.clone()))
        .unwrap_or_else(|| "default".to_string());

    let client_sched_opt = params.get("schedule");
    let catalog_entry = state.model_catalog.get(&model).await;
    let resolved_sched = super::types::resolve_oasp_schedule(
        client_sched_opt,
        group_default_sched.as_ref(),
        &modality,
        catalog_entry.as_ref(),
        &principal,
    );
    let sched_val = client_sched_opt
        .cloned()
        .or(group_default_sched)
        .unwrap_or_else(|| json!({}));
    let sched_exec = resolved_sched.clone();
    let class = resolved_sched.class;
    let priority = resolved_sched.priority;
    let clamped = resolved_sched.clamped;
    let preemptible = resolved_sched.preemptible;
    let sched_source = resolved_sched.source;

    let replica_id = if modality == "wam" {
        "imagewam-mlx-0".to_string()
    } else if modality == "video" {
        if crate::handlers::video::is_magi2_model(&model) {
            "magi2-nvfp4-ep4".to_string()
        } else {
            "minimax-h3-tp4".to_string()
        }
    } else if modality == "search" {
        "searxng-local".to_string()
    } else if modality == "agent_search" {
        "agent-reach-local".to_string()
    } else if modality == "asr" || modality == "tts" {
        "mlx-local-0".to_string()
    } else if let Some(cluster) = state
        .ascend_cluster
        .as_ref()
        .filter(|c| c.routes_model(&model))
    {
        if let Some(ref c) = ctx_rec {
            if cluster.replica_index_by_id(&c.replica_id).is_some() {
                c.replica_id.clone()
            } else {
                cluster.select_replica(ctx_id.as_deref()).await.1.id.clone()
            }
        } else {
            cluster.select_replica(ctx_id.as_deref()).await.1.id.clone()
        }
    } else if state.cluster.is_some() {
        "cluster-pending".to_string()
    } else if !state.kdn_router.is_empty().await {
        "kdn-pending".to_string()
    } else if state.responses_upstream.is_some() {
        "ds4f-0".to_string()
    } else if state.sglang_router.is_some() {
        "sglang-0".to_string()
    } else {
        "mlx-local-0".to_string()
    };

    let mut body = json!({"model": model, "stream": true});
    if let Some(delta) = params.get("delta").or_else(|| params.get("input")) {
        body["input"] = delta.clone();
    }
    if let Some(inst) = params.get("instructions") {
        body["instructions"] = inst.clone();
    }
    if let Some(anchor) = ctx_rec.as_ref().and_then(|c| c.anchor_id.as_ref()) {
        body["previous_response_id"] = json!(anchor);
    }
    let cache_write = params
        .pointer("/cache/write")
        .and_then(Value::as_bool)
        .unwrap_or(class != "control" && class != "background");
    body["store"] = json!(cache_write);
    if !cache_write {
        body["x_ominix_cache"]["cache_retention"] = json!("none");
    }
    if let Some(bounds) = params.pointer("/cache/semantic_boundaries") {
        body["x_ominix_cache"]["semantic_boundaries"] = bounds.clone();
    }
    if let Some(auto) = params.pointer("/cache/semantic_auto") {
        body["x_ominix_cache"]["semantic_auto"] = auto.clone();
    }
    if let Some(ttl) = params.pointer("/cache/pin_ttl_ms").and_then(Value::as_u64) {
        body["x_ominix_cache"]["pin_ttl_ms"] = json!(ttl);
    }
    if let Some(gen) = params.get("generation") {
        for key in [
            "max_output_tokens",
            "temperature",
            "top_p",
            "stop",
            "seed",
            "tools",
            "tool_choice",
            "output_constraint",
        ] {
            if let Some(v) = gen.get(key) {
                body[key] = v.clone();
            }
        }
        if let Some(eff) = gen.get("reasoning_effort").and_then(Value::as_str) {
            body["reasoning"] = json!({"effort": eff});
        }
    }
    let mut engine_sched = sched_val.clone();
    if let Some(obj) = engine_sched.as_object_mut() {
        obj.insert("class".to_string(), json!(class));
        obj.insert("priority".to_string(), json!(priority));
        obj.insert("preemptible".to_string(), json!(preemptible));
        obj.insert("task_id".to_string(), json!(task_id));
        obj.insert("source".to_string(), json!(sched_source));
    }
    body["x_ominix_schedule"] = engine_sched;

    let shared_with = parse_acl_share_with(&params);
    let session_id = params
        .get("session_id")
        .or_else(|| params.get("session"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| principal.id.clone());
    let created_ms = super::types::now_ms();
    {
        let mut tasks = state.oasp_runtime.tasks.write().await;
        tasks.insert(
            task_id.clone(),
            TaskRecord {
                task_id: task_id.clone(),
                session_id,
                owner_principal: principal.id.clone(),
                shared_with,
                input_ctx_id: ctx_id.clone(),
                output_ctx_id: None,
                group_id: group_id.clone(),
                modality: modality.clone(),
                model: model.clone(),
                replica_id: None,
                state: "queued".to_string(),
                class: class.clone(),
                priority,
                created_at_ms: created_ms,
                updated_at_ms: created_ms,
                ttft_ms: None,
                total_ms: None,
                prompt_tokens: 0,
                completion_tokens: 0,
                cached_tokens: 0,
                abort_handle: None,
                next_seq: 0,
                earliest_seq: 0,
                events: VecDeque::new(),
                subscribers: vec![TaskSubscriber {
                    tx: out_tx.clone(),
                    min_live_seq: 0,
                }],
            },
        );
    }

    let admit_result = json!({
        "task_id": task_id,
        "modality": modality,
        "model": model,
        "replica_id": replica_id,
        "state": "queued",
        "deduplicated": false,
        "effective_schedule": {
            "class": class,
            "priority": priority,
            "preemptible": preemptible,
            "clamped": clamped,
            "source": sched_source,
        },
    });
    if let Some(ref k) = ikey {
        state
            .oasp_runtime
            .store_idempotent(&principal.id, "task", k, &admit_result)
            .await;
    }
    let _ = out_tx.send(rpc_ok(req_id, admit_result));

    let st_exec = state.clone();
    let tid_exec = task_id.clone();
    let owner_exec = principal.id.clone();
    let parent_ctx_exec = ctx_id.clone();
    let preferred_replica_exec = ctx_rec.as_ref().map(|c| c.replica_id.clone());
    let model_exec = model.clone();
    let replica_exec = replica_id.to_string();
    let modality_exec = modality.clone();
    let params_exec = params;

    let handle = tokio::spawn(async move {
        let t_submit = Instant::now();
        st_exec
            .oasp_runtime
            .emit_task_event(
                &tid_exec,
                json!({"type": "task.queued", "modality": modality_exec, "class": class, "priority": priority}),
            )
            .await;

        let _permit = if let Some(sem) = group_sem {
            match sem.acquire_owned().await {
                Ok(p) => Some(p),
                Err(_) => return,
            }
        } else {
            None
        };

        if modality_exec == "asr" {
            if let Some(cluster) = st_exec.cluster.as_ref() {
                let _ = cluster
                    .maybe_defer_for_contention(&model_exec, "ms001", &class, priority, None)
                    .await;
            }
            run_local_oasp_asr_task(
                &st_exec,
                &tid_exec,
                model_exec,
                asr_file.unwrap_or_default(),
                &params_exec,
                t_submit,
            )
            .await;
            return;
        }

        if modality_exec == "wam" {
            let mut payload = wam_payload.unwrap_or_else(|| json!({}));
            if let Some(obj) = payload.as_object_mut() {
                obj.entry("model".to_string()).or_insert_with(|| json!(model_exec));
            }
            run_oasp_wam_task(&st_exec, &tid_exec, model_exec, payload, t_submit).await;
            return;
        }

        if modality_exec == "video" {
            let mut payload = video_payload.unwrap_or_else(|| json!({}));
            if let Some(obj) = payload.as_object_mut() {
                obj.entry("model".to_string()).or_insert_with(|| json!(model_exec));
            }
            run_oasp_video_task(&st_exec, &tid_exec, model_exec, payload, sched_exec, t_submit).await;
            return;
        }

        if modality_exec == "search" {
            let payload = search_payload.unwrap_or_else(|| json!({}));
            run_oasp_search_task(&st_exec, &tid_exec, model_exec, payload, sched_exec, t_submit).await;
            return;
        }

        if modality_exec == "agent_search" {
            let (op, payload) = agent_search_req.unwrap_or_else(|| ("search".to_string(), json!({})));
            run_oasp_agent_search_task(&st_exec, &tid_exec, model_exec, op, payload, sched_exec, t_submit).await;
            return;
        }

        if modality_exec == "tts" {
            if let Some(cluster) = st_exec.cluster.as_ref() {
                let _ = cluster
                    .maybe_defer_for_contention(&model_exec, "ms001", &class, priority, None)
                    .await;
            }
            run_local_oasp_tts_task(
                &st_exec,
                &tid_exec,
                model_exec,
                tts_text.unwrap_or_default(),
                &params_exec,
                t_submit,
            )
            .await;
            return;
        }

        // Normalize DeepSeek Files API / image_url / detail for multimodal LLM & VLM tasks.
        if let Err((status, msg)) = crate::handlers::files::prepare_deepseek_value(&mut body).await {
            let (code, sym) = classify_upstream_error(status, "", &msg);
            st_exec
                .oasp_runtime
                .emit_task_event(
                    &tid_exec,
                    json!({
                        "type": "task.failed",
                        "status": status,
                        "code": code.as_i32(),
                        "error_code": sym,
                        "message": msg,
                    }),
                )
                .await;
            st_exec
                .oasp_runtime
                .on_task_terminal(&st_exec, &tid_exec, "failed")
                .await;
            return;
        }

        if let Some(cluster) = st_exec
            .ascend_cluster
            .as_ref()
            .filter(|c| c.routes_model(&model_exec))
            .cloned()
        {
            if let Some(rec) = st_exec.oasp_runtime.tasks.write().await.get_mut(&tid_exec) {
                rec.replica_id = Some(replica_exec.clone());
            }
            cluster
                .run_oasp_task_streaming(
                    &st_exec,
                    &tid_exec,
                    owner_exec,
                    parent_ctx_exec,
                    Some(&replica_exec),
                    cache_write,
                    body,
                    t_submit,
                )
                .await;
            return;
        }

        // ADR 0005 multi-upstream cluster routing with lazy-load `task.queued` (`loading_model`)
        // and Mode A contention-deferral events.
        let is_elastic = match st_exec.cluster.as_ref() {
            Some(c) => c.is_elastic_model(&model_exec).await,
            None => false,
        };
        let prefer_kdn_pair = !is_elastic && st_exec.kdn_router.has_kdn_prefill_pair(&model_exec).await;
        if !prefer_kdn_pair {
        if let Some(cluster) = st_exec.cluster.as_ref().cloned() {
            if cluster.routes_model(&model_exec).await {
                let prefix_key =
                    extract_prefix_key_from_oasp(&params_exec, parent_ctx_exec.as_deref());
                let opts = AcquireOptions {
                    prefix_key,
                    preferred_replica_id: preferred_replica_exec,
                    strict_replica_pin: body.get("previous_response_id").is_some(),
                    schedule_class: class.clone(),
                    priority,
                };
                let (adm_tx, mut adm_rx) = mpsc::unbounded_channel::<AdmissionStatus>();
                let st_ev = st_exec.clone();
                let tid_ev = tid_exec.clone();
                let class_ev = class.clone();
                let ev_forwarder = tokio::spawn(async move {
                    while let Some(ev) = adm_rx.recv().await {
                        match ev {
                            AdmissionStatus::LoadingModel {
                                model_id,
                                node_id,
                                queue_position,
                            } => {
                                st_ev
                                    .oasp_runtime
                                    .emit_task_event(
                                        &tid_ev,
                                        json!({
                                            "type": "task.queued",
                                            "reason": "loading_model",
                                            "model": model_id,
                                            "node_id": node_id,
                                            "queue_position": queue_position,
                                            "class": class_ev,
                                            "priority": priority,
                                        }),
                                    )
                                    .await;
                            }
                            AdmissionStatus::ContentionDeferred {
                                model_id,
                                node_id,
                                primary_active_slots,
                                defer_ms,
                            } => {
                                st_ev
                                    .oasp_runtime
                                    .emit_task_event(
                                        &tid_ev,
                                        json!({
                                            "type": "task.queued",
                                            "reason": "contention_deferral",
                                            "model": model_id,
                                            "node_id": node_id,
                                            "primary_active_slots": primary_active_slots,
                                            "defer_ms": defer_ms,
                                            "class": class_ev,
                                            "priority": priority,
                                        }),
                                    )
                                    .await;
                            }
                            AdmissionStatus::ReplicaSelected { .. } => {}
                        }
                    }
                });
                let cb: AdmissionEventCallback = Arc::new(move |ev| {
                    let _ = adm_tx.send(ev);
                });
                let lease_res = cluster.acquire_replica(&model_exec, opts, Some(cb)).await;
                let _ = ev_forwarder.await;

                match lease_res {
                    Ok(lease) => {
                        if let Some(rec) = st_exec.oasp_runtime.tasks.write().await.get_mut(&tid_exec)
                        {
                            rec.replica_id = Some(lease.replica_id.clone());
                        }
                        let up = lease.responses_upstream();
                        let rid = lease.replica_id.clone();
                        run_upstream_oasp_task(
                            &st_exec,
                            &up,
                            &tid_exec,
                            owner_exec,
                            parent_ctx_exec,
                            model_exec,
                            rid,
                            cache_write,
                            body,
                            t_submit,
                        )
                        .await;
                        drop(lease);
                    }
                    Err(err) => {
                        let (oasp_code, sym) = classify_upstream_error(
                            err.http_status(),
                            err.error_code(),
                            &err.to_string(),
                        );
                        st_exec
                            .oasp_runtime
                            .emit_task_event(
                                &tid_exec,
                                json!({
                                    "type": "task.failed",
                                    "status": err.http_status(),
                                    "code": oasp_code.as_i32(),
                                    "error_code": sym,
                                    "reason": err.error_code(),
                                    "message": err.to_string(),
                                }),
                            )
                            .await;
                        st_exec
                            .oasp_runtime
                            .on_task_terminal(&st_exec, &tid_exec, "failed")
                            .await;
                    }
                }
                return;
            }
        }
        }

        // Unified KdnRouter + `KdnPrefillOrchestrator` path (multi-upstream Ascend 910B / MLX / CUDA):
        // Uses `lmkdn::PrefillTransferPlan::decide` + `/v1/oasp/kv/{export,import}` consistently
        // across Chat, Responses, and OASP!
        if !st_exec.kdn_router.is_empty().await
            && st_exec.kdn_router.has_route_for_model(&model_exec).await
        {
            let body_est_tokens = body.to_string().len() / 4;
            let topo_links = st_exec.topology_registry.snapshot().await.links;
            let live_link = crate::backend::select_best_kdn_link(&topo_links);
            let route_req = KdnRouteRequest {
                model_id: model_exec.clone(),
                prefix_key: extract_prefix_key_from_oasp(&params_exec, parent_ctx_exec.as_deref())
                    .or_else(|| crate::backend::extract_prefix_key_from_responses(&body)),
                preferred_replica_id: preferred_replica_exec,
                strict_preferred: body.get("previous_response_id").is_some(),
                estimated_prompt_tokens: Some(body_est_tokens),
                require_vision: modality_exec == "vlm",
                link: live_link.clone(),
            };
            // Emit periodic `task.kv_restoring` keepalive events every 10s while cross-node KDN
            // prefill/transfer is in-flight so OASP streaming clients never hit idle stream timeouts.
            let kdn_keepalive = if st_exec.kdn_router.has_kdn_prefill_pair(&model_exec).await {
                let st_ka = st_exec.clone();
                let tid_ka = tid_exec.clone();
                let t0_ka = Instant::now();
                Some(tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                    loop {
                        st_ka
                            .oasp_runtime
                            .emit_task_event(
                                &tid_ka,
                                json!({
                                    "type": "task.kv_restoring",
                                    "phase": "transferring",
                                    "elapsed_ms": t0_ka.elapsed().as_millis() as u64,
                                }),
                            )
                            .await;
                        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                    }
                }))
            } else {
                None
            };
            let orch_res = st_exec
                .kdn_router
                .orchestrate_prefill_and_lease(crate::backend::KdnOrchestrationRequest {
                    route: route_req,
                    total_prompt_tokens: body_est_tokens,
                    cached_edge_tokens: 0,
                    ctx_id: parent_ctx_exec.clone(),
                    prompt_token_ids: None,
                    explicit_chunk_ids: None,
                    link: live_link,
                    prefill_http_body: serde_json::to_vec(&body).ok(),
                })
                .await;
            if let Some(ka) = kdn_keepalive {
                ka.abort();
            }
            match orch_res {
                Ok(orch_out) if orch_out.decode_lease.capabilities.supports_responses_api => {
                    let lease = orch_out.decode_lease;
                    if !orch_out.used_fallback && orch_out.origin_replica_id.is_some() {
                        st_exec
                            .oasp_runtime
                            .emit_task_event(
                                &tid_exec,
                                json!({
                                    "type": "task.kv_restoring",
                                    "origin_replica_id": orch_out.origin_replica_id,
                                    "edge_replica_id": lease.replica_id,
                                    "transfer_policy": orch_out.transfer_policy.map(|p| format!("{p:?}")),
                                    "swa_recompute_tokens": orch_out.swa_hint.as_ref().map(|h| h.swa_tail_tokens).unwrap_or(0),
                                    "hydrated_blocks": orch_out.hydrated_blocks,
                                    "imported_ctx_id": orch_out.imported_ctx_id,
                                }),
                            )
                            .await;
                    }
                    if let Some(ref imported_ctx) = orch_out.imported_ctx_id {
                        if let Some(obj) = body.as_object_mut() {
                            obj.insert("x_ominix_kdn_ctx_id".into(), json!(imported_ctx));
                        }
                    }
                    if let Some(rec) = st_exec.oasp_runtime.tasks.write().await.get_mut(&tid_exec) {
                        rec.replica_id = Some(lease.replica_id.clone());
                    }
                    let rid = lease.replica_id.clone();
                    run_kdn_oasp_task(
                        &st_exec,
                        &lease,
                        &tid_exec,
                        owner_exec,
                        parent_ctx_exec,
                        model_exec,
                        rid,
                        cache_write,
                        body,
                        t_submit,
                    )
                    .await;
                    drop(lease);
                    return;
                }
                Ok(_) => {}
                Err(err) => {
                    let (oasp_code, sym) =
                        classify_upstream_error(err.status, &err.code, &err.message);
                    st_exec
                        .oasp_runtime
                        .emit_task_event(
                            &tid_exec,
                            json!({
                                "type": "task.failed",
                                "status": err.status,
                                "code": oasp_code.as_i32(),
                                "error_code": sym,
                                "message": err.message,
                            }),
                        )
                        .await;
                    st_exec
                        .oasp_runtime
                        .on_task_terminal(&st_exec, &tid_exec, "failed")
                        .await;
                    return;
                }
            }
        }

        if let Some(up) = should_use_upstream(&st_exec, &body).cloned() {
            run_upstream_oasp_task(
                &st_exec,
                &up,
                &tid_exec,
                owner_exec,
                parent_ctx_exec,
                model_exec,
                replica_exec,
                cache_write,
                body,
                t_submit,
            )
            .await;
        } else {
            run_local_oasp_task(
                &st_exec,
                &tid_exec,
                owner_exec,
                parent_ctx_exec,
                model_exec,
                replica_exec,
                cache_write,
                body,
                t_submit,
            )
            .await;
        }
    });

    if let Some(rec) = state.oasp_runtime.tasks.write().await.get_mut(&task_id) {
        rec.abort_handle = Some(handle.abort_handle());
    }
}

fn oasp_error_code_to_http(code: i64) -> StatusCode {
    match code {
        -32602 | -32030 | -32031 => StatusCode::BAD_REQUEST,
        -32011 | -32012 | -32013 => StatusCode::NOT_FOUND,
        -32014 => StatusCode::CONFLICT,
        -32020 | -32021 => StatusCode::FORBIDDEN,
        -32040 | -32041 => StatusCode::TOO_MANY_REQUESTS,
        -32050 | -32051 => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::BAD_REQUEST,
    }
}

fn inject_http_task_headers(req: &Request, params: &mut Value) {
    let Some(obj) = params.as_object_mut() else {
        return;
    };
    if !obj.contains_key("idempotency_key") {
        if let Some(k) = req
            .headers()
            .get("idempotency-key")
            .or_else(|| req.headers().get("x-idempotency-key"))
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            obj.insert("idempotency_key".to_string(), json!(k));
        }
    }
    let hdr_class = req
        .headers()
        .get("x-ominix-class")
        .or_else(|| req.headers().get("x-ominix-workload-class"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let hdr_prio = req
        .headers()
        .get("x-ominix-priority")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u8>().ok());
    let hdr_preempt = req
        .headers()
        .get("x-ominix-preemptible")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => Some(true),
            "0" | "false" | "no" => Some(false),
            _ => None,
        });
    if hdr_class.is_some() || hdr_prio.is_some() || hdr_preempt.is_some() {
        let sched = obj.entry("schedule".to_string()).or_insert_with(|| json!({}));
        if let Some(so) = sched.as_object_mut() {
            if let Some(c) = hdr_class {
                so.entry("class".to_string()).or_insert_with(|| json!(c));
            }
            if let Some(p) = hdr_prio {
                so.entry("priority".to_string()).or_insert_with(|| json!(p));
            }
            if let Some(pr) = hdr_preempt {
                so.entry("preemptible".to_string())
                    .or_insert_with(|| json!(pr));
            }
        }
    }
}

pub(crate) fn build_task_snapshot(
    rec: &TaskRecord,
    after_seq: u64,
    object_kind: &str,
) -> Value {
    let events: Vec<Value> = rec
        .events
        .iter()
        .filter(|ev| ev["seq"].as_u64().unwrap_or(0) > after_seq)
        .cloned()
        .collect();

    let mut snap = json!({
        "id": rec.task_id,
        "task_id": rec.task_id,
        "object": object_kind,
        "status": rec.state,
        "state": rec.state,
        "modality": rec.modality,
        "model": rec.model,
        "replica_id": rec.replica_id,
        "class": rec.class,
        "priority": rec.priority,
        "created_at_ms": rec.created_at_ms,
        "updated_at_ms": rec.updated_at_ms,
        "ttft_ms": rec.ttft_ms,
        "total_ms": rec.total_ms,
        "earliest_seq": rec.earliest_seq,
        "latest_seq": rec.next_seq,
        "events": events,
    });

    if let Some(map) = snap.as_object_mut() {
        if let Some(completed) = rec
            .events
            .iter()
            .rev()
            .find(|ev| ev.get("type").and_then(Value::as_str) == Some("task.completed"))
        {
            for key in [
                "result",
                "output",
                "download_url",
                "mp4_path",
                "frames",
                "clip_s",
                "timing",
                "usage",
                "output_ctx_id",
            ] {
                if let Some(v) = completed.get(key) {
                    map.insert(key.to_string(), v.clone());
                }
            }
            if let Some(m) = completed.get("model").and_then(Value::as_str) {
                map.insert("model".to_string(), json!(m));
            }
        }
        if let Some(failed) = rec.events.iter().rev().find(|ev| {
            matches!(
                ev.get("type").and_then(Value::as_str),
                Some("task.failed") | Some("task.deadline_missed")
            )
        }) {
            map.insert(
                "error".to_string(),
                json!({
                    "message": failed.get("message").and_then(Value::as_str).unwrap_or("task failed"),
                    "code": failed.get("code"),
                    "error_code": failed.get("error_code"),
                    "status": failed.get("status"),
                }),
            );
        }
        if let Some(cancelled) = rec
            .events
            .iter()
            .rev()
            .find(|ev| ev.get("type").and_then(Value::as_str) == Some("task.cancelled"))
        {
            if let Some(r) = cancelled.get("reason") {
                map.insert("cancel_reason".to_string(), r.clone());
            }
        }
    }

    snap
}

async fn submit_oasp_task_http_inner(
    req: &Request,
    depot: &mut Depot,
    res: &mut Response,
    mut params: Value,
    object_kind: &'static str,
    poll_prefix: &'static str,
) -> Result<(), StatusError> {
    let state = get_state(depot)?.clone();
    let principal = super::transport::principal_from_request(req);
    inject_http_task_headers(req, &mut params);

    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    handle_task_submit(&state, &principal, params, json!(1), tx).await;

    let Some(raw) = rx.recv().await else {
        render_error(
            res,
            StatusCode::INTERNAL_SERVER_ERROR,
            "OASP task submit produced no response",
            "oasp_error",
        );
        return Ok(());
    };
    let rpc: Value = serde_json::from_str(&raw).unwrap_or_else(|_| json!({}));
    if let Some(err) = rpc.get("error") {
        let code = err.get("code").and_then(Value::as_i64).unwrap_or(-32603);
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("OASP task submit failed");
        render_error(res, oasp_error_code_to_http(code), msg, "oasp_task_error");
        return Ok(());
    }

    let mut result = rpc.get("result").cloned().unwrap_or_else(|| json!({}));
    let tid = result
        .get("task_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let state_str = result
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("queued")
        .to_string();
    if let Some(map) = result.as_object_mut() {
        map.insert("id".to_string(), json!(tid));
        map.insert("object".to_string(), json!(object_kind));
        map.insert("status".to_string(), json!(state_str));
        if !tid.is_empty() {
            map.insert("poll_url".to_string(), json!(format!("{poll_prefix}/{tid}")));
        }
    }
    res.status_code(StatusCode::ACCEPTED);
    res.render(Json(result));
    Ok(())
}

/// Shared async video job submission helper (`POST /v1/videos` & `POST /v1/videos/generations` with `async: true`).
pub async fn submit_video_job_http(
    req: &Request,
    depot: &mut Depot,
    res: &mut Response,
    mut payload: Value,
) -> Result<(), StatusError> {
    let Some(obj) = payload.as_object_mut() else {
        render_error(
            res,
            StatusCode::BAD_REQUEST,
            "request body must be a JSON object",
            "invalid_request_error",
        );
        return Ok(());
    };
    obj.insert("modality".to_string(), json!("video"));
    obj.entry("model".to_string())
        .or_insert_with(|| json!("minimax-h3"));
    obj.remove("async");
    submit_oasp_task_http_inner(req, depot, res, payload, "video.job", "/v1/videos").await
}

/// `POST /v1/videos` (and `POST /videos`) — OpenAI/Sora-style async video job creation backed by shared `OaspRuntime`.
#[handler]
pub async fn videos_create_async(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let raw = req
        .payload_with_max_size(32 * 1024 * 1024)
        .await
        .map_err(|e| {
            tracing::error!("Failed reading async video request body: {}", e);
            StatusError::bad_request()
        })?;
    let payload: Value = serde_json::from_slice(raw).map_err(|e| {
        tracing::error!("Failed parsing async video request JSON: {}", e);
        StatusError::bad_request()
    })?;
    submit_video_job_http(req, depot, res, payload).await
}

async fn get_task_http_inner(
    req: &Request,
    depot: &mut Depot,
    res: &mut Response,
    object_kind: &'static str,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let principal = super::transport::principal_from_request(req);
    let tid = req.param::<String>("id").unwrap_or_default();
    let after_seq = req.query::<u64>("after_seq").unwrap_or(0);

    let tasks = state.oasp_runtime.tasks.read().await;
    match tasks.get(&tid) {
        None => {
            render_error(
                res,
                StatusCode::NOT_FOUND,
                &format!("task_id '{tid}' not found"),
                "not_found",
            );
        }
        Some(rec) if !principal.can_access(&rec.owner_principal, &rec.shared_with) => {
            render_error(
                res,
                StatusCode::FORBIDDEN,
                &format!("permission denied for task_id '{tid}'"),
                "permission_denied",
            );
        }
        Some(rec) => {
            res.render(Json(build_task_snapshot(rec, after_seq, object_kind)));
        }
    }
    Ok(())
}

async fn cancel_task_http_inner(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
    object_kind: &'static str,
) -> Result<(), StatusError> {
    let state = get_state(depot)?.clone();
    let principal = super::transport::principal_from_request(req);
    let tid = req.param::<String>("id").unwrap_or_default();
    let reason = req
        .payload_with_max_size(64 * 1024)
        .await
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(b).ok())
        .and_then(|v| v.get("reason").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| "client_cancelled".to_string());

    let perm = {
        let tasks = state.oasp_runtime.tasks.read().await;
        match tasks.get(&tid) {
            None => Err((StatusCode::NOT_FOUND, format!("task_id '{tid}' not found"))),
            Some(r) if !principal.can_access(&r.owner_principal, &r.shared_with) => Err((
                StatusCode::FORBIDDEN,
                format!("permission denied for task_id '{tid}'"),
            )),
            Some(_) => Ok(()),
        }
    };
    if let Err((status, msg)) = perm {
        render_error(res, status, &msg, "oasp_task_error");
        return Ok(());
    }

    let _ = state.oasp_runtime.cancel_task(&state, &tid, &reason).await;
    let state_str = state
        .oasp_runtime
        .tasks
        .read()
        .await
        .get(&tid)
        .map(|r| r.state.clone())
        .unwrap_or_else(|| "cancelled".to_string());
    res.render(Json(json!({
        "id": tid,
        "task_id": tid,
        "object": object_kind,
        "status": state_str,
        "state": state_str,
        "cancelled": state_str == "cancelled",
    })));
    Ok(())
}

/// `GET /v1/videos/{id}` (and `GET /videos/{id}`) — Poll a video job submitted via HTTP or OASP WS.
#[handler]
pub async fn videos_get_job(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    get_task_http_inner(req, depot, res, "video.job").await
}

/// `DELETE /v1/videos/{id}` and `POST /v1/videos/{id}/cancel` — Cancel a video job and trigger GPU cleanup.
#[handler]
pub async fn videos_cancel_job(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    cancel_task_http_inner(req, depot, res, "video.job").await
}

/// `POST /v1/oasp/tasks` (and `POST /oasp/tasks`) — Submit any OASP async task over HTTP (`202 Accepted`).
#[handler]
pub async fn oasp_tasks_create(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let raw = req
        .payload_with_max_size(32 * 1024 * 1024)
        .await
        .map_err(|e| {
            tracing::error!("Failed reading OASP task request body: {}", e);
            StatusError::bad_request()
        })?;
    let payload: Value = serde_json::from_slice(raw).map_err(|e| {
        tracing::error!("Failed parsing OASP task request JSON: {}", e);
        StatusError::bad_request()
    })?;
    submit_oasp_task_http_inner(req, depot, res, payload, "oasp.task", "/v1/oasp/tasks").await
}

/// `GET /v1/oasp/tasks` (and `GET /oasp/tasks`) — List recent OASP tasks visible to caller.
#[handler]
pub async fn oasp_tasks_list(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let principal = super::transport::principal_from_request(req);
    let mod_filter = req.query::<String>("modality");
    let status_filter = req.query::<String>("status");
    let limit = req.query::<usize>("limit").unwrap_or(50).clamp(1, 200);

    let tasks = state.oasp_runtime.tasks.read().await;
    let mut recs: Vec<&TaskRecord> = tasks
        .values()
        .filter(|r| principal.can_access(&r.owner_principal, &r.shared_with))
        .filter(|r| mod_filter.as_deref().map_or(true, |m| r.modality == m))
        .filter(|r| status_filter.as_deref().map_or(true, |s| r.state == s))
        .collect();
    recs.sort_by(|a, b| b.created_at_ms.cmp(&a.created_at_ms));
    recs.truncate(limit);

    let data: Vec<Value> = recs
        .into_iter()
        .map(|r| build_task_snapshot(r, r.next_seq, "oasp.task"))
        .collect();
    res.render(Json(json!({
        "object": "list",
        "data": data,
    })));
    Ok(())
}

/// `GET /v1/oasp/tasks/{id}` (and `GET /oasp/tasks/{id}`) — Poll any OASP task (submitted via HTTP or WS).
#[handler]
pub async fn oasp_task_get(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    get_task_http_inner(req, depot, res, "oasp.task").await
}

/// `DELETE /v1/oasp/tasks/{id}` and `POST /v1/oasp/tasks/{id}/cancel` — Cancel any OASP task.
#[handler]
pub async fn oasp_task_cancel(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    cancel_task_http_inner(req, depot, res, "oasp.task").await
}

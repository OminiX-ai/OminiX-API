//! OASP/1.0-draft Group Fan-out primitives (`group.create`, `group.seal`,
//! `group.status`, `group.cancel`) aligned with `oasp_sdk::protocol`.

use std::sync::Arc;

use oasp_sdk::OaspErrorCode;
use serde_json::{json, Value};
use tokio::sync::{mpsc, Semaphore};

use crate::state::AppState;

use super::types::{
    group_policy_json, next_id, parse_acl_share_with, parse_group_policy, rpc_err, rpc_ok,
    GroupRecord, PrincipalContext,
};

pub(super) async fn handle_group_create(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    if let Some(ikey) = params
        .get("idempotency_key")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if let Some(cached) = state
            .oasp_runtime
            .lookup_idempotent(&principal.id, "group", ikey)
            .await
        {
            let _ = out_tx.send(rpc_ok(req_id, cached));
            return;
        }
    }
    let policy = match parse_group_policy(params.get("policy")) {
        Ok(p) => p,
        Err(e) => {
            let _ = out_tx.send(rpc_err(req_id, OaspErrorCode::InvalidParams, e, None));
            return;
        }
    };
    let expected_members = match params.get("expected_members") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(n) if n >= 1 => Some(n as usize),
            _ => {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::InvalidParams,
                    "expected_members must be >= 1",
                    None,
                ));
                return;
            }
        },
    };
    let shared_ctx_id = params
        .get("shared_ctx_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    if let Some(ref cid) = shared_ctx_id {
        let ctx_check = state.oasp_runtime.contexts.read().await.get(cid).cloned();
        match ctx_check {
            None => {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::ContextNotFound,
                    format!("shared_ctx_id '{cid}' not found"),
                    None,
                ));
                return;
            }
            Some(c) if !principal.can_access(&c.owner_principal, &c.shared_with) => {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    OaspErrorCode::PermissionDenied,
                    format!("permission denied for shared_ctx_id '{cid}'"),
                    None,
                ));
                return;
            }
            _ => {}
        }
    }

    let straggler_boost = params
        .get("straggler_boost")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let cancel_on_fail = params
        .get("cancel_on_fail")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let max_concurrency = params
        .get("max_concurrency")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).max(1));
    let deadline_ms = params.get("deadline_ms").and_then(Value::as_u64);
    let default_schedule = params.get("default_schedule").cloned();
    let shared_with = parse_acl_share_with(params);
    let group_id = next_id("grp");
    let rec = GroupRecord {
        group_id: group_id.clone(),
        owner_principal: principal.id.clone(),
        shared_with,
        policy: policy.clone(),
        expected_members,
        sealed: false,
        state: "open".to_string(),
        cancel_on_fail,
        shared_ctx_id: shared_ctx_id.clone(),
        straggler_boost,
        max_concurrency,
        semaphore: max_concurrency.map(|n| Arc::new(Semaphore::new(n))),
        deadline_ms,
        default_schedule,
        task_ids: Vec::new(),
        completed_ids: Vec::new(),
        failed_ids: Vec::new(),
        cancelled_ids: Vec::new(),
        boosted_straggler: false,
        subscribers: vec![out_tx.clone()],
    };
    state
        .oasp_runtime
        .groups
        .write()
        .await
        .insert(group_id.clone(), rec);
    let result = json!({
        "group_id": group_id,
        "policy": group_policy_json(&policy),
        "expected_members": expected_members,
        "sealed": false,
        "state": "open",
        "shared_ctx_id": shared_ctx_id,
        "straggler_boost": straggler_boost,
        "max_concurrency": max_concurrency,
        "deduplicated": false,
    });
    if let Some(ikey) = params
        .get("idempotency_key")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        state
            .oasp_runtime
            .store_idempotent(&principal.id, "group", ikey, &result)
            .await;
    }
    let _ = out_tx.send(rpc_ok(req_id, result));
}

pub(super) async fn handle_group_seal(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let gid = params
        .get("group_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let check = {
        let mut groups = state.oasp_runtime.groups.write().await;
        match groups.get_mut(&gid) {
            None => Err((
                OaspErrorCode::GroupNotFound,
                format!("group_id '{gid}' not found"),
            )),
            Some(g) if !principal.can_access(&g.owner_principal, &g.shared_with) => Err((
                OaspErrorCode::PermissionDenied,
                format!("permission denied for group_id '{gid}'"),
            )),
            Some(g) => {
                g.sealed = true;
                if g.state == "open" {
                    g.state = "sealed".to_string();
                }
                Ok(g.task_ids.len())
            }
        }
    };
    match check {
        Err((code, msg)) => {
            let _ = out_tx.send(rpc_err(req_id, code, msg, None));
        }
        Ok(total) => {
            state.oasp_runtime.evaluate_group(state, &gid).await;
            let cur_state = state
                .oasp_runtime
                .groups
                .read()
                .await
                .get(&gid)
                .map(|g| g.state.clone())
                .unwrap_or_else(|| "sealed".to_string());
            let _ = out_tx.send(rpc_ok(
                req_id,
                json!({"group_id": gid, "sealed": true, "total_members": total, "state": cur_state}),
            ));
        }
    }
}

pub(super) async fn handle_group_status(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
    req_id: Value,
    out_tx: &mpsc::UnboundedSender<String>,
) {
    let gid = params.get("group_id").and_then(Value::as_str).unwrap_or("");
    let groups = state.oasp_runtime.groups.read().await;
    let msg = match groups.get(gid) {
        Some(g) if !principal.can_access(&g.owner_principal, &g.shared_with) => rpc_err(
            req_id,
            OaspErrorCode::PermissionDenied,
            format!("permission denied for group_id '{gid}'"),
            None,
        ),
        Some(g) => {
            let done = g.completed_ids.len() + g.failed_ids.len() + g.cancelled_ids.len();
            rpc_ok(
                req_id,
                json!({
                    "group_id": g.group_id,
                    "policy": group_policy_json(&g.policy),
                    "state": g.state,
                    "expected_members": g.expected_members,
                    "sealed": g.sealed,
                    "satisfied": g.state == "satisfied",
                    "total": g.task_ids.len(),
                    "active": g.task_ids.len().saturating_sub(done),
                    "completed": g.completed_ids.len(),
                    "failed": g.failed_ids.len(),
                    "cancelled": g.cancelled_ids.len(),
                    "winner_task_ids": g.completed_ids,
                }),
            )
        }
        None => rpc_err(
            req_id,
            OaspErrorCode::GroupNotFound,
            format!("group_id '{gid}' not found"),
            None,
        ),
    };
    let _ = out_tx.send(msg);
}

pub(super) async fn handle_group_cancel(
    state: AppState,
    principal: PrincipalContext,
    params: Value,
    req_id: Value,
    out_tx: mpsc::UnboundedSender<String>,
) {
    let gid = params
        .get("group_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let reason = params
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or("group_cancelled")
        .to_string();

    let task_ids = {
        let mut groups = state.oasp_runtime.groups.write().await;
        match groups.get_mut(&gid) {
            None => Err((
                OaspErrorCode::GroupNotFound,
                format!("group_id '{gid}' not found"),
            )),
            Some(g) if !principal.can_access(&g.owner_principal, &g.shared_with) => Err((
                OaspErrorCode::PermissionDenied,
                format!("permission denied for group_id '{gid}'"),
            )),
            Some(g) => {
                g.sealed = true;
                g.state = "cancelled".to_string();
                Ok(g.task_ids.clone())
            }
        }
    };
    let tids = match task_ids {
        Ok(v) => v,
        Err((code, msg)) => {
            let _ = out_tx.send(rpc_err(req_id, code, msg, None));
            return;
        }
    };
    let mut cancelled = Vec::new();
    for tid in tids {
        if state.oasp_runtime.cancel_task(&state, &tid, &reason).await {
            cancelled.push(tid);
        }
    }
    let _ = out_tx.send(rpc_ok(
        req_id,
        json!({"group_id": gid, "state": "cancelled", "cancelled_task_ids": cancelled}),
    ));
}

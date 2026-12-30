//! Cluster-scoped `OaspRuntime` state store, bounded event replay ring buffer,
//! group evaluation, and live `engine/state` telemetry builder.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;

use oasp_sdk::GroupPolicy;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{mpsc, RwLock};

use crate::state::AppState;

use super::types::{
    group_policy_json, now_ms, now_s, ContextRecord, GroupRecord, TaskRecord,
    DEFAULT_IDEMPOTENCY_TTL_MS, DEFAULT_REPLAY_CAPACITY_EVENTS, DEFAULT_REPLAY_TTL_MS,
};

/// Live L4 OASP runtime counters exposed to Telemetry & Ops APIs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OaspRuntimeStats {
    pub engine_epoch_id: String,
    pub contexts_total: usize,
    pub pinned_contexts: usize,
    pub tasks_total: usize,
    pub tasks_active: usize,
    pub tasks_completed: usize,
    pub tasks_failed: usize,
    pub tasks_cancelled: usize,
    pub groups_total: usize,
    pub groups_open: usize,
}

/// Real live OASP session/task/context trace summary exposed in `/v1/ops/telemetry` (`l4_agent.traces`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OaspTraceSummary {
    pub task_id: String,
    pub session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctx_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
    pub model: String,
    pub modality: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replica_id: Option<String>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_ms: Option<u64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
}

/// Cluster-scoped OASP/1.0-draft runtime shared across all WebSocket and UDS connections.
pub struct OaspRuntime {
    pub engine_epoch_id: String,
    pub replay_capacity_events: usize,
    pub replay_ttl_ms: u64,
    pub idempotency_ttl_ms: u64,
    pub contexts: RwLock<HashMap<String, ContextRecord>>,
    /// Generic semantic `boundary_id` -> owning `ctx_id` index (allows fork/prefetch/submit by boundary name).
    pub anchor_index: RwLock<HashMap<String, String>>,
    pub tasks: RwLock<HashMap<String, TaskRecord>>,
    pub groups: RwLock<HashMap<String, GroupRecord>>,
    /// `(principal_id, kind, idempotency_key) -> (cached_result_json, expires_at_ms)`
    idempotency: RwLock<HashMap<(String, &'static str, String), (Value, u64)>>,
}

impl Default for OaspRuntime {
    fn default() -> Self {
        Self::with_replay_capacity(DEFAULT_REPLAY_CAPACITY_EVENTS)
    }
}

impl OaspRuntime {
    pub fn with_replay_capacity(replay_capacity_events: usize) -> Self {
        Self {
            engine_epoch_id: format!("ep_{}_{}", now_s(), std::process::id()),
            replay_capacity_events: replay_capacity_events.max(1),
            replay_ttl_ms: DEFAULT_REPLAY_TTL_MS,
            idempotency_ttl_ms: DEFAULT_IDEMPOTENCY_TTL_MS,
            contexts: RwLock::new(HashMap::new()),
            anchor_index: RwLock::new(HashMap::new()),
            tasks: RwLock::new(HashMap::new()),
            groups: RwLock::new(HashMap::new()),
            idempotency: RwLock::new(HashMap::new()),
        }
    }

    /// Resolve either a direct `ctx_id` or a registered semantic `boundary_id` to its `ctx_id`.
    pub async fn resolve_ctx_id(&self, id_or_boundary: &str) -> String {
        if self.contexts.read().await.contains_key(id_or_boundary) {
            return id_or_boundary.to_string();
        }
        if let Some(cid) = self.anchor_index.read().await.get(id_or_boundary) {
            return cid.clone();
        }
        id_or_boundary.to_string()
    }

    /// Index semantic anchors returned by any backend under `ctx_id`.
    pub async fn register_anchors(&self, ctx_id: &str, anchors: &[Value]) {
        if anchors.is_empty() {
            return;
        }
        let mut idx = self.anchor_index.write().await;
        for a in anchors {
            if let Some(bid) = a
                .get("boundary_id")
                .or_else(|| a.get("anchor_id"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                idx.insert(bid.to_string(), ctx_id.to_string());
            }
        }
    }

    pub async fn stats_snapshot(&self) -> OaspRuntimeStats {
        let now = now_ms();
        let ctxs = self.contexts.read().await;
        let pinned_contexts = ctxs
            .values()
            .filter(|c| c.pinned_until_ms.is_some_and(|u| u > now))
            .count();
        let contexts_total = ctxs.len();
        drop(ctxs);

        let tasks = self.tasks.read().await;
        let tasks_total = tasks.len();
        let mut tasks_active = 0usize;
        let mut tasks_completed = 0usize;
        let mut tasks_failed = 0usize;
        let mut tasks_cancelled = 0usize;
        for t in tasks.values() {
            match t.state.as_str() {
                "completed" => tasks_completed += 1,
                "failed" | "deadline_missed" => tasks_failed += 1,
                "cancelled" => tasks_cancelled += 1,
                _ => tasks_active += 1,
            }
        }
        drop(tasks);

        let groups = self.groups.read().await;
        let groups_total = groups.len();
        let groups_open = groups
            .values()
            .filter(|g| matches!(g.state.as_str(), "open" | "sealed"))
            .count();

        OaspRuntimeStats {
            engine_epoch_id: self.engine_epoch_id.clone(),
            contexts_total,
            pinned_contexts,
            tasks_total,
            tasks_active,
            tasks_completed,
            tasks_failed,
            tasks_cancelled,
            groups_total,
            groups_open,
        }
    }

    /// Return real recent OASP task & standalone context traces, ordered newest-first.
    /// Returns an empty `Vec` when no OASP tasks or contexts have been created yet.
    pub async fn recent_traces(&self, limit: usize) -> Vec<OaspTraceSummary> {
        let mut traces = Vec::new();
        let mut seen_ctx_ids: HashSet<String> = HashSet::new();

        {
            let tasks = self.tasks.read().await;
            for t in tasks.values() {
                let ctx_id = t.output_ctx_id.clone().or_else(|| t.input_ctx_id.clone());
                if let Some(ref cid) = t.output_ctx_id {
                    seen_ctx_ids.insert(cid.clone());
                }
                if let Some(ref cid) = t.input_ctx_id {
                    seen_ctx_ids.insert(cid.clone());
                }
                traces.push(OaspTraceSummary {
                    task_id: t.task_id.clone(),
                    session_id: t.session_id.clone(),
                    ctx_id,
                    group_id: t.group_id.clone(),
                    model: t.model.clone(),
                    modality: t.modality.clone(),
                    replica_id: t.replica_id.clone(),
                    status: t.state.clone(),
                    ttft_ms: t.ttft_ms,
                    total_ms: t.total_ms,
                    prompt_tokens: t.prompt_tokens,
                    completion_tokens: t.completion_tokens,
                    cached_tokens: t.cached_tokens,
                    created_at_ms: t.created_at_ms,
                    updated_at_ms: t.updated_at_ms,
                });
            }
        }

        // Also surface standalone `ctx.fork` warm-up contexts that are not yet attached to a task.
        {
            let ctxs = self.contexts.read().await;
            for c in ctxs.values() {
                if seen_ctx_ids.contains(&c.ctx_id) {
                    continue;
                }
                traces.push(OaspTraceSummary {
                    task_id: c.ctx_id.clone(),
                    session_id: c.owner_principal.clone(),
                    ctx_id: Some(c.ctx_id.clone()),
                    group_id: None,
                    model: c.model.clone(),
                    modality: "context".to_string(),
                    replica_id: Some(c.replica_id.clone()),
                    status: "context_ready".to_string(),
                    ttft_ms: None,
                    total_ms: None,
                    prompt_tokens: c.token_count,
                    completion_tokens: 0,
                    cached_tokens: c.token_count,
                    created_at_ms: c.created_at_ms,
                    updated_at_ms: c.created_at_ms,
                });
            }
        }

        traces.sort_by(|a, b| {
            b.created_at_ms
                .cmp(&a.created_at_ms)
                .then_with(|| b.task_id.cmp(&a.task_id))
        });
        traces.truncate(limit);
        traces
    }

    pub(super) async fn lookup_idempotent(
        &self,
        principal: &str,
        kind: &'static str,
        key: &str,
    ) -> Option<Value> {
        let now = now_ms();
        let map = self.idempotency.read().await;
        let (val, exp) = map.get(&(principal.to_string(), kind, key.to_string()))?;
        if *exp > now {
            let mut out = val.clone();
            if let Some(obj) = out.as_object_mut() {
                obj.insert("deduplicated".to_string(), json!(true));
            }
            Some(out)
        } else {
            None
        }
    }

    pub(super) async fn store_idempotent(
        &self,
        principal: &str,
        kind: &'static str,
        key: &str,
        result: &Value,
    ) {
        let now = now_ms();
        let exp = now.saturating_add(self.idempotency_ttl_ms);
        let mut map = self.idempotency.write().await;
        if map.len() > 8_192 {
            map.retain(|_, (_, e)| *e > now);
        }
        map.insert(
            (principal.to_string(), kind, key.to_string()),
            (result.clone(), exp),
        );
    }

    pub async fn emit_task_event(&self, task_id: &str, mut event_body: Value) {
        let mut tasks = self.tasks.write().await;
        let Some(rec) = tasks.get_mut(task_id) else {
            return;
        };
        rec.next_seq += 1;
        let seq = rec.next_seq;
        if rec.earliest_seq == 0 {
            rec.earliest_seq = seq;
        }
        event_body["task_id"] = json!(task_id);
        if let Some(ref gid) = rec.group_id {
            event_body["group_id"] = json!(gid);
        }
        let ev_ts = now_ms();
        event_body["seq"] = json!(seq);
        event_body["ts_ms"] = json!(ev_ts);
        rec.updated_at_ms = ev_ts;

        if let Some(ev_type) = event_body.get("type").and_then(Value::as_str) {
            rec.state = match ev_type {
                "task.queued" => "queued",
                "task.kv_restoring" => "kv_restoring",
                "task.prefilling" => "prefilling",
                "task.started" => "generating",
                "task.delta" => "generating",
                "task.preempted" => "preempted",
                "task.resumed" => "generating",
                "task.completed" => "completed",
                "task.cancelled" => "cancelled",
                "task.deadline_missed" => "deadline_missed",
                "task.failed" => "failed",
                _ => rec.state.as_str(),
            }
            .to_string();

            if ev_type == "task.delta" && rec.ttft_ms.is_none() {
                rec.ttft_ms = Some(ev_ts.saturating_sub(rec.created_at_ms));
            }
            if ev_type == "task.completed" {
                if let Some(cid) = event_body.get("output_ctx_id").and_then(Value::as_str) {
                    rec.output_ctx_id = Some(cid.to_string());
                }
                if let Some(ttft) = event_body.pointer("/timing/ttft_ms").and_then(Value::as_u64) {
                    rec.ttft_ms = Some(ttft);
                }
                if let Some(total) = event_body.pointer("/timing/total_ms").and_then(Value::as_u64) {
                    rec.total_ms = Some(total);
                }
                if let Some(usage) = event_body.get("usage") {
                    if let Some(pt) = usage
                        .get("input_tokens")
                        .or_else(|| usage.get("prompt_tokens"))
                        .and_then(Value::as_u64)
                    {
                        rec.prompt_tokens = pt;
                    }
                    if let Some(ct) = usage
                        .get("output_tokens")
                        .or_else(|| usage.get("completion_tokens"))
                        .and_then(Value::as_u64)
                    {
                        rec.completion_tokens = ct;
                    }
                    if let Some(cached) = usage
                        .get("prompt_cache_hit_tokens")
                        .or_else(|| usage.pointer("/input_tokens_details/cached_tokens"))
                        .or_else(|| usage.pointer("/prompt_tokens_details/cached_tokens"))
                        .and_then(Value::as_u64)
                    {
                        rec.cached_tokens = cached;
                    }
                }
            }
        }

        // Bounded ring buffer: evict oldest event once capacity is exceeded and advance `earliest_seq`.
        if rec.events.len() >= self.replay_capacity_events {
            rec.events.pop_front();
        }
        rec.events.push_back(event_body.clone());
        if let Some(front) = rec.events.front() {
            rec.earliest_seq = front["seq"].as_u64().unwrap_or(seq);
        }

        let notif = json!({
            "jsonrpc": "2.0",
            "method": "task/event",
            "params": event_body,
        })
        .to_string();
        rec.subscribers.retain(|sub| {
            if seq <= sub.min_live_seq {
                !sub.tx.is_closed()
            } else {
                sub.tx.send(notif.clone()).is_ok()
            }
        });
    }

    pub async fn cancel_task(&self, state: &AppState, task_id: &str, reason: &str) -> bool {
        let (found, abort, already_terminal, replica_id) = {
            let mut tasks = self.tasks.write().await;
            if let Some(rec) = tasks.get_mut(task_id) {
                let term = matches!(
                    rec.state.as_str(),
                    "completed" | "cancelled" | "failed" | "deadline_missed"
                );
                let handle = if term { None } else { rec.abort_handle.take() };
                (true, handle, term, rec.replica_id.clone())
            } else {
                (false, None, true, None)
            }
        };
        if !found {
            return false;
        }
        if already_terminal {
            return true;
        }
        if let Some(h) = abort {
            h.abort();
        }
        if let Some(rid) = replica_id.as_deref() {
            if let Some(cluster) = state.cluster.as_ref() {
                if let Some(up) = cluster.upstream_for_replica(rid).await {
                    let _ = up.cancel_task(task_id).await;
                }
            }
            if let Some(backend) = state.kdn_router.get_backend(rid).await {
                let _ = backend.cancel_task(task_id).await;
            }
        } else if let Some(up) = state.responses_upstream.as_ref() {
            let _ = up.cancel_task(task_id).await;
        }
        self.emit_task_event(
            task_id,
            json!({
                "type": "task.cancelled",
                "reason": reason,
            }),
        )
        .await;
        self.on_task_terminal(state, task_id, "cancelled").await;
        true
    }

    /// Re-evaluate group membership, satisfaction, impossible-quorum failure, and `straggler_boost`.
    pub(super) async fn evaluate_group(&self, state: &AppState, gid: &str) {
        let mut siblings_to_cancel: Vec<String> = Vec::new();
        let mut cancel_reason: &'static str = "group_satisfied";
        let mut straggler_to_boost: Option<String> = None;
        let mut group_notif: Option<(Vec<mpsc::UnboundedSender<String>>, Value)> = None;

        {
            let mut groups = self.groups.write().await;
            let Some(grp) = groups.get_mut(gid) else {
                return;
            };
            if matches!(grp.state.as_str(), "satisfied" | "failed" | "cancelled") {
                return;
            }

            let terminal_set: HashSet<&str> = grp
                .completed_ids
                .iter()
                .chain(grp.failed_ids.iter())
                .chain(grp.cancelled_ids.iter())
                .map(String::as_str)
                .collect();

            let remaining: Vec<String> = grp
                .task_ids
                .iter()
                .filter(|id| !terminal_set.contains(id.as_str()))
                .cloned()
                .collect();

            let can_satisfy = match grp.policy {
                GroupPolicy::Race => !grp.completed_ids.is_empty(),
                GroupPolicy::Quorum(k) => grp.completed_ids.len() >= k,
                GroupPolicy::All => {
                    let target = grp.expected_members.unwrap_or(grp.task_ids.len());
                    grp.sealed && grp.completed_ids.len() >= target
                }
            };

            if can_satisfy {
                grp.state = "satisfied".to_string();
                grp.sealed = true;
                if matches!(grp.policy, GroupPolicy::Race | GroupPolicy::Quorum(_)) {
                    siblings_to_cancel = remaining;
                }
                group_notif = Some((
                    grp.subscribers.clone(),
                    json!({
                        "type": "group.satisfied",
                        "group_id": gid,
                        "policy": group_policy_json(&grp.policy),
                        "winner_task_ids": grp.completed_ids,
                        "cancelled_task_ids": siblings_to_cancel,
                        "ts_ms": now_ms(),
                    }),
                ));
            } else {
                let (membership_bounded, required, possible_remaining) = match grp.policy {
                    GroupPolicy::Race => {
                        let bound = grp.sealed || grp.expected_members.is_some();
                        let unsubmitted = grp
                            .expected_members
                            .map_or(0, |n| n.saturating_sub(grp.task_ids.len()));
                        (bound, 1usize, remaining.len() + unsubmitted)
                    }
                    GroupPolicy::Quorum(k) => {
                        let bound = grp.sealed || grp.expected_members.is_some();
                        let unsubmitted = grp
                            .expected_members
                            .map_or(0, |n| n.saturating_sub(grp.task_ids.len()));
                        (bound, k, remaining.len() + unsubmitted)
                    }
                    GroupPolicy::All => {
                        let bound = grp.sealed || grp.expected_members.is_some();
                        let target = grp.expected_members.unwrap_or(grp.task_ids.len());
                        let unsubmitted = grp
                            .expected_members
                            .map_or(0, |n| n.saturating_sub(grp.task_ids.len()));
                        (bound, target, remaining.len() + unsubmitted)
                    }
                };

                if membership_bounded && grp.completed_ids.len() + possible_remaining < required {
                    grp.state = "failed".to_string();
                    grp.sealed = true;
                    if grp.cancel_on_fail {
                        siblings_to_cancel = remaining;
                        cancel_reason = "quorum_unreachable";
                    }
                    group_notif = Some((
                        grp.subscribers.clone(),
                        json!({
                            "type": "group.failed",
                            "group_id": gid,
                            "reason": "quorum_unreachable",
                            "completed": grp.completed_ids.len(),
                            "required": required,
                            "cancelled_task_ids": siblings_to_cancel,
                            "ts_ms": now_ms(),
                        }),
                    ));
                } else if grp.sealed
                    && grp.straggler_boost
                    && !grp.boosted_straggler
                    && grp.task_ids.len() >= 2
                    && remaining.len() == 1
                    && !grp.completed_ids.is_empty()
                {
                    grp.boosted_straggler = true;
                    straggler_to_boost = remaining.into_iter().next();
                }
            }
        }

        if let Some((subs, body)) = group_notif {
            let msg = json!({
                "jsonrpc": "2.0",
                "method": "group/event",
                "params": body,
            })
            .to_string();
            for tx in subs {
                let _ = tx.send(msg.clone());
            }
        }

        for sib_id in siblings_to_cancel {
            let _ = Box::pin(self.cancel_task(state, &sib_id, cancel_reason)).await;
        }

        if let Some(straggler_id) = straggler_to_boost {
            let promoted_prio: u8 = 210;
            let replica_id = {
                let mut tasks = self.tasks.write().await;
                if let Some(t) = tasks.get_mut(&straggler_id) {
                    t.priority = t.priority.max(promoted_prio);
                    t.replica_id.clone()
                } else {
                    None
                }
            };
            if let Some(ascend) = state.ascend_cluster.as_ref().filter(|c| {
                replica_id
                    .as_deref()
                    .is_some_and(|rid| c.replica_index_by_id(rid).is_some())
                    || (state.cluster.is_none() && state.responses_upstream.is_none())
            }) {
                let _ = ascend
                    .reprioritize_task(replica_id.as_deref(), &straggler_id, promoted_prio, Some("interactive"))
                    .await;
            } else if let Some(rid) = replica_id.as_deref() {
                if let Some(cluster) = state.cluster.as_ref() {
                    if let Some(up) = cluster.upstream_for_replica(rid).await {
                        let _ = up
                            .reprioritize_task(&straggler_id, promoted_prio, Some("interactive"))
                            .await;
                    }
                }
                if let Some(backend) = state.kdn_router.get_backend(rid).await {
                    let _ = backend
                        .reprioritize_task(&straggler_id, promoted_prio, Some("interactive".into()))
                        .await;
                }
            } else if let Some(up) = state.responses_upstream.as_ref() {
                let _ = up
                    .reprioritize_task(&straggler_id, promoted_prio, Some("interactive"))
                    .await;
            }
            self.emit_task_event(
                &straggler_id,
                json!({
                    "type": "task.reprioritized",
                    "priority": promoted_prio,
                    "reason": "straggler_boost",
                }),
            )
            .await;
        }
    }

    pub(crate) async fn on_task_terminal(&self, state: &AppState, task_id: &str, outcome: &str) {
        let group_id = {
            let tasks = self.tasks.read().await;
            tasks.get(task_id).and_then(|t| t.group_id.clone())
        };
        let Some(gid) = group_id else {
            return;
        };
        {
            let mut groups = self.groups.write().await;
            let Some(grp) = groups.get_mut(&gid) else {
                return;
            };
            match outcome {
                "completed" => {
                    if !grp.completed_ids.iter().any(|x| x == task_id) {
                        grp.completed_ids.push(task_id.to_string());
                    }
                }
                "cancelled" => {
                    if !grp.cancelled_ids.iter().any(|x| x == task_id) {
                        grp.cancelled_ids.push(task_id.to_string());
                    }
                }
                _ => {
                    if !grp.failed_ids.iter().any(|x| x == task_id) {
                        grp.failed_ids.push(task_id.to_string());
                    }
                }
            }
        }
        self.evaluate_group(state, &gid).await;
    }
}

/// Build an ADR 0003 `engine/state` snapshot matching `oasp_sdk::EngineState`,
/// incorporating live `ClusterScheduler`, `KdnRouter`, and upstream telemetry.
pub async fn build_oasp_engine_state(state: &AppState) -> Value {
    if let Some(cluster) = state.ascend_cluster.as_ref() {
        return cluster.build_oasp_engine_state(state).await;
    }

    let active_local = state.active_responses.load(Ordering::Relaxed);
    let stored_local = state.response_store.read().await.len();
    let ctx_count = state.oasp_runtime.contexts.read().await.len();

    if let Some(cluster) = state.cluster.as_ref() {
        let cluster_reps = cluster.oasp_replicas_json().await;
        if !cluster_reps.is_empty() {
            return json!({
                "ts_ms": now_ms(),
                "engine_epoch_id": state.oasp_runtime.engine_epoch_id,
                "stored_contexts": ctx_count,
                "replicas": cluster_reps,
            });
        }
    }

    let (kdn_snaps, _) = state.kdn_router.snapshots().await;
    if !kdn_snaps.is_empty() {
        let replicas: Vec<Value> = kdn_snaps
            .into_iter()
            .filter(|r| r.healthy && !r.draining)
            .map(|r| {
                json!({
                    "id": r.replica_id,
                    "models": r.models,
                    "active_slots": r.active_slots,
                    "max_slots": r.max_slots.max(1),
                    "waiting_count": r.waiting_count,
                    "prefill_queue_tokens": 0,
                    "starvation_policy": "wrr_floor",
                    "preemption_mode": "pause_in_slot",
                    "stored_contexts": ctx_count,
                    "overload": r.active_slots >= r.max_slots.max(1),
                })
            })
            .collect();
        if !replicas.is_empty() {
            return json!({
                "ts_ms": now_ms(),
                "engine_epoch_id": state.oasp_runtime.engine_epoch_id,
                "stored_contexts": ctx_count,
                "replicas": replicas,
            });
        }
    }

    if let Some(up) = state.responses_upstream.as_ref() {
        if let Some(remote) = up.oasp_state().await {
            let epoch = remote
                .get("engine_epoch_id")
                .and_then(Value::as_str)
                .unwrap_or(&state.oasp_runtime.engine_epoch_id);
            let replica = json!({
                "id": "ds4f-0",
                "models": [remote.get("model").and_then(Value::as_str).unwrap_or("deepseek-v41")],
                "active_slots": remote.get("active_slots").and_then(Value::as_u64).unwrap_or(active_local as u64),
                "max_slots": remote.get("max_slots").and_then(Value::as_u64).unwrap_or(8),
                "waiting_count": remote.get("waiting_count").and_then(Value::as_u64).unwrap_or(0),
                "prefill_queue_tokens": remote.get("prefill_queue_tokens").and_then(Value::as_u64).unwrap_or(0),
                "starvation_policy": remote.get("starvation_policy").and_then(Value::as_str).unwrap_or("wrr_floor"),
                "preemption_mode": remote.get("preemption_mode").and_then(Value::as_str).unwrap_or("pause_in_slot"),
                "estimated_ttft_ms": remote.get("estimated_ttft_ms").cloned().unwrap_or_else(|| json!({})),
                "kv_occupancy": remote.get("kv_occupancy").cloned().unwrap_or_else(|| json!({})),
                "counters": remote.get("counters").cloned().unwrap_or_else(|| json!({})),
                "stored_contexts": ctx_count,
                "stored_responses": remote.get("stored_responses").and_then(Value::as_u64).unwrap_or(stored_local as u64),
                "overload": remote.get("overload").and_then(Value::as_bool).unwrap_or(false),
            });
            return json!({
                "ts_ms": now_ms(),
                "engine_epoch_id": epoch,
                "replicas": [replica],
            });
        }
    }

    let max_slots = if state.responses_upstream.is_some() { 8 } else { 1 };
    let replica_id = if state.responses_upstream.is_some() {
        "ds4f-0"
    } else if state.sglang_router.is_some() {
        "sglang-0"
    } else {
        "mlx-local-0"
    };
    json!({
        "ts_ms": now_ms(),
        "engine_epoch_id": state.oasp_runtime.engine_epoch_id,
        "replicas": [{
            "id": replica_id,
            "active_slots": active_local,
            "max_slots": max_slots,
            "waiting_count": 0,
            "prefill_queue_tokens": 0,
            "starvation_policy": "wrr_floor",
            "preemption_mode": "pause_in_slot",
            "estimated_ttft_ms": {
                "interactive": 60,
                "control": 60,
                "agent": 120,
                "batch": 300,
                "background": 500,
            },
            "stored_contexts": ctx_count,
            "stored_responses": stored_local,
            "overload": active_local >= max_slots,
        }]
    })
}

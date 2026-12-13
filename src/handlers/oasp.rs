//! Open Agentic Session Protocol (`OASP/1.0-draft`, ADR 0003) runtime and transport handlers.
//!
//! Transports:
//! - **Same-host Unix Domain Socket** (`OMINIX_OASP_SOCKET`, default `~/.ominix/oasp.sock`,
//!   mode `0600`, NDJSON single-line JSON-RPC 2.0, `SO_PEERCRED` principal identity)
//! - **LAN / Cluster WebSocket** (`GET /v1/oasp/ws`, multiplexed persistent socket)
//!
//! Primitives:
//! - `oasp/hello` — protocol/profile negotiation (`engine_epoch_id`, `principal_id`, `limits`)
//! - `ctx.*`      — `ctx.fork` (`idempotency_key`, `acl`), `ctx.inspect`, `ctx.pin`, `ctx.unpin`,
//!   `ctx.hint`, `ctx.drop`
//! - `task.*`     — `task.submit` (`idempotency_key`, split TTFT/completion deadlines, privilege
//!   clamping), `task.reprioritize`, `task.cancel`, `task.attach` (bounded replay, `-32013`,
//!   atomic subscribe-before-snapshot handoff)
//! - `group.*`    — `group.create` (`expected_members` or open-until-sealed), `group.seal`,
//!   `group.status`, `group.cancel`, late-submit `-32014`, impossible-quorum `group.failed`
//! - Telemetry    — `engine/state` push (`engine/state.get`), `kv/residency`, `task/event`,
//!   `group/event`

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use salvo::prelude::*;
use salvo::websocket::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot, RwLock, Semaphore};
use tokio::task::AbortHandle;
use tokio_stream::StreamExt;

use crate::cluster::{
    extract_prefix_key_from_oasp, AcquireOptions, AdmissionEventCallback, AdmissionStatus,
};
use crate::inference::{InferenceRequest, TtsRequest};
use crate::state::AppState;
use crate::types::{SpeechCloneRequest, SpeechRequest, TranscriptionRequest};

use super::helpers::get_state;
use super::responses::{execute_responses_local, should_use_upstream, ResponsesUpstream};

pub const OASP_PROTOCOL_VERSION: &str = "oasp/1.0-draft";
pub const OASP_SUPPORTED_PROFILES: &[&str] = &[
    "oasp.core.v1",
    "oasp.sched.v1",
    "oasp.group.v1",
    "oasp.multimodal.v1",
];

const DEFAULT_ENGINE_STATE_INTERVAL_MS: u64 = 500;
const DEFAULT_REPLAY_CAPACITY_EVENTS: usize = 2_048;
const DEFAULT_REPLAY_TTL_MS: u64 = 300_000;
const DEFAULT_IDEMPOTENCY_TTL_MS: u64 = 900_000;

static NEXT_OASP_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_id(prefix: &str) -> String {
    format!("{prefix}_{}", NEXT_OASP_SEQ.fetch_add(1, Ordering::Relaxed))
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn class_default_priority(class: &str) -> u8 {
    match class {
        "interactive" => 220,
        "control" => 190,
        "agent" => 140,
        "batch" => 80,
        "background" => 20,
        _ => 140,
    }
}

fn class_for_priority(prio: u8) -> &'static str {
    if prio >= 200 {
        "interactive"
    } else if prio >= 170 {
        "control"
    } else if prio >= 110 {
        "agent"
    } else if prio >= 40 {
        "batch"
    } else {
        "background"
    }
}

fn class_default_preemptible(class: &str) -> bool {
    matches!(class, "batch" | "background")
}

/// Authenticated caller identity and server-enforced scheduling/KV ceilings (ADR 0003 Decision 4).
#[derive(Clone, Debug)]
pub struct PrincipalContext {
    pub id: String,
    pub is_admin: bool,
    pub max_priority: u8,
    pub max_pinned_tokens: u64,
}

impl PrincipalContext {
    pub fn local_default() -> Self {
        Self {
            id: "local-default".to_string(),
            is_admin: true,
            max_priority: 255,
            max_pinned_tokens: u64::MAX,
        }
    }

    pub fn for_principal(id: impl Into<String>, is_admin: bool, max_priority: u8) -> Self {
        Self {
            id: id.into(),
            is_admin,
            max_priority,
            max_pinned_tokens: u64::MAX,
        }
    }

    fn can_access(&self, owner: &str, shared_with: &HashSet<String>) -> bool {
        self.is_admin || owner == self.id || shared_with.contains(&self.id)
    }

    fn clamp_schedule(&self, requested_class: &str, requested_priority: u8) -> (String, u8, bool) {
        if requested_priority > self.max_priority {
            let clamped_prio = self.max_priority;
            let clamped_class = class_for_priority(clamped_prio).to_string();
            (clamped_class, clamped_prio, true)
        } else {
            (requested_class.to_string(), requested_priority, false)
        }
    }
}

fn parse_acl_share_with(params: &Value) -> HashSet<String> {
    params
        .pointer("/acl/share_with")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Persistent prefix-tree node tracked by `OaspRuntime`.
#[derive(Clone, Debug)]
pub struct ContextRecord {
    pub ctx_id: String,
    pub parent_ctx_id: Option<String>,
    pub owner_principal: String,
    pub shared_with: HashSet<String>,
    /// Underlying upstream or local `ResponseStore` anchor ID (if warmed/materialized).
    pub anchor_id: Option<String>,
    pub model: String,
    pub token_count: u64,
    pub tier: String,
    pub replica_id: String,
    pub pinned_until_ms: Option<u64>,
    pub created_at_ms: u64,
    pub children: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GroupPolicy {
    All,
    Quorum(usize),
    Race,
}

impl GroupPolicy {
    fn parse(v: Option<&Value>) -> Result<Self, String> {
        match v {
            None => Ok(Self::All),
            Some(Value::String(s)) => match s.as_str() {
                "all" => Ok(Self::All),
                "race" => Ok(Self::Race),
                other => Err(format!("unsupported group policy: '{other}'")),
            },
            Some(Value::Object(map)) => {
                if let Some(k) = map.get("quorum").and_then(Value::as_u64) {
                    if k == 0 {
                        return Err("quorum must be >= 1".to_string());
                    }
                    Ok(Self::Quorum(k as usize))
                } else {
                    Err("group policy object must specify {\"quorum\": k}".to_string())
                }
            }
            _ => Err("invalid group policy".to_string()),
        }
    }

    fn as_json(&self) -> Value {
        match self {
            Self::All => json!("all"),
            Self::Race => json!("race"),
            Self::Quorum(k) => json!({"quorum": k}),
        }
    }
}

#[allow(dead_code)]
pub struct GroupRecord {
    pub group_id: String,
    pub owner_principal: String,
    pub shared_with: HashSet<String>,
    pub policy: GroupPolicy,
    pub expected_members: Option<usize>,
    pub sealed: bool,
    /// `"open" | "sealed" | "satisfied" | "failed" | "cancelled"`
    pub state: String,
    pub cancel_on_fail: bool,
    pub shared_ctx_id: Option<String>,
    pub straggler_boost: bool,
    pub max_concurrency: Option<usize>,
    pub semaphore: Option<Arc<Semaphore>>,
    pub deadline_ms: Option<u64>,
    pub default_schedule: Option<Value>,
    pub task_ids: Vec<String>,
    pub completed_ids: Vec<String>,
    pub failed_ids: Vec<String>,
    pub cancelled_ids: Vec<String>,
    pub boosted_straggler: bool,
    pub subscribers: Vec<mpsc::UnboundedSender<String>>,
}

struct TaskSubscriber {
    tx: mpsc::UnboundedSender<String>,
    /// Live handoff watermark: only events with `seq > min_live_seq` are forwarded live,
    /// preventing duplicates during atomic `task.attach` replay.
    min_live_seq: u64,
}

#[allow(dead_code)]
pub struct TaskRecord {
    pub task_id: String,
    pub owner_principal: String,
    pub shared_with: HashSet<String>,
    pub group_id: Option<String>,
    pub modality: String,
    pub model: String,
    pub replica_id: Option<String>,
    pub state: String,
    pub class: String,
    pub priority: u8,
    pub abort_handle: Option<AbortHandle>,
    pub next_seq: u64,
    pub earliest_seq: u64,
    pub events: VecDeque<Value>,
    subscribers: Vec<TaskSubscriber>,
}

/// Cluster-scoped OASP/1.0-draft runtime shared across all WebSocket and UDS connections.
pub struct OaspRuntime {
    pub engine_epoch_id: String,
    pub replay_capacity_events: usize,
    pub replay_ttl_ms: u64,
    pub idempotency_ttl_ms: u64,
    pub contexts: RwLock<HashMap<String, ContextRecord>>,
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
            tasks: RwLock::new(HashMap::new()),
            groups: RwLock::new(HashMap::new()),
            idempotency: RwLock::new(HashMap::new()),
        }
    }

    async fn lookup_idempotent(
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

    async fn store_idempotent(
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
        event_body["seq"] = json!(seq);
        event_body["ts_ms"] = json!(now_ms());

        if let Some(ev_type) = event_body.get("type").and_then(Value::as_str) {
            rec.state = match ev_type {
                "task.queued" => "queued",
                "task.kv_restoring" => "kv_restoring",
                "task.prefilling" => "prefilling",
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
        if let (Some(cluster), Some(rid)) = (state.cluster.as_ref(), replica_id.as_deref()) {
            if let Some(up) = cluster.upstream_for_replica(rid).await {
                let _ = up.cancel_task(task_id).await;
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
    async fn evaluate_group(&self, state: &AppState, gid: &str) {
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

            // `policy: "all"` requires sealed membership (either fixed `expected_members` reached or `group.seal`).
            let can_satisfy = match grp.policy {
                GroupPolicy::Race => grp.completed_ids.len() >= 1,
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
                        "policy": grp.policy.as_json(),
                        "winner_task_ids": grp.completed_ids,
                        "cancelled_task_ids": siblings_to_cancel,
                        "ts_ms": now_ms(),
                    }),
                ));
            } else {
                // Check impossible quorum once membership is fixed (`expected_members`) or explicitly sealed.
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
            } else if let (Some(cluster), Some(rid)) = (state.cluster.as_ref(), replica_id.as_deref()) {
                if let Some(up) = cluster.upstream_for_replica(rid).await {
                    let _ = up
                        .reprioritize_task(&straggler_id, promoted_prio, Some("interactive"))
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

/// Build an ADR 0003 `engine/state` snapshot, incorporating live Ascend, `dsv41-serve`, and ADR 0005 cluster telemetry.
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

fn rpc_ok(id: Value, result: Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

fn rpc_err(id: Value, code: i32, message: impl Into<String>, data: Option<Value>) -> String {
    let mut err = json!({"code": code, "message": message.into()});
    if let Some(d) = data {
        err["data"] = d;
    }
    json!({"jsonrpc": "2.0", "id": id, "error": err}).to_string()
}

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
            let _ = out_tx.send(rpc_err(Value::Null, -32700, format!("parse error: {e}"), None));
            return;
        }
    };

    let id = frame.get("id").cloned();
    let method = frame.get("method").and_then(Value::as_str).unwrap_or("");
    let params = frame.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "oasp/hello" => {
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
                OASP_SUPPORTED_PROFILES.to_vec()
            } else {
                OASP_SUPPORTED_PROFILES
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
                    let wire_modality = match adv.modality.to_ascii_lowercase().as_str() {
                        "llm" => "llm",
                        "vlm" => "vlm",
                        "asr" | "audio_asr" | "qwen3_asr" | "stt" => "asr",
                        "tts" | "audio_tts" | "qwen3_tts" => "tts",
                        "embed" | "embedding" | "embeddings" => "embed",
                        _ => "llm",
                    };
                    models.push(json!({
                        "id": adv.model_id,
                        "modality": wire_modality,
                        "state": adv.state,
                        "replicas": adv.replicas,
                        "max_replicas": adv.max_replicas,
                        "pinned": adv.pinned,
                        "est_wired_gb": adv.est_wired_gb,
                        "tp_size": adv.tp_size,
                        "kv_tiers": ["l1", "l1.5", "l2"],
                        "preemption_modes": ["pause_in_slot"],
                    }));
                }
            }
            if let Some(replicas) = eng_state.get("replicas").and_then(Value::as_array) {
                let mut seen_models = HashSet::new();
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
            let req_id = id.unwrap_or(Value::Null);
            let ctx_id = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
            let rec = state.oasp_runtime.contexts.read().await.get(ctx_id).cloned();
            let msg = match rec {
                Some(r) => {
                    if !principal.can_access(&r.owner_principal, &r.shared_with) {
                        rpc_err(req_id, -32003, format!("permission denied for ctx_id '{ctx_id}'"), None)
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
                            }),
                        )
                    }
                }
                None => rpc_err(req_id, -32010, format!("ctx_id '{ctx_id}' not found"), None),
            };
            let _ = out_tx.send(msg);
        }

        "ctx.pin" => {
            let req_id = id.unwrap_or(Value::Null);
            let ctx_id = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
            let ttl_ms = params.get("ttl_ms").and_then(Value::as_u64).unwrap_or(120_000).min(600_000);
            let tier = params.get("tier").and_then(Value::as_str).unwrap_or("l1");
            let until = now_ms().saturating_add(ttl_ms);
            let mut contexts = state.oasp_runtime.contexts.write().await;
            let msg = if let Some(rec) = contexts.get_mut(ctx_id) {
                if !principal.can_access(&rec.owner_principal, &rec.shared_with) {
                    rpc_err(req_id, -32003, format!("permission denied for ctx_id '{ctx_id}'"), None)
                } else if rec.token_count > principal.max_pinned_tokens {
                    rpc_err(req_id, -32003, "pin exceeds principal max_pinned_tokens ceiling", None)
                } else {
                    rec.pinned_until_ms = Some(until);
                    let anchor_id = rec.anchor_id.clone();
                    let replica_id = rec.replica_id.clone();
                    drop(contexts);
                    if let Some(aid) = anchor_id.as_deref() {
                        state.response_store.write().await.pin(aid, ttl_ms);
                    }
                    if let Some(ascend) = state.ascend_cluster.as_ref() {
                        let pin_key = anchor_id.as_deref().unwrap_or(ctx_id);
                        ascend.pin_engine_ctx(pin_key, ttl_ms).await;
                    }
                    if let Some(cluster) = state.cluster.as_ref() {
                        cluster
                            .register_ctx_pin(ctx_id.to_string(), replica_id, until)
                            .await;
                    }
                    rpc_ok(
                        req_id,
                        json!({"ok": true, "ctx_id": ctx_id, "tier": tier, "pinned_until_ms": until}),
                    )
                }
            } else {
                rpc_err(req_id, -32010, format!("ctx_id '{ctx_id}' not found"), None)
            };
            let _ = out_tx.send(msg);
        }

        "ctx.unpin" => {
            let req_id = id.unwrap_or(Value::Null);
            let ctx_id = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
            let mut contexts = state.oasp_runtime.contexts.write().await;
            let msg = if let Some(rec) = contexts.get_mut(ctx_id) {
                if !principal.can_access(&rec.owner_principal, &rec.shared_with) {
                    rpc_err(req_id, -32003, format!("permission denied for ctx_id '{ctx_id}'"), None)
                } else {
                    rec.pinned_until_ms = None;
                    let anchor_id = rec.anchor_id.clone();
                    drop(contexts);
                    if let Some(aid) = anchor_id.as_deref() {
                        state.response_store.write().await.unpin(aid);
                    }
                    if let Some(ascend) = state.ascend_cluster.as_ref() {
                        let pin_key = anchor_id.as_deref().unwrap_or(ctx_id);
                        ascend.unpin_engine_ctx(pin_key, false).await;
                    }
                    if let Some(cluster) = state.cluster.as_ref() {
                        cluster.remove_ctx_pin(ctx_id).await;
                    }
                    rpc_ok(req_id, json!({"ok": true, "ctx_id": ctx_id}))
                }
            } else {
                rpc_err(req_id, -32010, format!("ctx_id '{ctx_id}' not found"), None)
            };
            let _ = out_tx.send(msg);
        }

        "ctx.hint" => {
            let ctx_id = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
            let hint_state = params.get("state").and_then(Value::as_str).unwrap_or("");
            let mut contexts = state.oasp_runtime.contexts.write().await;
            if let Some(rec) = contexts.get_mut(ctx_id) {
                if !principal.can_access(&rec.owner_principal, &rec.shared_with) {
                    if let Some(req_id) = id {
                        let _ = out_tx.send(rpc_err(
                            req_id,
                            -32003,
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
                let replica_id = rec.replica_id.clone();
                let anchor_id = rec.anchor_id.clone();
                let token_count = rec.token_count;
                let eta_ms = params
                    .get("eta_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(60_000)
                    .clamp(15_000, 120_000);
                drop(contexts);
                // Propagate OASP lifecycle hint directly to native `OminiX-ds4f-ascend` KV cache (non-blocking)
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
                    -32010,
                    format!("ctx_id '{ctx_id}' not found"),
                    None,
                ));
            }
        }

        "ctx.drop" => {
            let req_id = id.unwrap_or(Value::Null);
            let ctx_id = params.get("ctx_id").and_then(Value::as_str).unwrap_or("").to_string();
            let cascade = params.get("cascade").and_then(Value::as_bool).unwrap_or(false);
            let st = state.clone();
            let prin = principal.clone();
            let tx = out_tx.clone();
            tokio::spawn(async move {
                let outcome = {
                    let mut contexts = st.oasp_runtime.contexts.write().await;
                    match contexts.get(&ctx_id) {
                        None => Err((-32010, format!("ctx_id '{ctx_id}' not found"))),
                        Some(r) if !prin.can_access(&r.owner_principal, &r.shared_with) => {
                            Err((-32003, format!("permission denied for ctx_id '{ctx_id}'")))
                        }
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
                        let _ = tx.send(rpc_err(req_id, code, msg, None));
                    }
                    Ok((dropped_ids, anchors, freed_tokens)) => {
                        if let Some(cluster) = st.cluster.as_ref() {
                            for did in &dropped_ids {
                                cluster.remove_ctx_pin(did).await;
                            }
                        }
                        if let Some(ascend) = st.ascend_cluster.as_ref() {
                            for did in &dropped_ids {
                                ascend.unpin_engine_ctx(did, true).await;
                            }
                        }
                        for (aid, rid) in anchors {
                            st.response_store.write().await.remove(&aid);
                            if let Some(ascend) = st.ascend_cluster.as_ref() {
                                ascend.unpin_engine_ctx(&aid, true).await;
                            }
                            if let Some(cluster) = st.cluster.as_ref() {
                                if let Some(up) = cluster.upstream_for_replica(&rid).await {
                                    let _ = up.delete_id(&aid).await;
                                }
                            } else if let Some(up) = st.responses_upstream.as_ref() {
                                let _ = up.delete_id(&aid).await;
                            }
                        }
                        let _ = tx.send(rpc_ok(
                            req_id,
                            json!({
                                "deleted": true,
                                "dropped_ids": dropped_ids,
                                "freed_tokens_est": freed_tokens,
                            }),
                        ));
                    }
                }
            });
        }

        "group.create" => {
            let req_id = id.unwrap_or(Value::Null);
            if let Some(ikey) = params.get("idempotency_key").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                if let Some(cached) = state.oasp_runtime.lookup_idempotent(&principal.id, "group", ikey).await {
                    let _ = out_tx.send(rpc_ok(req_id, cached));
                    return;
                }
            }
            let policy = match GroupPolicy::parse(params.get("policy")) {
                Ok(p) => p,
                Err(e) => {
                    let _ = out_tx.send(rpc_err(req_id, -32602, e, None));
                    return;
                }
            };
            let expected_members = match params.get("expected_members") {
                None | Some(Value::Null) => None,
                Some(v) => match v.as_u64() {
                    Some(n) if n >= 1 => Some(n as usize),
                    _ => {
                        let _ = out_tx.send(rpc_err(req_id, -32602, "expected_members must be >= 1", None));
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
                        let _ = out_tx.send(rpc_err(req_id, -32010, format!("shared_ctx_id '{cid}' not found"), None));
                        return;
                    }
                    Some(c) if !principal.can_access(&c.owner_principal, &c.shared_with) => {
                        let _ = out_tx.send(rpc_err(req_id, -32003, format!("permission denied for shared_ctx_id '{cid}'"), None));
                        return;
                    }
                    _ => {}
                }
            }
            let straggler_boost = params.get("straggler_boost").and_then(Value::as_bool).unwrap_or(true);
            let cancel_on_fail = params.get("cancel_on_fail").and_then(Value::as_bool).unwrap_or(true);
            let max_concurrency = params
                .get("max_concurrency")
                .and_then(Value::as_u64)
                .map(|v| (v as usize).max(1));
            let deadline_ms = params.get("deadline_ms").and_then(Value::as_u64);
            let default_schedule = params.get("default_schedule").cloned();
            let shared_with = parse_acl_share_with(&params);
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
            state.oasp_runtime.groups.write().await.insert(group_id.clone(), rec);
            let result = json!({
                "group_id": group_id,
                "policy": policy.as_json(),
                "expected_members": expected_members,
                "sealed": false,
                "state": "open",
                "shared_ctx_id": shared_ctx_id,
                "straggler_boost": straggler_boost,
                "max_concurrency": max_concurrency,
                "deduplicated": false,
            });
            if let Some(ikey) = params.get("idempotency_key").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                state.oasp_runtime.store_idempotent(&principal.id, "group", ikey, &result).await;
            }
            let _ = out_tx.send(rpc_ok(req_id, result));
        }

        "group.seal" => {
            let req_id = id.unwrap_or(Value::Null);
            let gid = params.get("group_id").and_then(Value::as_str).unwrap_or("").to_string();
            let check = {
                let mut groups = state.oasp_runtime.groups.write().await;
                match groups.get_mut(&gid) {
                    None => Err((-32012, format!("group_id '{gid}' not found"))),
                    Some(g) if !principal.can_access(&g.owner_principal, &g.shared_with) => {
                        Err((-32003, format!("permission denied for group_id '{gid}'")))
                    }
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

        "group.status" => {
            let req_id = id.unwrap_or(Value::Null);
            let gid = params.get("group_id").and_then(Value::as_str).unwrap_or("");
            let groups = state.oasp_runtime.groups.read().await;
            let msg = match groups.get(gid) {
                Some(g) if !principal.can_access(&g.owner_principal, &g.shared_with) => {
                    rpc_err(req_id, -32003, format!("permission denied for group_id '{gid}'"), None)
                }
                Some(g) => {
                    let done = g.completed_ids.len() + g.failed_ids.len() + g.cancelled_ids.len();
                    rpc_ok(
                        req_id,
                        json!({
                            "group_id": g.group_id,
                            "policy": g.policy.as_json(),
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
                None => rpc_err(req_id, -32012, format!("group_id '{gid}' not found"), None),
            };
            let _ = out_tx.send(msg);
        }

        "group.cancel" => {
            let req_id = id.unwrap_or(Value::Null);
            let gid = params.get("group_id").and_then(Value::as_str).unwrap_or("").to_string();
            let reason = params
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("group_cancelled")
                .to_string();
            let st = state.clone();
            let prin = principal.clone();
            let tx = out_tx.clone();
            tokio::spawn(async move {
                let task_ids = {
                    let mut groups = st.oasp_runtime.groups.write().await;
                    match groups.get_mut(&gid) {
                        None => Err((-32012, format!("group_id '{gid}' not found"))),
                        Some(g) if !prin.can_access(&g.owner_principal, &g.shared_with) => {
                            Err((-32003, format!("permission denied for group_id '{gid}'")))
                        }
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
                        let _ = tx.send(rpc_err(req_id, code, msg, None));
                        return;
                    }
                };
                let mut cancelled = Vec::new();
                for tid in tids {
                    if st.oasp_runtime.cancel_task(&st, &tid, &reason).await {
                        cancelled.push(tid);
                    }
                }
                let _ = tx.send(rpc_ok(
                    req_id,
                    json!({"group_id": gid, "state": "cancelled", "cancelled_task_ids": cancelled}),
                ));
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
            let req_id = id.unwrap_or(Value::Null);
            let tid = params.get("task_id").and_then(Value::as_str).unwrap_or("").to_string();
            let req_class = params.get("class").and_then(Value::as_str).unwrap_or("agent");
            let req_prio = params
                .get("priority")
                .and_then(Value::as_u64)
                .map(|p| p.min(255) as u8)
                .or_else(|| params.get("class").and_then(Value::as_str).map(class_default_priority));
            let Some(raw_prio) = req_prio else {
                let _ = out_tx.send(rpc_err(req_id, -32602, "priority or class is required", None));
                return;
            };
            let (eff_class, eff_prio, clamped) = principal.clamp_schedule(req_class, raw_prio);
            let check = {
                let mut tasks = state.oasp_runtime.tasks.write().await;
                match tasks.get_mut(&tid) {
                    None => Err((-32011, format!("task_id '{tid}' not found"))),
                    Some(rec) if !principal.can_access(&rec.owner_principal, &rec.shared_with) => {
                        Err((-32003, format!("permission denied for task_id '{tid}'")))
                    }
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
            } else if let (Some(cluster), Some(rid)) = (state.cluster.as_ref(), replica_id.as_deref()) {
                if let Some(up) = cluster.upstream_for_replica(rid).await {
                    let _ = up.reprioritize_task(&tid, eff_prio, Some(&eff_class)).await;
                }
            } else if let Some(up) = state.responses_upstream.as_ref() {
                let _ = up.reprioritize_task(&tid, eff_prio, Some(&eff_class)).await;
            }
            state
                .oasp_runtime
                .emit_task_event(
                    &tid,
                    json!({"type": "task.reprioritized", "priority": eff_prio, "class": eff_class, "clamped": clamped}),
                )
                .await;
            let _ = out_tx.send(rpc_ok(
                req_id,
                json!({"task_id": tid, "priority": eff_prio, "class": eff_class, "clamped": clamped, "updated": true}),
            ));
        }

        "task.cancel" => {
            let req_id = id.unwrap_or(Value::Null);
            let tid = params.get("task_id").and_then(Value::as_str).unwrap_or("").to_string();
            let reason = params
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("client_cancelled")
                .to_string();
            let st = state.clone();
            let prin = principal.clone();
            let tx = out_tx.clone();
            tokio::spawn(async move {
                let perm = {
                    let tasks = st.oasp_runtime.tasks.read().await;
                    match tasks.get(&tid) {
                        None => Err((-32011, format!("task_id '{tid}' not found"))),
                        Some(r) if !prin.can_access(&r.owner_principal, &r.shared_with) => {
                            Err((-32003, format!("permission denied for task_id '{tid}'")))
                        }
                        Some(_) => Ok(()),
                    }
                };
                if let Err((code, msg)) = perm {
                    let _ = tx.send(rpc_err(req_id, code, msg, None));
                    return;
                }
                let _ = st.oasp_runtime.cancel_task(&st, &tid, &reason).await;
                let _ = tx.send(rpc_ok(req_id, json!({"task_id": tid, "cancelled": true})));
            });
        }

        "task.attach" => {
            let req_id = id.unwrap_or(Value::Null);
            let tid = params.get("task_id").and_then(Value::as_str).unwrap_or("");
            let after_seq = params.get("after_seq").and_then(Value::as_u64).unwrap_or(0);
            // Atomic subscribe-before-snapshot under a single write lock: zero gaps, zero duplicates!
            let attach_res = {
                let mut tasks = state.oasp_runtime.tasks.write().await;
                match tasks.get_mut(tid) {
                    None => Err((-32011, format!("task_id '{tid}' not found"), None)),
                    Some(rec) if !principal.can_access(&rec.owner_principal, &rec.shared_with) => {
                        Err((-32003, format!("permission denied for task_id '{tid}'"), None))
                    }
                    Some(rec) => {
                        if rec.earliest_seq > 1 && after_seq.saturating_add(1) < rec.earliest_seq {
                            Err((
                                -32013,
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

        _ => {
            if let Some(req_id) = id {
                let _ = out_tx.send(rpc_err(
                    req_id,
                    -32601,
                    format!("method not found: '{method}'"),
                    None,
                ));
            }
        }
    }
}

async fn handle_ctx_fork(
    state: &AppState,
    principal: &PrincipalContext,
    params: &Value,
) -> Result<Value, (i32, String)> {
    let ikey = params
        .get("idempotency_key")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    if let Some(k) = ikey {
        if let Some(cached) = state.oasp_runtime.lookup_idempotent(&principal.id, "ctx", k).await {
            return Ok(cached);
        }
    }

    let parent_ctx_id = params
        .get("parent_ctx_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    let parent_rec = if let Some(ref pid) = parent_ctx_id {
        let found = state.oasp_runtime.contexts.read().await.get(pid).cloned();
        match found {
            None => return Err((-32010, format!("parent_ctx_id '{pid}' not found"))),
            Some(r) if !principal.can_access(&r.owner_principal, &r.shared_with) => {
                return Err((-32003, format!("permission denied for parent_ctx_id '{pid}'")));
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
        body["x_ominix_cache"] = json!({"semantic_boundaries": bounds});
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
            .await?;
        selected_replica_id = Some(rid);
        (aid, in_tok, cached, tier, cp)
    } else if let Some(cluster) = state.cluster.as_ref() {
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
                .map_err(|e| (-32000, e.to_string()))?;
            selected_replica_id = Some(lease.replica_id.clone());
            let up = lease.responses_upstream();
            let (status, val) = up
                .post_json(&body)
                .await
                .map_err(|(s, m)| (if s == 404 { -32010 } else { -32000 }, m))?;
            drop(lease);
            if status != 200 {
                let code = if status == 404 { -32010 } else { -32000 };
                let msg = val
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("cluster upstream ctx.fork failed")
                    .to_string();
                return Err((code, msg));
            }
            let aid = val.get("id").and_then(Value::as_str).map(str::to_string);
            let in_tok = val.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0);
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
            let cp = val.pointer("/usage/semantic_checkpoint").cloned().unwrap_or(Value::Null);
            (aid, in_tok, cached, tier, cp)
        } else if let Some(up) = should_use_upstream(state, &body) {
            let (status, val) = up
                .post_json(&body)
                .await
                .map_err(|(s, m)| (if s == 404 { -32010 } else { -32000 }, m))?;
            if status != 200 {
                let code = if status == 404 { -32010 } else { -32000 };
                let msg = val
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("upstream ctx.fork failed")
                    .to_string();
                return Err((code, msg));
            }
            let aid = val.get("id").and_then(Value::as_str).map(str::to_string);
            let in_tok = val.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0);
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
            let cp = val.pointer("/usage/semantic_checkpoint").cloned().unwrap_or(Value::Null);
            (aid, in_tok, cached, tier, cp)
        } else {
            let (val, _) = execute_responses_local(state, &body)
                .await
                .map_err(|(s, m)| (if s == 404 { -32010 } else { -32000 }, m))?;
            let aid = val.get("id").and_then(Value::as_str).map(str::to_string);
            let in_tok = val.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0);
            let cached = val
                .pointer("/usage/input_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cp = val.pointer("/usage/semantic_checkpoint").cloned().unwrap_or(Value::Null);
            (aid, in_tok, cached, "l1".to_string(), cp)
        }
    } else if let Some(up) = should_use_upstream(state, &body) {
        let (status, val) = up
            .post_json(&body)
            .await
            .map_err(|(s, m)| (if s == 404 { -32010 } else { -32000 }, m))?;
        if status != 200 {
            let code = if status == 404 { -32010 } else { -32000 };
            let msg = val
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("upstream ctx.fork failed")
                .to_string();
            return Err((code, msg));
        }
        let aid = val.get("id").and_then(Value::as_str).map(str::to_string);
        let in_tok = val.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0);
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
        let cp = val.pointer("/usage/semantic_checkpoint").cloned().unwrap_or(Value::Null);
        (aid, in_tok, cached, tier, cp)
    } else {
        let (val, _) = execute_responses_local(state, &body)
            .await
            .map_err(|(s, m)| (if s == 404 { -32010 } else { -32000 }, m))?;
        let aid = val.get("id").and_then(Value::as_str).map(str::to_string);
        let in_tok = val.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0);
        let cached = val
            .pointer("/usage/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cp = val.pointer("/usage/semantic_checkpoint").cloned().unwrap_or(Value::Null);
        (aid, in_tok, cached, "l1".to_string(), cp)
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
    });
    if !semantic_cp.is_null() {
        out["semantic_checkpoint"] = semantic_cp;
    }
    if let Some(k) = ikey {
        state.oasp_runtime.store_idempotent(&principal.id, "ctx", k, &out).await;
    }
    Ok(out)
}

async fn handle_task_submit(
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
        if let Some(cached) = state.oasp_runtime.lookup_idempotent(&principal.id, "task", k).await {
            let _ = out_tx.send(rpc_ok(req_id, cached));
            return;
        }
    }

    let modality = params
        .get("modality")
        .and_then(Value::as_str)
        .unwrap_or("llm")
        .to_ascii_lowercase();
    if !matches!(modality.as_str(), "llm" | "asr" | "tts") {
        let _ = out_tx.send(rpc_err(
            req_id,
            -32030,
            format!(
                "modality '{modality}' is not supported on this OASP worker (supported: 'llm', 'asr', 'tts')"
            ),
            None,
        ));
        return;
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
                    -32602,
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
                    -32602,
                    "modality 'tts' requires 'text' or 'input' string",
                    None,
                ));
                return;
            }
        }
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
            let _ = out_tx.send(rpc_err(req_id, -32012, format!("group_id '{gid}' not found"), None));
            return;
        };
        if !principal.can_access(&g.owner_principal, &g.shared_with) {
            let _ = out_tx.send(rpc_err(
                req_id,
                -32003,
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
                -32014,
                format!("group '{gid}' is closed (state='{}', sealed={})", g.state, g.sealed),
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

    let ctx_rec = if let Some(ref cid) = ctx_id {
        let found = state.oasp_runtime.contexts.read().await.get(cid).cloned();
        match found {
            None => {
                // Roll back group task reservation on ctx error
                if let Some(ref gid) = group_id {
                    if let Some(g) = state.oasp_runtime.groups.write().await.get_mut(gid) {
                        g.task_ids.retain(|t| t != &task_id);
                    }
                }
                let _ = out_tx.send(rpc_err(req_id, -32010, format!("ctx_id '{cid}' not found"), None));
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
                    -32003,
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

    let sched_val = params
        .get("schedule")
        .cloned()
        .or(group_default_sched)
        .unwrap_or_else(|| json!({}));
    let req_class = sched_val
        .get("class")
        .and_then(Value::as_str)
        .unwrap_or("agent");
    let req_priority = sched_val
        .get("priority")
        .and_then(Value::as_u64)
        .map(|p| p.min(255) as u8)
        .unwrap_or_else(|| class_default_priority(req_class));
    let (class, priority, clamped) = principal.clamp_schedule(req_class, req_priority);
    let preemptible = sched_val
        .get("preemptible")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| class_default_preemptible(&class));

    let replica_id = if modality == "asr" || modality == "tts" {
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
    }
    body["x_ominix_schedule"] = engine_sched;

    let shared_with = parse_acl_share_with(&params);
    {
        let mut tasks = state.oasp_runtime.tasks.write().await;
        tasks.insert(
            task_id.clone(),
            TaskRecord {
                task_id: task_id.clone(),
                owner_principal: principal.id.clone(),
                shared_with,
                group_id: group_id.clone(),
                modality: modality.clone(),
                model: model.clone(),
                replica_id: None,
                state: "queued".to_string(),
                class: class.clone(),
                priority,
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
        "replica_id": replica_id,
        "state": "queued",
        "deduplicated": false,
        "effective_schedule": {
            "class": class,
            "priority": priority,
            "preemptible": preemptible,
            "clamped": clamped,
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
        // and Mode A contention-deferral events!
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
                        st_exec
                            .oasp_runtime
                            .emit_task_event(
                                &tid_exec,
                                json!({
                                    "type": "task.failed",
                                    "status": err.http_status(),
                                    "code": -32000,
                                    "error_code": err.error_code(),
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

#[allow(clippy::too_many_arguments)]
async fn run_upstream_oasp_task(
    state: &AppState,
    upstream: &ResponsesUpstream,
    task_id: &str,
    owner_principal: String,
    parent_ctx_id: Option<String>,
    model: String,
    replica_id: String,
    cache_write: bool,
    body: Value,
    t_submit: Instant,
) {
    state.active_responses.fetch_add(1, Ordering::Relaxed);
    let resp_res = upstream.post_sse(&body).await;
    let up_resp = match resp_res {
        Ok(r) => r,
        Err((status, msg)) => {
            state.active_responses.fetch_sub(1, Ordering::Relaxed);
            if status == 422 || msg.contains("deadline_unachievable") {
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({"type": "task.deadline_missed", "code": -32020, "message": msg}),
                    )
                    .await;
                state.oasp_runtime.on_task_terminal(state, task_id, "deadline_missed").await;
            } else {
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({"type": "task.failed", "status": status, "message": msg}),
                    )
                    .await;
                state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
            }
            return;
        }
    };

    let mut stream = up_resp.bytes_stream();
    let mut buf = String::new();
    let mut first_token_ms: Option<u64> = None;
    let mut outcome = "failed";

    while let Some(chunk) = stream.next().await {
        let bytes = match chunk {
            Ok(b) => b,
            Err(e) => {
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({"type": "task.failed", "message": format!("upstream stream error: {e}")}),
                    )
                    .await;
                break;
            }
        };
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf.drain(..=pos);
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            match ev["type"].as_str().unwrap_or("") {
                "oasp.prefill" => {
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({
                                "type": "task.prefilling",
                                "tokens_done": ev["tokens_done"],
                                "tokens_total": ev["tokens_total"],
                            }),
                        )
                        .await;
                }
                "oasp.preempted" => {
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({
                                "type": "task.preempted",
                                "preemption_mode": "pause_in_slot",
                                "tokens_checkpointed": ev["tokens_done"],
                                "tokens_total": ev["tokens_total"],
                            }),
                        )
                        .await;
                }
                "response.output_text.delta" => {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(t_submit.elapsed().as_millis() as u64);
                    }
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({"type": "task.delta", "kind": "text", "delta": ev["delta"]}),
                        )
                        .await;
                }
                "response.reasoning_text.delta" => {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(t_submit.elapsed().as_millis() as u64);
                    }
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({"type": "task.delta", "kind": "reasoning", "delta": ev["delta"]}),
                        )
                        .await;
                }
                "response.output_item.added" => {
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({"type": "task.delta", "kind": "tool_call_start", "item": ev["item"]}),
                        )
                        .await;
                }
                "response.function_call_arguments.delta" => {
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({
                                "type": "task.delta",
                                "kind": "tool_call_args",
                                "item_id": ev["item_id"],
                                "delta": ev["delta"],
                            }),
                        )
                        .await;
                }
                "response.completed" | "response.incomplete" => {
                    let resp_obj = &ev["response"];
                    let output_ctx_id = if cache_write && ev["type"] == "response.completed" {
                        let cid = next_id("ctx");
                        let anchor_id = resp_obj.get("id").and_then(Value::as_str).map(str::to_string);
                        let tok_cnt = resp_obj
                            .pointer("/usage/total_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let tier = resp_obj
                            .pointer("/usage/kv_tier")
                            .and_then(Value::as_str)
                            .unwrap_or("l1")
                            .to_string();
                        let mut contexts = state.oasp_runtime.contexts.write().await;
                        if let Some(ref pid) = parent_ctx_id {
                            if let Some(p) = contexts.get_mut(pid) {
                                p.children.push(cid.clone());
                            }
                        }
                        contexts.insert(
                            cid.clone(),
                            ContextRecord {
                                ctx_id: cid.clone(),
                                parent_ctx_id: parent_ctx_id.clone(),
                                owner_principal: owner_principal.clone(),
                                shared_with: HashSet::new(),
                                anchor_id,
                                model: model.clone(),
                                token_count: tok_cnt,
                                tier,
                                replica_id: replica_id.clone(),
                                pinned_until_ms: None,
                                created_at_ms: now_ms(),
                                children: Vec::new(),
                            },
                        );
                        Some(cid)
                    } else {
                        None
                    };
                    let total_ms = t_submit.elapsed().as_millis() as u64;
                    let out_toks = resp_obj
                        .pointer("/usage/output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let ttft_ms = first_token_ms.unwrap_or(total_ms);
                    let decode_ms = total_ms.saturating_sub(ttft_ms);
                    let tok_per_s = if decode_ms > 0 && out_toks > 0 {
                        ((out_toks as f64) / (decode_ms as f64 / 1000.0) * 10.0).round() / 10.0
                    } else {
                        0.0
                    };
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({
                                "type": "task.completed",
                                "status": resp_obj["status"],
                                "output_ctx_id": output_ctx_id,
                                "output": resp_obj["output"],
                                "usage": resp_obj["usage"],
                                "timing": {
                                    "ttft_ms": ttft_ms,
                                    "total_ms": total_ms,
                                    "decode_ms": decode_ms,
                                    "tok_per_s": tok_per_s,
                                }
                            }),
                        )
                        .await;
                    outcome = "completed";
                }
                "response.cancelled" => {
                    state
                        .oasp_runtime
                        .emit_task_event(task_id, json!({"type": "task.cancelled", "reason": "engine_cancelled"}))
                        .await;
                    outcome = "cancelled";
                }
                "response.failed" => {
                    let code = ev.pointer("/error/code").and_then(Value::as_str).unwrap_or("");
                    let msg = ev
                        .pointer("/error/message")
                        .and_then(Value::as_str)
                        .unwrap_or("upstream failed");
                    if code == "deadline_unachievable" || msg == "deadline_unachievable" {
                        state
                            .oasp_runtime
                            .emit_task_event(
                                task_id,
                                json!({"type": "task.deadline_missed", "code": -32020, "message": msg}),
                            )
                            .await;
                        outcome = "deadline_missed";
                    } else {
                        state
                            .oasp_runtime
                            .emit_task_event(task_id, json!({"type": "task.failed", "message": msg}))
                            .await;
                        outcome = "failed";
                    }
                }
                _ => {}
            }
        }
    }

    state.active_responses.fetch_sub(1, Ordering::Relaxed);
    state.oasp_runtime.on_task_terminal(state, task_id, outcome).await;
}

#[allow(clippy::too_many_arguments)]
async fn run_local_oasp_task(
    state: &AppState,
    task_id: &str,
    owner_principal: String,
    parent_ctx_id: Option<String>,
    model: String,
    replica_id: String,
    cache_write: bool,
    body: Value,
    t_submit: Instant,
) {
    match execute_responses_local(state, &body).await {
        Ok((resp_obj, emitted_calls)) => {
            if let Some(items) = resp_obj["output"].as_array() {
                for item in items {
                    if item["type"] == "message" {
                        if let Some(parts) = item["content"].as_array() {
                            for p in parts {
                                if let Some(t) = p["text"].as_str().filter(|s| !s.is_empty()) {
                                    state
                                        .oasp_runtime
                                        .emit_task_event(
                                            task_id,
                                            json!({"type": "task.delta", "kind": "text", "delta": t}),
                                        )
                                        .await;
                                }
                            }
                        }
                    }
                }
            }
            for (item_id, call_id, name, args) in emitted_calls {
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({
                            "type": "task.delta",
                            "kind": "tool_call",
                            "item_id": item_id,
                            "call_id": call_id,
                            "name": name,
                            "arguments": args,
                        }),
                    )
                    .await;
            }
            let output_ctx_id = if cache_write && resp_obj["status"] == "completed" {
                let cid = next_id("ctx");
                let anchor_id = resp_obj.get("id").and_then(Value::as_str).map(str::to_string);
                let tok_cnt = resp_obj
                    .pointer("/usage/total_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let mut contexts = state.oasp_runtime.contexts.write().await;
                if let Some(ref pid) = parent_ctx_id {
                    if let Some(p) = contexts.get_mut(pid) {
                        p.children.push(cid.clone());
                    }
                }
                contexts.insert(
                    cid.clone(),
                    ContextRecord {
                        ctx_id: cid.clone(),
                        parent_ctx_id,
                        owner_principal,
                        shared_with: HashSet::new(),
                        anchor_id,
                        model,
                        token_count: tok_cnt,
                        tier: "l1".to_string(),
                        replica_id,
                        pinned_until_ms: None,
                        created_at_ms: now_ms(),
                        children: Vec::new(),
                    },
                );
                Some(cid)
            } else {
                None
            };
            let total_ms = t_submit.elapsed().as_millis() as u64;
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.completed",
                        "status": resp_obj["status"],
                        "output_ctx_id": output_ctx_id,
                        "output": resp_obj["output"],
                        "usage": resp_obj["usage"],
                        "timing": {"ttft_ms": total_ms, "total_ms": total_ms, "decode_ms": 0, "tok_per_s": 0.0},
                    }),
                )
                .await;
            state.oasp_runtime.on_task_terminal(state, task_id, "completed").await;
        }
        Err((status, msg)) => {
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({"type": "task.failed", "status": status, "message": msg}),
                )
                .await;
    state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
        }
    }
}

/// Execute an OASP `modality: "asr"` task via `state.inference_tx` (`InferenceRequest::Transcribe`).
async fn run_local_oasp_asr_task(
    state: &AppState,
    task_id: &str,
    model: String,
    file: String,
    params: &Value,
    t_submit: Instant,
) {
    let language = params
        .get("language")
        .or_else(|| params.pointer("/input/language"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let expected_backend = match model.to_ascii_lowercase().as_str() {
        m if m.contains("qwen3-asr") => Some("qwen3-asr".to_string()),
        m if m.contains("paraformer") => Some("paraformer".to_string()),
        _ => None,
    };
    let req = TranscriptionRequest {
        file,
        model: Some(model.clone()),
        language,
        response_format: Some("json".to_string()),
    };
    let (resp_tx, resp_rx) = oneshot::channel();
    if state
        .inference_tx
        .send(InferenceRequest::Transcribe {
            request: req,
            expected_backend,
            response_tx: resp_tx,
        })
        .await
        .is_err()
    {
        state
            .oasp_runtime
            .emit_task_event(
                task_id,
                json!({"type": "task.failed", "status": 500, "message": "inference channel closed"}),
            )
            .await;
        state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
        return;
    }

    match tokio::time::timeout(Duration::from_secs(300), resp_rx).await {
        Ok(Ok(Ok(trans))) => {
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.delta",
                        "kind": "transcript",
                        "delta": trans.text,
                        "language": trans.language,
                    }),
                )
                .await;
            let total_ms = t_submit.elapsed().as_millis() as u64;
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.completed",
                        "status": "completed",
                        "modality": "asr",
                        "model": model,
                        "text": trans.text,
                        "output": [{
                            "type": "transcript",
                            "text": trans.text,
                            "language": trans.language,
                            "duration": trans.duration,
                        }],
                        "timing": { "ttft_ms": total_ms, "total_ms": total_ms },
                    }),
                )
                .await;
            state.oasp_runtime.on_task_terminal(state, task_id, "completed").await;
        }
        Ok(Ok(Err(e))) => {
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({"type": "task.failed", "status": 500, "message": format!("ASR failed: {e}")}),
                )
                .await;
            state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
        }
        Ok(Err(_)) => {
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({"type": "task.failed", "status": 500, "message": "ASR worker dropped response"}),
                )
                .await;
            state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
        }
        Err(_) => {
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({"type": "task.failed", "status": 504, "message": "ASR timed out"}),
                )
                .await;
            state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
        }
    }
}

/// Execute an OASP `modality: "tts"` task via `state.inference_tx`
/// (`InferenceRequest::Qwen3Tts` by default, or `InferenceRequest::Speech` for GPT-SoVITS).
async fn run_local_oasp_tts_task(
    state: &AppState,
    task_id: &str,
    model: String,
    text: String,
    params: &Value,
    t_submit: Instant,
) {
    let voice = params
        .get("voice")
        .or_else(|| params.pointer("/input/voice"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let language = params
        .get("language")
        .or_else(|| params.pointer("/input/language"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let speed = params
        .get("speed")
        .or_else(|| params.pointer("/input/speed"))
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let instruct = params
        .get("instruct")
        .or_else(|| params.get("prompt"))
        .or_else(|| params.pointer("/input/instruct"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let response_format = params
        .get("response_format")
        .or_else(|| params.get("format"))
        .or_else(|| params.pointer("/input/response_format"))
        .and_then(Value::as_str)
        .unwrap_or("wav")
        .to_string();
    let reference_audio_b64 = params
        .get("reference_audio")
        .or_else(|| params.pointer("/input/reference_audio"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (resp_tx, resp_rx) = oneshot::channel();
    let inf_req = if model.to_ascii_lowercase().contains("sovits") {
        InferenceRequest::Speech {
            request: SpeechRequest {
                model: Some(model.clone()),
                input: text,
                voice,
                response_format: response_format.clone(),
                speed,
                reference_audio: reference_audio_b64,
                language,
                instruct,
            },
            response_tx: resp_tx,
        }
    } else if let Some(ref ref_b64) = reference_audio_b64 {
        let audio_bytes = match base64::engine::general_purpose::STANDARD.decode(ref_b64) {
            Ok(b) => b,
            Err(e) => {
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({"type": "task.failed", "status": 400, "message": format!("invalid reference_audio base64: {e}")}),
                    )
                    .await;
                state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
                return;
            }
        };
        InferenceRequest::Qwen3Tts(TtsRequest::SpeechClone {
            request: SpeechCloneRequest {
                input: text,
                reference_audio: audio_bytes,
                language: language.unwrap_or_else(|| "chinese".to_string()),
                speed,
                instruct,
            },
            response_tx: resp_tx,
        })
    } else {
        InferenceRequest::Qwen3Tts(TtsRequest::Speech {
            request: SpeechRequest {
                model: Some(model.clone()),
                input: text,
                voice,
                response_format: response_format.clone(),
                speed,
                reference_audio: None,
                language,
                instruct,
            },
            response_tx: resp_tx,
        })
    };

    if state.inference_tx.send(inf_req).await.is_err() {
        state
            .oasp_runtime
            .emit_task_event(
                task_id,
                json!({"type": "task.failed", "status": 500, "message": "inference channel closed"}),
            )
            .await;
        state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
        return;
    }

    match tokio::time::timeout(Duration::from_secs(300), resp_rx).await {
        Ok(Ok(Ok(audio_bytes))) => {
            let audio_b64 = base64::engine::general_purpose::STANDARD.encode(&audio_bytes);
            let byte_len = audio_bytes.len();
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.delta",
                        "kind": "audio",
                        "format": response_format,
                        "sample_rate": 24_000,
                        "audio_base64": audio_b64,
                        "bytes": byte_len,
                    }),
                )
                .await;
            let total_ms = t_submit.elapsed().as_millis() as u64;
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.completed",
                        "status": "completed",
                        "modality": "tts",
                        "model": model,
                        "output": [{
                            "type": "audio",
                            "format": response_format,
                            "sample_rate": 24_000,
                            "audio_base64": audio_b64,
                            "bytes": byte_len,
                        }],
                        "timing": { "ttft_ms": total_ms, "total_ms": total_ms },
                    }),
                )
                .await;
            state.oasp_runtime.on_task_terminal(state, task_id, "completed").await;
        }
        Ok(Ok(Err(e))) => {
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({"type": "task.failed", "status": 500, "message": format!("TTS failed: {e}")}),
                )
                .await;
            state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
        }
        Ok(Err(_)) => {
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({"type": "task.failed", "status": 500, "message": "TTS worker dropped response"}),
                )
                .await;
            state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
        }
        Err(_) => {
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({"type": "task.failed", "status": 504, "message": "TTS timed out"}),
                )
                .await;
            state.oasp_runtime.on_task_terminal(state, task_id, "failed").await;
        }
    }
}

fn principal_from_request(req: &Request) -> PrincipalContext {
    if let Some(p) = req
        .headers()
        .get("x-ominix-principal")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let max_prio = req
            .headers()
            .get("x-ominix-max-priority")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(255);
        return PrincipalContext::for_principal(p, false, max_prio);
    }
    PrincipalContext::local_default()
}

/// GET /v1/oasp/ws — LAN / Cluster WebSocket transport for `OASP/1.0-draft`
#[handler]
pub async fn oasp_ws(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?.clone();
    let principal = principal_from_request(req);
    WebSocketUpgrade::new()
        .upgrade(req, res, |ws| handle_oasp_websocket(ws, state, principal))
        .await
}

async fn handle_oasp_websocket(mut ws: WebSocket, state: AppState, principal: PrincipalContext) {
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
    let mut state_push_task: Option<tokio::task::JoinHandle<()>> = None;

    loop {
        let msg = tokio::select! {
            maybe_out = out_rx.recv() => {
                if let Some(text) = maybe_out {
                    if ws.send(WsMessage::text(text)).await.is_err() {
                        break;
                    }
                }
                continue;
            }
            maybe_in = ws.recv() => {
                match maybe_in {
                    Some(Ok(m)) => m,
                    _ => break,
                }
            }
        };
        if msg.is_close() {
            break;
        }
        let Ok(text) = msg.as_str() else {
            continue;
        };
        handle_oasp_frame(text, &state, &principal, &out_tx, &mut state_push_task).await;
    }

    if let Some(h) = state_push_task {
        h.abort();
    }
}

/// Resolve the configured Unix Domain Socket path for same-host `OASP/1.0-draft` IPC.
/// Set `OMINIX_OASP_SOCKET=off` to disable the UDS listener.
pub fn resolve_oasp_socket_path() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("OMINIX_OASP_SOCKET") {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    std::env::var_os("HOME").map(|h| Path::new(&h).join(".ominix").join("oasp.sock"))
}

/// Spawn the same-host Unix Domain Socket NDJSON listener (mode `0600`, `SO_PEERCRED` identity).
#[cfg(unix)]
pub fn spawn_oasp_uds_listener(path: PathBuf, state: AppState) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if path.exists() {
        let _ = std::fs::remove_file(&path);
    }
    let listener = tokio::net::UnixListener::bind(&path)?;
    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    tracing::info!(
        "OASP/1.0-draft Unix Domain Socket listening on unix://{} (mode 0600)",
        path.display()
    );

    tokio::spawn(async move {
        loop {
            match listener.accept().await {
                Ok((stream, _addr)) => {
                    let principal = stream
                        .peer_cred()
                        .ok()
                        .map(|cred| PrincipalContext::for_principal(format!("unix:uid:{}", cred.uid()), true, 255))
                        .unwrap_or_else(PrincipalContext::local_default);
                    let st = state.clone();
                    tokio::spawn(async move {
                        handle_oasp_uds_conn(stream, st, principal).await;
                    });
                }
                Err(e) => {
                    tracing::warn!("OASP UDS accept error: {e}");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
    });
    Ok(())
}

#[cfg(unix)]
async fn handle_oasp_uds_conn(
    stream: tokio::net::UnixStream,
    state: AppState,
    principal: PrincipalContext,
) {
    let (read_half, mut write_half) = stream.into_split();
    let mut lines = BufReader::new(read_half).lines();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
    let mut state_push_task: Option<tokio::task::JoinHandle<()>> = None;

    loop {
        tokio::select! {
            maybe_out = out_rx.recv() => {
                let Some(mut text) = maybe_out else { break };
                text.push('\n');
                if write_half.write_all(text.as_bytes()).await.is_err() {
                    break;
                }
            }
            maybe_line = lines.next_line() => {
                match maybe_line {
                    Ok(Some(line)) => {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            handle_oasp_frame(trimmed, &state, &principal, &out_tx, &mut state_push_task).await;
                        }
                    }
                    _ => break,
                }
            }
        }
    }

    if let Some(h) = state_push_task {
        h.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::InferenceRequest;
    use crate::server_config::ServerConfig;
    use crate::types::{
        ChatChoice, ChatCompletionResponse, ChatMessage, ChatUsage, MessageContent, ResponseStore,
    };
    use tokio::sync::broadcast;

    fn test_state(inference_tx: mpsc::Sender<InferenceRequest>, replay_cap: usize) -> AppState {
        let (training_tx, _training_rx) = mpsc::channel(1);
        let (progress_tx, _) = broadcast::channel(1);
        let (download_tx, _download_rx) = mpsc::channel(1);
        let (download_progress_tx, _) = broadcast::channel(1);
        AppState {
            inference_tx,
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
            active_responses: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            oasp_runtime: Arc::new(OaspRuntime::with_replay_capacity(replay_cap)),
            cluster: None,
        }
    }

    async fn call_inproc(
        state: &AppState,
        principal: &PrincipalContext,
        req: Value,
    ) -> Value {
        let expected_id = req["id"].clone();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut push_h = None;
        handle_oasp_frame(&req.to_string(), state, principal, &tx, &mut push_h).await;
        if let Some(h) = push_h {
            h.abort();
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), rx.recv()).await {
                let v: Value = serde_json::from_str(&raw).unwrap();
                if v.get("id") == Some(&expected_id) {
                    return v;
                }
            }
        }
        panic!("timed out waiting for response to {req}");
    }

    #[tokio::test]
    async fn oasp_phase1_conformance_idempotency_acl_groups_and_bounded_replay() {
        let (tx, mut rx) = mpsc::channel::<InferenceRequest>(32);
        let worker = tokio::spawn(async move {
            while let Some(req) = rx.recv().await {
                if let InferenceRequest::Chat {
                    request,
                    response_tx,
                } = req
                {
                    tokio::spawn(async move {
                        let last = request
                            .messages
                            .last()
                            .and_then(|m| m.content.as_ref())
                            .map(|c| c.as_text().to_string())
                            .unwrap_or_default();
                        if last.contains("FAIL") {
                            let _ = response_tx.send(Err(eyre::eyre!("simulated failure")));
                            return;
                        }
                        if last.contains("SLOW") {
                            tokio::time::sleep(Duration::from_millis(250)).await;
                        }
                        let resp = ChatCompletionResponse {
                            id: "chatcmpl-oasp".into(),
                            object: "chat.completion".into(),
                            created: 1,
                            model: request.model,
                            choices: vec![ChatChoice {
                                index: 0,
                                message: ChatMessage {
                                    role: "assistant".into(),
                                    content: Some(MessageContent::Text(format!("reply:{last}"))),
                                    reasoning_content: None,
                                    tool_calls: None,
                                    tool_call_id: None,
                                },
                                finish_reason: "stop".into(),
                            }],
                            usage: ChatUsage {
                                prompt_tokens: 40,
                                completion_tokens: 6,
                                total_tokens: 46,
                            },
                        };
                        let _ = response_tx.send(Ok(resp));
                    });
                }
            }
        });

        // Replay cap = 2 so we can deterministically trigger `-32013 replay_cursor_expired`!
        let state = test_state(tx, 2);
        let alice = PrincipalContext::for_principal("tenant:alice", false, 255);
        let bob_low = PrincipalContext::for_principal("tenant:bob", false, 80);

        // Load machine-checked Phase 1 conformance fixture manifest
        let fixture_raw = include_str!("../../tests/oasp_conformance.json");
        let fixtures: Value = serde_json::from_str(fixture_raw).expect("valid conformance JSON");
        assert_eq!(fixtures["protocol"], "oasp/1.0-draft");
        assert!(fixtures["cases"].as_array().unwrap().len() >= 6);

        // 1. oasp/hello returns draft protocol, engine_epoch_id, principal_id, and bounded limits
        let hello = call_inproc(
            &state,
            &bob_low,
            json!({"jsonrpc": "2.0", "id": 1, "method": "oasp/hello", "params": {"telemetry": {"engine_state_interval_ms": 0}}}),
        )
        .await;
        assert_eq!(hello["result"]["protocol"], "oasp/1.0-draft");
        assert!(!hello["result"]["engine_epoch_id"].as_str().unwrap().is_empty());
        assert_eq!(hello["result"]["principal_id"], "tenant:bob");
        assert_eq!(hello["result"]["limits"]["replay_capacity_events"], 2);
        assert_eq!(hello["result"]["limits"]["max_priority"], 80);

        // 2. ctx.fork idempotency + principal ownership + ACL share_with
        let c1 = call_inproc(
            &state,
            &alice,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "ctx.fork",
                "params": {"idempotency_key": "k-ctx-1", "model": "qwen3", "items": [{"role": "user", "content": "Alice private root"}], "warm": "eager"}
            }),
        )
        .await;
        let alice_ctx = c1["result"]["ctx_id"].as_str().unwrap().to_string();
        assert_eq!(c1["result"]["deduplicated"], false);

        let c1_retry = call_inproc(
            &state,
            &alice,
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "ctx.fork",
                "params": {"idempotency_key": "k-ctx-1", "model": "qwen3", "items": [{"role": "user", "content": "Alice private root"}], "warm": "eager"}
            }),
        )
        .await;
        assert_eq!(c1_retry["result"]["ctx_id"], alice_ctx);
        assert_eq!(c1_retry["result"]["deduplicated"], true);

        // Bob cannot inspect Alice's private context (-32003 permission_denied)
        let bob_denied = call_inproc(
            &state,
            &bob_low,
            json!({"jsonrpc": "2.0", "id": 4, "method": "ctx.inspect", "params": {"ctx_id": alice_ctx}}),
        )
        .await;
        assert_eq!(bob_denied["error"]["code"], -32003);

        // 3. task.submit idempotency + privilege clamping for bob_low (max_priority=80)
        let t_bob = call_inproc(
            &state,
            &bob_low,
            json!({
                "jsonrpc": "2.0", "id": 5, "method": "task.submit",
                "params": {
                    "idempotency_key": "k-task-1",
                    "model": "qwen3",
                    "delta": "FAST_CLAMP",
                    "schedule": {"class": "interactive", "priority": 220}
                }
            }),
        )
        .await;
        let bob_tid = t_bob["result"]["task_id"].as_str().unwrap().to_string();
        assert_eq!(t_bob["result"]["effective_schedule"]["clamped"], true);
        assert_eq!(t_bob["result"]["effective_schedule"]["priority"], 80);
        assert_eq!(t_bob["result"]["effective_schedule"]["class"], "batch");

        let t_bob_retry = call_inproc(
            &state,
            &bob_low,
            json!({
                "jsonrpc": "2.0", "id": 6, "method": "task.submit",
                "params": {"idempotency_key": "k-task-1", "model": "qwen3", "delta": "FAST_CLAMP"}
            }),
        )
        .await;
        assert_eq!(t_bob_retry["result"]["task_id"], bob_tid);
        assert_eq!(t_bob_retry["result"]["deduplicated"], true);

        // Wait for bob_tid to emit >= 3 events (queued + delta + completed) -> ring cap 2 evicts seq=1!
        tokio::time::sleep(Duration::from_millis(80)).await;
        let expired = call_inproc(
            &state,
            &bob_low,
            json!({"jsonrpc": "2.0", "id": 7, "method": "task.attach", "params": {"task_id": bob_tid, "after_seq": 0}}),
        )
        .await;
        assert_eq!(expired["error"]["code"], -32013);
        let earliest = expired["error"]["data"]["earliest_seq"].as_u64().unwrap();
        assert!(earliest >= 2);
        // Attaching at earliest-1 succeeds cleanly
        let ok_attach = call_inproc(
            &state,
            &bob_low,
            json!({"jsonrpc": "2.0", "id": 8, "method": "task.attach", "params": {"task_id": bob_tid, "after_seq": earliest - 1}}),
        )
        .await;
        assert_eq!(ok_attach["result"]["state"], "completed");

        // 4. Open `all` group does NOT prematurely satisfy before `group.seal`, rejects late submit with -32014
        let g_open = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 9, "method": "group.create", "params": {"policy": "all", "shared_ctx_id": alice_ctx}}),
        )
        .await;
        let g_open_id = g_open["result"]["group_id"].as_str().unwrap().to_string();
        assert_eq!(g_open["result"]["sealed"], false);

        let _ = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 10, "method": "task.submit", "params": {"group_id": g_open_id, "delta": "PART1"}}),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        let gst_unsealed = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 11, "method": "group.status", "params": {"group_id": g_open_id}}),
        )
        .await;
        assert_eq!(gst_unsealed["result"]["completed"], 1);
        assert_eq!(gst_unsealed["result"]["satisfied"], false, "unsealed `all` group must NOT satisfy prematurely");

        // Sealing now satisfies the group; late submit returns -32014 group_closed
        let sealed = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 12, "method": "group.seal", "params": {"group_id": g_open_id}}),
        )
        .await;
        assert_eq!(sealed["result"]["state"], "satisfied");

        let late = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 13, "method": "task.submit", "params": {"group_id": g_open_id, "delta": "LATE"}}),
        )
        .await;
        assert_eq!(late["error"]["code"], -32014);

        // 5. Impossible quorum (`quorum: 2`, `expected_members: 2`) -> 1 failure fails group & cancels slow sibling
        let g_q = call_inproc(
            &state,
            &alice,
            json!({
                "jsonrpc": "2.0", "id": 14, "method": "group.create",
                "params": {"policy": {"quorum": 2}, "expected_members": 2, "shared_ctx_id": alice_ctx}
            }),
        )
        .await;
        let gq_id = g_q["result"]["group_id"].as_str().unwrap().to_string();
        let _ = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 15, "method": "task.submit", "params": {"group_id": gq_id, "delta": "SLOW_BRANCH"}}),
        )
        .await;
        let _ = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 16, "method": "task.submit", "params": {"group_id": gq_id, "delta": "FAIL_BRANCH"}}),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        let gq_st = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 17, "method": "group.status", "params": {"group_id": gq_id}}),
        )
        .await;
        assert_eq!(gq_st["result"]["state"], "failed");
        assert_eq!(gq_st["result"]["cancelled"], 1);

        // 6. Real UDS listener (`0600`, SO_PEERCRED) round-trip + race group
        let tmp = tempfile::tempdir().unwrap();
        let sock_path = tmp.path().join("oasp.sock");
        spawn_oasp_uds_listener(sock_path.clone(), state.clone()).unwrap();
        let stream = tokio::net::UnixStream::connect(&sock_path).await.unwrap();
        let (r, mut w) = stream.into_split();
        let mut reader = BufReader::new(r).lines();
        let req_line = json!({"jsonrpc": "2.0", "id": 99, "method": "oasp/hello", "params": {"telemetry": {"engine_state_interval_ms": 0}}}).to_string() + "\n";
        w.write_all(req_line.as_bytes()).await.unwrap();
        let raw = reader.next_line().await.unwrap().unwrap();
        let uds_hello: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(uds_hello["result"]["protocol"], "oasp/1.0-draft");
        assert!(uds_hello["result"]["principal_id"].as_str().unwrap().starts_with("unix:uid:"));

        drop(w);
        drop(reader);
        drop(state);
        worker.abort();
    }

    #[tokio::test]
    async fn oasp_multimodal_asr_tts_and_cluster_loading_model_events() {
        use crate::cluster::node_agent::{
            build_node_agent_router, MemoryTelemetry, NodeAgentConfig, NodeAgentRuntime,
            StartWorkerRequest, WorkerHandle, WorkerInfo,
        };
        use crate::cluster::policy::{ClusterConfig, ClusterMode, ModelPolicy, NodeConfig};
        use crate::cluster::ClusterScheduler;
        use crate::types::TranscriptionResponse;

        // Mock local inference thread handling ASR (`Transcribe`) and TTS (`Qwen3Tts::Speech`, `SpeechClone`).
        let (tx, mut rx) = mpsc::channel::<InferenceRequest>(32);
        let worker = tokio::spawn(async move {
            while let Some(req) = rx.recv().await {
                match req {
                    InferenceRequest::Transcribe {
                        request,
                        response_tx,
                        ..
                    } => {
                        let _ = response_tx.send(Ok(TranscriptionResponse {
                            text: format!("transcript:{}", request.file),
                            language: request.language.or(Some("en".into())),
                            duration: Some(1.25),
                        }));
                    }
                    InferenceRequest::Qwen3Tts(TtsRequest::Speech {
                        request,
                        response_tx,
                    }) => {
                        let wav = format!("RIFF-MOCK-TTS:{}", request.input).into_bytes();
                        let _ = response_tx.send(Ok(wav));
                    }
                    InferenceRequest::Qwen3Tts(TtsRequest::SpeechClone {
                        request,
                        response_tx,
                    }) => {
                        let wav = format!(
                            "RIFF-MOCK-CLONE:{}:{}",
                            request.input,
                            request.reference_audio.len()
                        )
                        .into_bytes();
                        let _ = response_tx.send(Ok(wav));
                    }
                    _ => {}
                }
            }
        });

        // Spin up a mock `ominix-node` hosting a cold `Qwen4-35B-A3B` Responses worker (80ms boot).
        let agent_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let node_rt = Arc::new(NodeAgentRuntime::with_hooks(
            NodeAgentConfig {
                node_id: "ms004".into(),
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
                    wired_gb: 115.5 + extra,
                    active_gb: 40.0,
                    free_reclaimable_gb: 90.0 - extra,
                    ..MemoryTelemetry::default()
                }
            }),
            Some(Arc::new(
                |_wid: String, port: u16, _req: StartWorkerRequest| {
                    Box::pin(async move {
                        let (stop_tx, stop_rx) = oneshot::channel::<()>();
                        #[handler]
                        async fn h_ok(res: &mut Response) {
                            res.render(Json(json!({"status": "ok"})));
                        }
                        #[handler]
                        async fn h_resp(res: &mut Response) {
                            let ev1 = json!({"type": "response.output_text.delta", "delta": "hello from cold qwen4"});
                            let ev2 = json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_qwen4_1",
                                    "object": "response",
                                    "status": "completed",
                                    "model": "Qwen4-35B-A3B",
                                    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello from cold qwen4"}]}],
                                    "usage": {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17, "kv_tier": "l1"}
                                }
                            });
                            res.headers_mut().insert(
                                salvo::http::header::CONTENT_TYPE,
                                "text/event-stream".parse().unwrap(),
                            );
                            res.write_body(format!("data: {ev1}\n\ndata: {ev2}\n\ndata: [DONE]\n\n"))
                                .ok();
                        }
                        let router = Router::new()
                            .push(Router::with_path("health").get(h_ok))
                            .push(Router::with_path("v1/responses").post(h_resp));
                        let join = tokio::spawn(async move {
                            tokio::time::sleep(Duration::from_millis(80)).await;
                            let acceptor =
                                TcpListener::new(format!("127.0.0.1:{port}")).bind().await;
                            let server = Server::new(acceptor);
                            tokio::select! {
                                _ = server.serve(router) => {}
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
        let agent_router = build_node_agent_router(node_rt);
        let agent_acc = TcpListener::new(format!("127.0.0.1:{agent_port}"))
            .bind()
            .await;
        let agent_task = tokio::spawn(async move {
            Server::new(agent_acc).serve(agent_router).await;
        });
        tokio::time::sleep(Duration::from_millis(25)).await;

        let cluster_cfg = ClusterConfig {
            mode: ClusterMode::ModeA,
            nodes: vec![NodeConfig {
                node_id: "ms004".into(),
                agent_url: format!("http://127.0.0.1:{agent_port}"),
                worker_host: Some("127.0.0.1".into()),
                total_mem_gb: 256.0,
                soft_wired_gb: None,
                hard_wired_gb: None,
                port_range_start: 8014,
                port_range_end: 8080,
                token: None,
                roles: vec![],
                dedicated_elastic: false,
                preference_penalty_gb: 0.0,
            }],
            models: vec![ModelPolicy {
                model_id: "Qwen4-35B-A3B".into(),
                enabled: true,
                aliases: vec![],
                modality: "llm".into(),
                endpoints: vec![],
                pinned: false,
                min_replicas: 0,
                max_replicas: 1,
                idle_ttl_secs: 600,
                min_resident_secs: 120,
                est_wired_gb: 24.0,
                tp_size: 1,
                launch_cmd: vec!["mock".into()],
                launch_env: HashMap::new(),
                health_path: "/health".into(),
                startup_timeout_secs: 10,
                max_slots: 8,
                scale_out_queue_depth: None,
                scale_out_sustain_ms: None,
                preferred_nodes: vec!["ms004".into()],
                static_upstreams: vec![],
                is_primary_distributed: false,
                local_in_process: false,
                max_model_len: None,
                max_output_tokens: None,
            }],
            ..ClusterConfig::default()
        };
        let sched = ClusterScheduler::new(cluster_cfg);
        sched.refresh_node_telemetry().await;

        let mut state = test_state(tx, 64);
        state.cluster = Some(sched.clone());
        let alice = PrincipalContext::for_principal("tenant:alice", true, 255);

        // 1. oasp/hello advertises cold Qwen4 model with state: "cold"
        let hello = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 1, "method": "oasp/hello", "params": {"telemetry": {"engine_state_interval_ms": 0}}}),
        )
        .await;
        let models = hello["result"]["models"].as_array().unwrap();
        let qwen_m = models.iter().find(|m| m["id"] == "Qwen4-35B-A3B").unwrap();
        assert_eq!(qwen_m["state"], "cold");

        // 2. OASP task.submit modality="asr" routes through state.inference_tx and emits transcript delta + completed
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let mut push_h = None;
        handle_oasp_frame(
            &json!({
                "jsonrpc": "2.0", "id": 10, "method": "task.submit",
                "params": {"modality": "asr", "model": "qwen3-asr", "file": "ZmFrZV9hdWRpbw==", "language": "en"}
            })
            .to_string(),
            &state,
            &alice,
            &out_tx,
            &mut push_h,
        )
        .await;
        let mut saw_asr_completed = false;
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && !saw_asr_completed {
            if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), out_rx.recv()).await {
                let v: Value = serde_json::from_str(&raw).unwrap();
                if v.pointer("/params/type") == Some(&json!("task.completed"))
                    && v.pointer("/params/modality") == Some(&json!("asr"))
                {
                    assert_eq!(v["params"]["text"], "transcript:ZmFrZV9hdWRpbw==");
                    saw_asr_completed = true;
                }
            }
        }
        assert!(saw_asr_completed, "expected OASP ASR task.completed event");

        // 3. OASP task.submit modality="tts" (preset + clone) routes through state.inference_tx
        handle_oasp_frame(
            &json!({
                "jsonrpc": "2.0", "id": 11, "method": "task.submit",
                "params": {"modality": "tts", "model": "qwen3-tts", "text": "Hello cluster!", "voice": "vivian"}
            })
            .to_string(),
            &state,
            &alice,
            &out_tx,
            &mut push_h,
        )
        .await;
        let mut saw_tts_completed = false;
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && !saw_tts_completed {
            if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), out_rx.recv()).await {
                let v: Value = serde_json::from_str(&raw).unwrap();
                if v.pointer("/params/type") == Some(&json!("task.completed"))
                    && v.pointer("/params/modality") == Some(&json!("tts"))
                {
                    let b64 = v["params"]["output"][0]["audio_base64"].as_str().unwrap();
                    let decoded = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
                    assert_eq!(decoded, b"RIFF-MOCK-TTS:Hello cluster!");
                    saw_tts_completed = true;
                }
            }
        }
        assert!(saw_tts_completed, "expected OASP TTS task.completed event");

        // 4. OASP task.submit modality="tts" with reference_audio exercises SpeechClone
        let ref_b64 = base64::engine::general_purpose::STANDARD.encode(b"FAKE_REF_WAV_BYTES");
        handle_oasp_frame(
            &json!({
                "jsonrpc": "2.0", "id": 12, "method": "task.submit",
                "params": {"modality": "tts", "text": "Cloned voice", "reference_audio": ref_b64}
            })
            .to_string(),
            &state,
            &alice,
            &out_tx,
            &mut push_h,
        )
        .await;
        let mut saw_clone_completed = false;
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && !saw_clone_completed {
            if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), out_rx.recv()).await {
                let v: Value = serde_json::from_str(&raw).unwrap();
                if v.pointer("/params/type") == Some(&json!("task.completed"))
                    && v.pointer("/params/modality") == Some(&json!("tts"))
                {
                    let b64 = v["params"]["output"][0]["audio_base64"].as_str().unwrap();
                    let decoded = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
                    assert_eq!(decoded, b"RIFF-MOCK-CLONE:Cloned voice:18");
                    saw_clone_completed = true;
                }
            }
        }
        assert!(saw_clone_completed, "expected OASP TTS clone task.completed event");

        // 5. OASP task.submit for cold Qwen4 emits `task.queued` with `reason: "loading_model"` then completes!
        handle_oasp_frame(
            &json!({
                "jsonrpc": "2.0", "id": 13, "method": "task.submit",
                "params": {"modality": "llm", "model": "Qwen4-35B-A3B", "delta": "Wake up cold model"}
            })
            .to_string(),
            &state,
            &alice,
            &out_tx,
            &mut push_h,
        )
        .await;
        let mut saw_loading_model = false;
        let mut output_ctx_id: Option<String> = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && output_ctx_id.is_none() {
            if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), out_rx.recv()).await {
                let v: Value = serde_json::from_str(&raw).unwrap();
                if v.pointer("/params/type") == Some(&json!("task.queued"))
                    && v.pointer("/params/reason") == Some(&json!("loading_model"))
                {
                    saw_loading_model = true;
                }
                if v.pointer("/params/type") == Some(&json!("task.completed"))
                    && v.pointer("/params/output_ctx_id").and_then(Value::as_str).is_some()
                {
                    output_ctx_id = v["params"]["output_ctx_id"].as_str().map(str::to_string);
                }
            }
        }
        assert!(saw_loading_model, "expected OASP task.queued reason=loading_model event");
        let cid = output_ctx_id.expect("expected output_ctx_id from cold Qwen4 task");

        // 6. ctx.pin on output_ctx_id protects Qwen4 replica from forced idle eviction until ctx.unpin!
        let pin_res = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 14, "method": "ctx.pin", "params": {"ctx_id": cid, "ttl_ms": 60000}}),
        )
        .await;
        assert_eq!(pin_res["result"]["ok"], true);
        let ev_while_pinned = sched.run_maintenance_sweep(true).await;
        assert!(ev_while_pinned.is_empty(), "pinned OASP ctx must block idle eviction");

        let unpin_res = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 15, "method": "ctx.unpin", "params": {"ctx_id": cid}}),
        )
        .await;
        assert_eq!(unpin_res["result"]["ok"], true);
        let ev_after_unpin = sched.run_maintenance_sweep(true).await;
        assert_eq!(ev_after_unpin.len(), 1, "unpinned replica should evict cleanly");

        if let Some(h) = push_h {
            h.abort();
        }
        agent_task.abort();
        worker.abort();
    }

    #[tokio::test]
    async fn oasp_unsealed_all_group_supports_multiturn_agent_race_and_early_cancel() {
        let (tx, mut rx) = mpsc::channel::<InferenceRequest>(32);
        let worker = tokio::spawn(async move {
            while let Some(req) = rx.recv().await {
                if let InferenceRequest::Chat {
                    request,
                    response_tx,
                } = req
                {
                    tokio::spawn(async move {
                        let prompt = request
                            .messages
                            .last()
                            .and_then(|m| m.content.as_ref())
                            .map(|c| c.as_text().to_string())
                            .unwrap_or_default();
                        if prompt.contains("SLOW_AGENT") {
                            tokio::time::sleep(Duration::from_secs(5)).await;
                        }
                        let _ = response_tx.send(Ok(ChatCompletionResponse {
                            id: "chatcmpl-race".into(),
                            object: "chat.completion".into(),
                            created: 1,
                            model: request.model,
                            choices: vec![ChatChoice {
                                index: 0,
                                message: ChatMessage {
                                    role: "assistant".into(),
                                    content: Some(MessageContent::Text(format!("OK:{prompt}"))),
                                    reasoning_content: None,
                                    tool_calls: None,
                                    tool_call_id: None,
                                },
                                finish_reason: "stop".into(),
                            }],
                            usage: ChatUsage {
                                prompt_tokens: 12,
                                completion_tokens: 4,
                                total_tokens: 16,
                            },
                        }));
                    });
                }
            }
        });

        let state = test_state(tx, 16);
        let alice = PrincipalContext::local_default();

        // Create unsealed `policy: "all"` group for 3 multi-turn racing agent sessions
        let grp = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 1, "method": "group.create", "params": {"policy": "all"}}),
        )
        .await;
        let gid = grp["result"]["group_id"].as_str().unwrap().to_string();

        // Racer A finishes Turn 1 and submits Turn 2 while Racer B & C are mid-flight
        let _t_a1 = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 2, "method": "task.submit", "params": {"group_id": gid, "delta": "FAST_TURN_1"}}),
        )
        .await;
        let _t_b1 = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 3, "method": "task.submit", "params": {"group_id": gid, "delta": "SLOW_AGENT_B"}}),
        )
        .await;
        let _t_c1 = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 4, "method": "task.submit", "params": {"group_id": gid, "delta": "SLOW_AGENT_C"}}),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(80)).await;

        // Group must remain open after Racer A's Turn 1 completes, accepting Turn 2
        let t_a2 = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 5, "method": "task.submit", "params": {"group_id": gid, "delta": "FAST_TURN_2"}}),
        )
        .await;
        assert!(t_a2["result"]["task_id"].as_str().is_some());
        tokio::time::sleep(Duration::from_millis(80)).await;

        // Verifier passes for Racer A -> coordinator calls group.cancel -> cancels losing in-flight B & C
        let cancel_res = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 6, "method": "group.cancel", "params": {"group_id": gid, "reason": "winner_verified"}}),
        )
        .await;
        assert_eq!(cancel_res["result"]["state"], "cancelled");

        let st = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 7, "method": "group.status", "params": {"group_id": gid}}),
        )
        .await;
        assert_eq!(st["result"]["state"], "cancelled");
        assert_eq!(st["result"]["completed"], 2);
        assert_eq!(st["result"]["cancelled"], 2);

        // Any subsequent turn from a losing agent is immediately rejected with -32014 (group_closed)
        let late = call_inproc(
            &state,
            &alice,
            json!({"jsonrpc": "2.0", "id": 8, "method": "task.submit", "params": {"group_id": gid, "delta": "LOSER_NEXT_TURN"}}),
        )
        .await;
        assert_eq!(late["error"]["code"], -32014);

        drop(state);
        worker.abort();
    }
}

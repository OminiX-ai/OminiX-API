//! OASP/1.0-draft core types, ACL principal context, and §13 error code helpers
//! aligned 100% with [`oasp_sdk::protocol`] and [`oasp_sdk::error`].

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use oasp_sdk::{GroupPolicy, OaspErrorCode, WorkloadClass};
use serde_json::{json, Value};
use tokio::sync::{mpsc, Semaphore};
use tokio::task::AbortHandle;

pub const DEFAULT_ENGINE_STATE_INTERVAL_MS: u64 = 500;
pub const DEFAULT_REPLAY_CAPACITY_EVENTS: usize = 2_048;
pub const DEFAULT_REPLAY_TTL_MS: u64 = 300_000;
pub const DEFAULT_IDEMPOTENCY_TTL_MS: u64 = 900_000;

static NEXT_OASP_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn next_id(prefix: &str) -> String {
    format!("{prefix}_{}", NEXT_OASP_SEQ.fetch_add(1, Ordering::Relaxed))
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn parse_workload_class(class: &str) -> WorkloadClass {
    match class.trim().to_ascii_lowercase().as_str() {
        "interactive" => WorkloadClass::Interactive,
        "control" => WorkloadClass::Control,
        "agent" => WorkloadClass::Agent,
        "batch" => WorkloadClass::Batch,
        "background" => WorkloadClass::Background,
        _ => WorkloadClass::Agent,
    }
}

pub fn workload_class_str(class: WorkloadClass) -> &'static str {
    match class {
        WorkloadClass::Interactive => "interactive",
        WorkloadClass::Control => "control",
        WorkloadClass::Agent => "agent",
        WorkloadClass::Batch => "batch",
        WorkloadClass::Background => "background",
    }
}

pub fn class_default_priority(class: &str) -> u8 {
    match parse_workload_class(class) {
        WorkloadClass::Interactive => 220,
        WorkloadClass::Control => 190,
        WorkloadClass::Agent => 140,
        WorkloadClass::Batch => 80,
        WorkloadClass::Background => 20,
    }
}

pub fn class_for_priority(prio: u8) -> &'static str {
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

pub fn class_default_preemptible(class: &str) -> bool {
    matches!(
        parse_workload_class(class),
        WorkloadClass::Batch | WorkloadClass::Background
    )
}

/// Parse an OASP [`GroupPolicy`] from a JSON parameter (`"all" | "race" | {"quorum": k}`).
pub fn parse_group_policy(v: Option<&Value>) -> Result<GroupPolicy, String> {
    match v {
        None => Ok(GroupPolicy::All),
        Some(Value::String(s)) => match s.as_str() {
            "all" => Ok(GroupPolicy::All),
            "race" => Ok(GroupPolicy::Race),
            other => Err(format!("unsupported group policy: '{other}'")),
        },
        Some(Value::Object(map)) => {
            if let Some(k) = map.get("quorum").and_then(Value::as_u64) {
                if k == 0 {
                    return Err("quorum must be >= 1".to_string());
                }
                Ok(GroupPolicy::Quorum(k as usize))
            } else {
                Err("group policy object must specify {\"quorum\": k}".to_string())
            }
        }
        _ => Err("invalid group policy".to_string()),
    }
}

/// Serialize a [`GroupPolicy`] into its canonical OASP JSON wire form.
pub fn group_policy_json(policy: &GroupPolicy) -> Value {
    serde_json::to_value(policy).unwrap_or_else(|_| json!("all"))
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

    pub fn can_access(&self, owner: &str, shared_with: &HashSet<String>) -> bool {
        self.is_admin || owner == self.id || shared_with.contains(&self.id)
    }

    pub fn clamp_schedule(&self, requested_class: &str, requested_priority: u8) -> (String, u8, bool) {
        if requested_priority > self.max_priority {
            let clamped_prio = self.max_priority;
            let clamped_class = class_for_priority(clamped_prio).to_string();
            (clamped_class, clamped_prio, true)
        } else {
            let normalized = workload_class_str(parse_workload_class(requested_class)).to_string();
            (normalized, requested_priority, false)
        }
    }
}

pub fn parse_acl_share_with(params: &Value) -> HashSet<String> {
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

pub(super) struct TaskSubscriber {
    pub tx: mpsc::UnboundedSender<String>,
    /// Live handoff watermark: only events with `seq > min_live_seq` are forwarded live,
    /// preventing duplicates during atomic `task.attach` replay.
    pub min_live_seq: u64,
}

#[allow(dead_code)]
pub struct TaskRecord {
    pub task_id: String,
    pub session_id: String,
    pub owner_principal: String,
    pub shared_with: HashSet<String>,
    pub input_ctx_id: Option<String>,
    pub output_ctx_id: Option<String>,
    pub group_id: Option<String>,
    pub modality: String,
    pub model: String,
    pub replica_id: Option<String>,
    pub state: String,
    pub class: String,
    pub priority: u8,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub ttft_ms: Option<u64>,
    pub total_ms: Option<u64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub abort_handle: Option<AbortHandle>,
    pub next_seq: u64,
    pub earliest_seq: u64,
    pub events: VecDeque<Value>,
    pub(super) subscribers: Vec<TaskSubscriber>,
}

pub fn rpc_ok(id: Value, result: Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

pub fn rpc_err(
    id: Value,
    code: OaspErrorCode,
    message: impl Into<String>,
    data: Option<Value>,
) -> String {
    let mut err = json!({"code": code.as_i32(), "message": message.into()});
    if let Some(d) = data {
        err["data"] = d;
    }
    json!({"jsonrpc": "2.0", "id": id, "error": err}).to_string()
}

/// Map an upstream HTTP status / symbolic error code / error message into canonical
/// OASP/1.0-draft §13 [`OaspErrorCode`] and symbolic `error_code` string.
pub fn classify_upstream_error(status: u16, symbolic: &str, msg: &str) -> (OaspErrorCode, &'static str) {
    let sym = symbolic.to_ascii_lowercase();
    let low = msg.to_ascii_lowercase();

    if sym.contains("context_window_exceeded")
        || sym.contains("context_length_exceeded")
        || low.contains("context_window_exceeded")
        || low.contains("context_length_exceeded")
        || low.contains("maximum context length")
    {
        return (OaspErrorCode::ContextLengthExceeded, "context_window_exceeded");
    }
    if sym.contains("deadline_unachievable")
        || sym.contains("deadline_missed")
        || low.contains("deadline_unachievable")
        || status == 422
    {
        return (OaspErrorCode::DeadlineMissed, "deadline_missed");
    }
    if sym.contains("overloaded_shed")
        || sym.contains("admission_queue_full")
        || sym.contains("wired_memory_cap_exceeded")
        || low.contains("overloaded_shed")
        || matches!(status, 429 | 503 | 507)
    {
        return (OaspErrorCode::OverloadedShed, "overloaded_shed");
    }
    if sym.contains("preempted_unrecoverable") || low.contains("preempted_unrecoverable") {
        return (OaspErrorCode::PreemptedUnrecoverable, "preempted_unrecoverable");
    }
    if sym.contains("constraint_invalid") || low.contains("constraint_invalid") {
        return (OaspErrorCode::ConstraintInvalid, "constraint_invalid");
    }
    (OaspErrorCode::UpstreamError, "upstream_error")
}

/// Validate an optional `generation.output_constraint` JSON object per OASP/1.0 §13 (`-32031`).
pub fn validate_output_constraint(v: &Value) -> Result<(), String> {
    let Some(obj) = v.as_object() else {
        return Err("output_constraint must be a JSON object".to_string());
    };
    if obj.is_empty() {
        return Err("output_constraint must not be empty".to_string());
    }
    if let Some(kind) = obj.get("type").and_then(Value::as_str) {
        if !matches!(kind, "json_schema" | "json_object" | "regex" | "grammar") {
            return Err(format!("unsupported output_constraint type '{kind}'"));
        }
        if kind == "json_schema" && !obj.get("schema").is_some_and(Value::is_object) {
            return Err("output_constraint type 'json_schema' requires an object 'schema'".to_string());
        }
        if kind == "regex"
            && !obj
                .get("pattern")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        {
            return Err("output_constraint type 'regex' requires non-empty string 'pattern'".to_string());
        }
    }
    Ok(())
}

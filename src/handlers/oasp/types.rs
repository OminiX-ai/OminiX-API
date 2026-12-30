//! OASP/1.0-draft core types, ACL principal context, and §13 error code helpers
//! aligned 100% with [`oasp_sdk::protocol`] and [`oasp_sdk::error`].

use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::{BinaryHeap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use oasp_sdk::{GroupPolicy, OaspErrorCode, WorkloadClass};
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot, Semaphore};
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

/// Server-side Layer-1 default OASP workload class derived from `ModelCatalogEntry`
/// (`qos_reserved`, `LatencyClass`, `ModelModality`) and request modality string.
/// Applied ONLY when neither the client (`params.schedule`) nor the task's `group`
/// explicitly specified a `class`/`priority`.
pub fn default_class_for_modality_and_catalog(
    modality: &str,
    catalog_entry: Option<&crate::backend::ModelCatalogEntry>,
) -> (&'static str, &'static str) {
    if let Some(entry) = catalog_entry {
        if entry.qos_reserved || entry.latency_class == crate::backend::LatencyClass::Realtime {
            return ("interactive", "model_catalog");
        }
        match entry.modality {
            crate::backend::ModelModality::Asr
            | crate::backend::ModelModality::Tts
            | crate::backend::ModelModality::RealtimeH3 => {
                return ("interactive", "model_catalog");
            }
            crate::backend::ModelModality::Ocr => return ("control", "model_catalog"),
            crate::backend::ModelModality::ImageGen | crate::backend::ModelModality::Embed => {
                return ("batch", "model_catalog");
            }
            _ => {}
        }
        if entry.latency_class == crate::backend::LatencyClass::Batch {
            return ("batch", "model_catalog");
        }
    }
    match modality.trim().to_ascii_lowercase().as_str() {
        "asr" | "tts" | "realtime_h3" | "realtime_voice" => ("interactive", "modality_default"),
        "ocr" | "wam" | "robotics" | "world_action_model" => ("control", "modality_default"),
        "image" | "image_gen" | "video" | "h3" | "embed" | "embedding" => ("batch", "modality_default"),
        "search" | "searxng" | "agent_search" | "agent_reach" | "web_read" => ("agent", "modality_default"),
        _ => ("agent", "modality_default"),
    }
}

/// Resolved 3-layer OASP effective schedule:
/// Layer 1 (Server ModelCatalog / Modality baseline)
///   <- overridden by Layer 2 (Group default / Client explicit intent)
///   <- clamped by Layer 3 (Principal authority cap).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedSchedule {
    pub class: String,
    pub priority: u8,
    pub preemptible: bool,
    pub clamped: bool,
    pub source: &'static str,
}

pub fn resolve_oasp_schedule(
    client_sched: Option<&Value>,
    group_sched: Option<&Value>,
    modality: &str,
    catalog_entry: Option<&crate::backend::ModelCatalogEntry>,
    principal: &PrincipalContext,
) -> ResolvedSchedule {
    let client_has_class = client_sched
        .and_then(|v| v.get("class"))
        .and_then(Value::as_str)
        .is_some();
    let client_has_prio = client_sched
        .and_then(|v| v.get("priority"))
        .and_then(Value::as_u64)
        .is_some();
    let group_has_class = group_sched
        .and_then(|v| v.get("class"))
        .and_then(Value::as_str)
        .is_some();
    let group_has_prio = group_sched
        .and_then(|v| v.get("priority"))
        .and_then(Value::as_u64)
        .is_some();

    let (sched_val, base_source) = if client_has_class || client_has_prio {
        (client_sched, "client")
    } else if group_has_class || group_has_prio {
        (group_sched, "group_default")
    } else {
        (client_sched.or(group_sched), "server_default")
    };

    let (default_cls, default_src) = default_class_for_modality_and_catalog(modality, catalog_entry);
    let source = if base_source == "server_default" {
        default_src
    } else {
        base_source
    };

    let req_prio_explicit = sched_val
        .and_then(|v| v.get("priority"))
        .and_then(Value::as_u64)
        .map(|p| p.min(255) as u8);
    let req_class = sched_val
        .and_then(|v| v.get("class"))
        .and_then(Value::as_str)
        .unwrap_or_else(|| {
            if let Some(p) = req_prio_explicit {
                class_for_priority(p)
            } else {
                default_cls
            }
        });
    let req_priority = req_prio_explicit.unwrap_or_else(|| class_default_priority(req_class));

    let (class, priority, clamped) = principal.clamp_schedule(req_class, req_priority);
    let preemptible = client_sched
        .or(group_sched)
        .and_then(|v| v.get("preemptible"))
        .and_then(Value::as_bool)
        .unwrap_or_else(|| class_default_preemptible(&class));

    ResolvedSchedule {
        class,
        priority,
        preemptible,
        clamped,
        source,
    }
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
    /// Engine-materialized or gateway-tracked semantic boundary anchors for this context.
    pub anchors: Vec<Value>,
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


#[cfg(test)]
mod schedule_resolution_tests {
    use super::*;

    #[test]
    fn resolves_three_layer_oasp_priority_for_asr_tts_ocr_and_overrides() {
        let admin = PrincipalContext::local_default();
        let limited = PrincipalContext::for_principal("bench-tenant", false, 140);

        // 1. ASR & TTS without client hint automatically promote to interactive (220, non-preemptible)
        let asr = resolve_oasp_schedule(None, None, "asr", None, &admin);
        assert_eq!(asr.class, "interactive");
        assert_eq!(asr.priority, 220);
        assert!(!asr.preemptible);
        assert!(!asr.clamped);
        assert_eq!(asr.source, "modality_default");

        let tts = resolve_oasp_schedule(None, None, "tts", None, &admin);
        assert_eq!(tts.class, "interactive");
        assert_eq!(tts.priority, 220);

        // 2. OCR defaults to control (190); LLM/search/agent_search default to agent (140); video defaults to batch (80)
        let ocr = resolve_oasp_schedule(None, None, "ocr", None, &admin);
        assert_eq!(ocr.class, "control");
        assert_eq!(ocr.priority, 190);

        let llm = resolve_oasp_schedule(None, None, "llm", None, &admin);
        assert_eq!(llm.class, "agent");
        assert_eq!(llm.priority, 140);

        let video = resolve_oasp_schedule(None, None, "video", None, &admin);
        assert_eq!(video.class, "batch");
        assert_eq!(video.priority, 80);
        assert!(video.preemptible);

        let search = resolve_oasp_schedule(None, None, "search", None, &admin);
        assert_eq!(search.class, "agent");
        assert_eq!(search.priority, 140);

        let agent_search = resolve_oasp_schedule(None, None, "agent_search", None, &admin);
        assert_eq!(agent_search.class, "agent");
        assert_eq!(agent_search.priority, 140);

        // 3. Offline ASR client can explicitly downgrade itself to batch (80, preemptible)
        let offline_asr = resolve_oasp_schedule(Some(&json!({"class": "batch"})), None, "asr", None, &admin);
        assert_eq!(offline_asr.class, "batch");
        assert_eq!(offline_asr.priority, 80);
        assert!(offline_asr.preemptible);
        assert_eq!(offline_asr.source, "client");

        // 4. Limited principal requesting interactive (220) is clamped to max_priority (140)
        let clamped = resolve_oasp_schedule(Some(&json!({"class": "interactive"})), None, "llm", None, &limited);
        assert_eq!(clamped.class, "agent");
        assert_eq!(clamped.priority, 140);
        assert!(clamped.clamped);
        assert_eq!(clamped.source, "client");
    }

    #[tokio::test]
    async fn priority_gate_wakes_highest_priority_first_and_is_cancel_safe() {
        let gate = PriorityGate::new(1);
        let (first_permit, wait0) = gate.acquire(100).await;
        assert_eq!(wait0, 0);

        let order = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut handles = Vec::new();
        for prio in [20u8, 140, 220, 80] {
            let g = gate.clone();
            let ord = order.clone();
            handles.push(tokio::spawn(async move {
                let (_p, _) = g.acquire(prio).await;
                ord.lock().unwrap().push(prio);
            }));
            tokio::task::yield_now().await;
        }
        // Also queue a cancelled high-priority waiter to verify zero permit leak
        let cancelled = {
            let g = gate.clone();
            tokio::spawn(async move {
                let _ = g.acquire(250).await;
            })
        };
        tokio::task::yield_now().await;
        cancelled.abort();
        let _ = cancelled.await;

        drop(first_permit);
        for h in handles {
            h.await.unwrap();
        }
        assert_eq!(*order.lock().unwrap(), vec![220, 140, 80, 20]);

        // Gate must have full capacity restored after all permits drop
        let (_final_p, _) = gate.acquire(10).await;
    }
}

// -----------------------------------------------------------------------------
// Cancellation-safe OASP Priority Queue Semaphore & HTTP Schedule Resolution
// -----------------------------------------------------------------------------

struct PriorityWaiter {
    priority: u8,
    seq: u64,
    tx: oneshot::Sender<PriorityPermit>,
}

impl PartialEq for PriorityWaiter {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}
impl Eq for PriorityWaiter {}

impl PartialOrd for PriorityWaiter {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for PriorityWaiter {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| Reverse(self.seq).cmp(&Reverse(other.seq)))
    }
}

struct PriorityGateState {
    available: usize,
    next_seq: u64,
    waiters: BinaryHeap<PriorityWaiter>,
}

/// Async concurrency limiter that wakes queued requests strictly by OASP `priority`
/// (highest `u8` first, FIFO within the same priority) with leak-proof RAII permits.
pub struct PriorityGate {
    state: Mutex<PriorityGateState>,
}

pub struct PriorityPermit {
    gate: Arc<PriorityGate>,
}

impl Drop for PriorityPermit {
    fn drop(&mut self) {
        self.gate.release();
    }
}

impl PriorityGate {
    pub fn new(max_permits: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(PriorityGateState {
                available: max_permits.max(1),
                next_seq: 0,
                waiters: BinaryHeap::new(),
            }),
        })
    }

    /// Acquire a permit in strict OASP priority order. Returns `(permit, queue_wait_ms)`.
    pub async fn acquire(self: &Arc<Self>, priority: u8) -> (PriorityPermit, u64) {
        let t0 = Instant::now();
        let rx_opt = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.available > 0 && st.waiters.is_empty() {
                st.available -= 1;
                None
            } else {
                let seq = st.next_seq;
                st.next_seq = st.next_seq.wrapping_add(1);
                let (tx, rx) = oneshot::channel();
                st.waiters.push(PriorityWaiter { priority, seq, tx });
                Some(rx)
            }
        };
        match rx_opt {
            None => (PriorityPermit { gate: self.clone() }, 0),
            Some(rx) => match rx.await {
                Ok(permit) => (permit, t0.elapsed().as_millis() as u64),
                Err(_) => (PriorityPermit { gate: self.clone() }, t0.elapsed().as_millis() as u64),
            },
        }
    }

    fn release(self: &Arc<Self>) {
        loop {
            let next = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(waiter) = st.waiters.pop() {
                    Some(waiter)
                } else {
                    st.available += 1;
                    None
                }
            };
            let Some(waiter) = next else {
                return;
            };
            let permit = PriorityPermit { gate: self.clone() };
            match waiter.tx.send(permit) {
                Ok(()) => return,
                Err(returned_permit) => {
                    // Waiter was cancelled before receiving; avoid recursive Drop by forgetting
                    // and looping to hand the slot to the next live waiter.
                    std::mem::forget(returned_permit);
                }
            }
        }
    }
}

/// Resolve OASP 3-layer service priority for an HTTP request using headers
/// (`X-OminiX-Class`/`X-OASP-Class`, `X-OminiX-Priority`/`X-OASP-Priority`, `X-OminiX-Preemptible`)
/// and/or JSON body (`schedule` / `x_ominix_schedule`), clamped by the request's Principal authority.
pub fn resolve_http_schedule(
    req: &salvo::Request,
    body: Option<&Value>,
    modality: &str,
) -> ResolvedSchedule {
    let principal = super::transport::principal_from_request(req);
    let mut merged = serde_json::Map::new();

    if let Some(sched) = body
        .and_then(|b| b.get("x_ominix_schedule").or_else(|| b.get("schedule")))
        .and_then(Value::as_object)
    {
        for (k, v) in sched {
            merged.insert(k.clone(), v.clone());
        }
    }

    let hdr_str = |names: &[&str]| -> Option<String> {
        for name in names {
            if let Some(v) = req
                .headers()
                .get(*name)
                .and_then(|h| h.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(v.to_string());
            }
        }
        None
    };

    if !merged.contains_key("class") {
        if let Some(c) = hdr_str(&["x-ominix-class", "x-oasp-class"]) {
            merged.insert("class".to_string(), json!(c));
        }
    }
    if !merged.contains_key("priority") {
        if let Some(p) = hdr_str(&["x-ominix-priority", "x-oasp-priority"])
            .and_then(|s| s.parse::<u8>().ok())
        {
            merged.insert("priority".to_string(), json!(p));
        }
    }
    if !merged.contains_key("preemptible") {
        if let Some(p) = hdr_str(&["x-ominix-preemptible", "x-oasp-preemptible"]) {
            let b = matches!(p.to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            merged.insert("preemptible".to_string(), json!(b));
        }
    }

    let client_sched = if merged.is_empty() {
        None
    } else {
        Some(Value::Object(merged))
    };
    resolve_oasp_schedule(client_sched.as_ref(), None, modality, None, &principal)
}

/// Attach standard OASP effective-schedule telemetry headers to an HTTP response.
pub fn apply_schedule_headers(
    res: &mut salvo::Response,
    sched: &ResolvedSchedule,
    queue_wait_ms: u64,
    contention_deferred_ms: Option<u64>,
) {
    let headers = res.headers_mut();
    let pairs: [(&str, String); 5] = [
        ("x-ominix-schedule-class", sched.class.clone()),
        ("x-ominix-schedule-priority", sched.priority.to_string()),
        ("x-ominix-schedule-source", sched.source.to_string()),
        ("x-ominix-schedule-clamped", sched.clamped.to_string()),
        ("x-ominix-queue-wait-ms", queue_wait_ms.to_string()),
    ];
    for (k, v) in pairs {
        if let (Ok(hk), Ok(hv)) = (
            salvo::http::header::HeaderName::from_bytes(k.as_bytes()),
            v.parse(),
        ) {
            headers.insert(hk, hv);
        }
    }
    if let Some(ms) = contention_deferred_ms {
        if let (Ok(hk), Ok(hv)) = (
            salvo::http::header::HeaderName::from_bytes(b"x-ominix-contention-deferred-ms"),
            ms.to_string().parse(),
        ) {
            headers.insert(hk, hv);
        }
    }
}

/// Inject the authoritative, Principal-clamped OASP schedule into `body["x_ominix_schedule"]`
/// while preserving any caller-supplied deadline/task metadata fields (`ttft_deadline_ms`,
/// `completion_deadline_ms`, `deadline_policy`, `task_id`) from `schedule` or `x_ominix_schedule`.
pub fn inject_resolved_schedule(body: &mut Value, sched: &ResolvedSchedule) {
    let Some(root) = body.as_object_mut() else {
        return;
    };
    let mut merged = serde_json::Map::new();
    for key in ["schedule", "x_ominix_schedule"] {
        if let Some(src) = root.get(key).and_then(Value::as_object) {
            for (k, v) in src {
                merged.insert(k.clone(), v.clone());
            }
        }
    }
    merged.insert("class".to_string(), json!(sched.class));
    merged.insert("priority".to_string(), json!(sched.priority));
    merged.insert("preemptible".to_string(), json!(sched.preemptible));
    root.remove("schedule");
    root.insert("x_ominix_schedule".to_string(), Value::Object(merged));
}

/// JSON-byte variant of [`inject_resolved_schedule`] for raw HTTP proxy forwarding
/// (`/v1/chat/completions` -> `dsv41-serve` / cluster / KDN upstreams).
pub fn inject_resolved_schedule_bytes(raw: Vec<u8>, sched: &ResolvedSchedule) -> Vec<u8> {
    let Ok(mut val) = serde_json::from_slice::<Value>(&raw) else {
        return raw;
    };
    if !val.is_object() {
        return raw;
    }
    inject_resolved_schedule(&mut val, sched);
    serde_json::to_vec(&val).unwrap_or(raw)
}

#[cfg(test)]
mod schedule_inject_tests {
    use super::*;

    #[test]
    fn inject_resolved_schedule_merges_and_enforces_clamped_priority() {
        let mut body = json!({
            "model": "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
            "messages": [{"role": "user", "content": "hi"}],
            "schedule": {
                "class": "interactive",
                "priority": 255,
                "ttft_deadline_ms": 1500,
                "deadline_policy": "drop_if_missed"
            }
        });
        let clamped_sched = ResolvedSchedule {
            class: "agent".to_string(),
            priority: 140,
            preemptible: false,
            clamped: true,
            source: "client",
        };
        inject_resolved_schedule(&mut body, &clamped_sched);
        assert!(body.get("schedule").is_none());
        let xs = body.get("x_ominix_schedule").expect("x_ominix_schedule");
        assert_eq!(xs["class"], "agent");
        assert_eq!(xs["priority"], 140);
        assert_eq!(xs["preemptible"], false);
        assert_eq!(xs["ttft_deadline_ms"], 1500);
        assert_eq!(xs["deadline_policy"], "drop_if_missed");

        let raw = serde_json::to_vec(&json!({"model": "m", "messages": []})).unwrap();
        let out = inject_resolved_schedule_bytes(
            raw,
            &ResolvedSchedule {
                class: "batch".to_string(),
                priority: 80,
                preemptible: true,
                clamped: false,
                source: "client",
            },
        );
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["x_ominix_schedule"]["class"], "batch");
        assert_eq!(parsed["x_ominix_schedule"]["priority"], 80);
        assert_eq!(parsed["x_ominix_schedule"]["preemptible"], true);
    }
}

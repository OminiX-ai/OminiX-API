//! Stateful OpenAI Responses API (HTTP SSE + WebSocket) and ADR 0002
//! `ominix-inference/v1` bidirectional JSON-RPC 2.0 server endpoints.
//!
//! Routes exposed via `router.rs`:
//! - `POST   /v1/responses`       — OpenAI Responses API (JSON + SSE)
//! - `DELETE /v1/responses/{id}`  — Delete a stored `ResponseAnchor`
//! - `GET    /v1/responses`       — OpenAI Responses WebSocket mode (`response.create`, `stream_id`)
//! - `GET    /v1/ominix/ws`       — ADR 0002 `ominix-inference/v1` JSON-RPC 2.0 (`engine/hello`,
//!                                  `response.create`, `session/hint`, `engine/state`)

use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use salvo::hyper::body::Bytes;
use salvo::prelude::*;
use salvo::websocket::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;

use crate::inference::InferenceRequest;
use crate::state::AppState;
use crate::types::{
    chat_response_to_responses_output, next_response_id, responses_input_to_messages,
    responses_tools_to_chat, select_semantic_checkpoint, ChatCompletionRequest,
    ChatCompletionResponse, ChatMessage, ResponseAnchor,
};

use super::helpers::{get_state, send_and_wait};

const RESPONSES_TIMEOUT: Duration = Duration::from_secs(300);
const ENGINE_STATE_PUSH_INTERVAL: Duration = Duration::from_millis(500);
const OMINIX_PROTOCOL_VERSION: &str = "ominix-inference/v1";
const SUPPORTED_CAPABILITIES: &[&str] = &[
    "responses.tool_continuation.v1",
    "cache.semantic_checkpoints.v1",
    "session.kv_hints.v1",
    "schedule.priority.v1",
    "engine.state_push.v1",
];

/// Optional upstream Responses backend (e.g., an OminiX DS4F `dsv41-serve` cluster
/// on `http://127.0.0.1:8000`) configured via environment variables:
/// - `OMINIX_RESPONSES_UPSTREAM_URL` (e.g. `http://127.0.0.1:8000`)
/// - `OMINIX_RESPONSES_UPSTREAM_TOKEN` (optional Bearer token)
/// - `OMINIX_RESPONSES_UPSTREAM_MODELS` (optional comma-separated allowlist; empty = all models)
#[derive(Clone)]
pub struct ResponsesUpstream {
    client: reqwest::Client,
    base_url: String,
    token: Option<String>,
    models: Option<Arc<BTreeSet<String>>>,
}

impl ResponsesUpstream {
    /// Construct an upstream pointing directly to a specific cluster replica base URL,
    /// reusing a shared pooled `reqwest::Client`.
    pub fn with_client(client: reqwest::Client, base_url: String, token: Option<String>) -> Self {
        Self {
            client,
            base_url: base_url.trim().trim_end_matches('/').to_string(),
            token,
            models: None,
        }
    }

    pub fn from_env() -> Option<Self> {
        let base_url = std::env::var("OMINIX_RESPONSES_UPSTREAM_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())?;
        let token = std::env::var("OMINIX_RESPONSES_UPSTREAM_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::var("OMINIX_RESPONSES_UPSTREAM_TOKEN_FILE")
                    .ok()
                    .and_then(|p| std::fs::read_to_string(p).ok())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        let timeout_secs = std::env::var("OMINIX_UPSTREAM_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1_800);
        let models = std::env::var("OMINIX_RESPONSES_UPSTREAM_MODELS")
            .ok()
            .map(|raw| {
                raw.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect::<BTreeSet<_>>()
            })
            .filter(|set| !set.is_empty())
            .map(Arc::new);
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(timeout_secs))
            .no_proxy()
            .build()
            .ok()?;
        Some(Self {
            client,
            base_url,
            token,
            models,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    pub fn configured_models(&self) -> Vec<String> {
        self.models
            .as_ref()
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn routes_model(&self, model: &str) -> bool {
        match &self.models {
            Some(set) => set.contains(model),
            None => true,
        }
    }

    fn responses_url(&self) -> String {
        if self.base_url.ends_with("/v1/responses") {
            self.base_url.clone()
        } else if self.base_url.ends_with("/v1") {
            format!("{}/responses", self.base_url)
        } else {
            format!("{}/v1/responses", self.base_url)
        }
    }

    pub async fn post_json(&self, body: &Value) -> Result<(u16, Value), (u16, String)> {
        let mut req = self
            .client
            .post(self.responses_url())
            .header(CONTENT_TYPE, "application/json")
            .json(body);
        if let Some(tok) = &self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| (502, format!("upstream /v1/responses failed: {e}")))?;
        let status = resp.status().as_u16();
        let val: Value = resp
            .json()
            .await
            .map_err(|e| (502, format!("invalid JSON from upstream /v1/responses: {e}")))?;
        Ok((status, val))
    }

    pub async fn post_sse(
        &self,
        body: &Value,
    ) -> Result<reqwest::Response, (u16, String)> {
        let mut req = self
            .client
            .post(self.responses_url())
            .header(CONTENT_TYPE, "application/json")
            .header(ACCEPT, "text/event-stream")
            .json(body);
        if let Some(tok) = &self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| (502, format!("upstream /v1/responses stream failed: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            return Err((status, text));
        }
        Ok(resp)
    }

    fn api_root(&self) -> String {
        if let Some(root) = self.base_url.strip_suffix("/v1/responses") {
            root.to_string()
        } else if let Some(root) = self.base_url.strip_suffix("/v1") {
            root.to_string()
        } else {
            self.base_url.clone()
        }
    }

    pub async fn oasp_state(&self) -> Option<Value> {
        let url = format!("{}/v1/oasp/state", self.api_root());
        let mut req = self.client.get(url).timeout(Duration::from_secs(2));
        if let Some(tok) = &self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req.send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        resp.json::<Value>().await.ok()
    }

    pub async fn get_models(&self) -> Option<Value> {
        let url = format!("{}/v1/models", self.api_root());
        let mut req = self.client.get(url).timeout(Duration::from_secs(5));
        if let Some(tok) = &self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req.send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        resp.json::<Value>().await.ok()
    }

    pub async fn post_chat_completions(
        &self,
        raw_body: Vec<u8>,
        accept: Option<&str>,
    ) -> Result<reqwest::Response, (u16, String)> {
        let url = format!("{}/v1/chat/completions", self.api_root());
        let mut req = self
            .client
            .post(url)
            .header(CONTENT_TYPE, "application/json")
            .body(raw_body);
        if let Some(acc) = accept {
            req = req.header(ACCEPT, acc);
        }
        if let Some(tok) = &self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        req.send()
            .await
            .map_err(|e| (502, format!("upstream /v1/chat/completions failed: {e}")))
    }

    pub async fn cancel_task(&self, id: &str) -> bool {
        let url = format!("{}/{}/cancel", self.responses_url(), id);
        let mut req = self.client.post(url).timeout(Duration::from_secs(3));
        if let Some(tok) = &self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        req.send().await.is_ok_and(|r| r.status().is_success())
    }

    pub async fn reprioritize_task(&self, id: &str, priority: u8, class: Option<&str>) -> bool {
        let url = format!("{}/v1/oasp/reprioritize", self.api_root());
        let mut body = json!({"id": id, "priority": priority});
        if let Some(c) = class {
            body["class"] = json!(c);
        }
        let mut req = self
            .client
            .post(url)
            .header(CONTENT_TYPE, "application/json")
            .timeout(Duration::from_secs(3))
            .json(&body);
        if let Some(tok) = &self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        req.send().await.is_ok_and(|r| r.status().is_success())
    }

    pub async fn delete_id(&self, id: &str) -> Result<(u16, Value), (u16, String)> {
        let url = format!("{}/{}", self.responses_url(), id);
        let mut req = self.client.delete(url);
        if let Some(tok) = &self.token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| (502, format!("upstream DELETE /v1/responses failed: {e}")))?;
        let status = resp.status().as_u16();
        let val: Value = resp
            .json()
            .await
            .unwrap_or_else(|_| json!({"id": id, "deleted": status == 200}));
        Ok((status, val))
    }
}

fn now_unix_s() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn estimate_messages_tokens(messages: &[ChatMessage]) -> u32 {
    let chars: usize = messages
        .iter()
        .map(|m| {
            m.content
                .as_ref()
                .map(|c| c.as_text().len())
                .unwrap_or(0)
                + m.tool_calls
                    .as_ref()
                    .map(|tcs| tcs.iter().map(|t| t.function.name.len() + t.function.arguments.len()).sum())
                    .unwrap_or(0)
        })
        .sum();
    (chars / 4).max(1) as u32
}

struct InflightGuard(Arc<std::sync::atomic::AtomicUsize>);
impl InflightGuard {
    fn acquire(counter: &Arc<std::sync::atomic::AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(counter))
    }
}
impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Core Responses execution used by HTTP `POST /v1/responses`, WebSocket `/v1/responses`,
/// and OASP `/v1/oasp/ws`. Returns `(final_response_json, emitted_tool_calls)`.
pub(crate) async fn execute_responses_local(
    state: &AppState,
    body: &Value,
) -> Result<(Value, Vec<(String, String, String, String)>), (u16, String)> {
    let requested_model = body.get("model").and_then(Value::as_str).unwrap_or("");
    if let Some(cluster) = state
        .ascend_cluster
        .as_ref()
        .filter(|c| c.routes_model(requested_model))
    {
        return cluster.execute_responses_turn(state, body).await;
    }

    let _guard = InflightGuard::acquire(&state.active_responses);

    let prev_anchor = if let Some(prev_id) = body.get("previous_response_id").and_then(Value::as_str)
    {
        let found = state.response_store.write().await.get(prev_id);
        match found {
            Some(anchor) => Some(anchor),
            None => {
                return Err((
                    404,
                    format!("previous_response_id '{prev_id}' not found"),
                ));
            }
        }
    } else {
        None
    };

    let instructions = body.get("instructions").and_then(Value::as_str);
    let delta_msgs = responses_input_to_messages(
        body.get("input"),
        if prev_anchor.is_some() { None } else { instructions },
    )
    .map_err(|e| (400, e))?;

    let mut messages = prev_anchor
        .as_ref()
        .map(|a| a.messages.clone())
        .unwrap_or_default();
    messages.extend(delta_msgs);
    if messages.is_empty() {
        return Err((400, "input is required".to_string()));
    }

    let model = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| prev_anchor.as_ref().map(|a| a.model.clone()))
        .unwrap_or_else(|| "default".to_string());

    let tools = responses_tools_to_chat(body.get("tools"))
        .or_else(|| prev_anchor.as_ref().and_then(|a| a.tools.clone()));
    let temperature = body
        .get("temperature")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .or_else(|| prev_anchor.as_ref().and_then(|a| a.temperature));
    let max_tokens = body
        .get("max_output_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .map(|v| v as usize);
    let top_p = body
        .get("top_p")
        .and_then(Value::as_f64)
        .map(|v| v as f32);
    let tool_choice = body.get("tool_choice").cloned();

    let warm_only = body.get("generate").and_then(Value::as_bool) == Some(false);
    let store = body.get("store").and_then(Value::as_bool).unwrap_or(true);
    let retention_none = body
        .pointer("/x_ominix_cache/cache_retention")
        .and_then(Value::as_str)
        == Some("none");
    let pin_ttl_ms = body
        .pointer("/x_ominix_cache/pin_ttl_ms")
        .and_then(Value::as_u64);

    let resp_id = next_response_id();
    let created_at = now_unix_s();
    let cached_est = prev_anchor.as_ref().map(|a| a.estimated_tokens).unwrap_or(0);

    if warm_only {
        let est_tokens = estimate_messages_tokens(&messages);
        if store && !retention_none {
            let mut st = state.response_store.write().await;
            st.insert(ResponseAnchor {
                id: resp_id.clone(),
                model: model.clone(),
                messages,
                tools,
                temperature,
                estimated_tokens: est_tokens,
                last_used: 0,
                pinned_until: None,
            });
            if let Some(ttl) = pin_ttl_ms {
                st.pin(&resp_id, ttl);
            }
        }
        let mut usage = json!({
            "input_tokens": est_tokens,
            "output_tokens": 0,
            "total_tokens": est_tokens,
            "input_tokens_details": {"cached_tokens": cached_est.min(est_tokens), "cache_write_tokens": est_tokens.saturating_sub(cached_est)},
            "output_tokens_details": {"reasoning_tokens": 0},
            "kv_tier": if cached_est > 0 { "l1" } else { "cold" },
        });
        if let Some(cp) = select_semantic_checkpoint(body, est_tokens, cached_est.min(est_tokens)) {
            usage["semantic_checkpoint"] = cp;
        }
        let response_obj = json!({
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "completed",
            "model": model,
            "output": [],
            "usage": usage,
        });
        return Ok((response_obj, Vec::new()));
    }

    let chat_req = ChatCompletionRequest {
        model: model.clone(),
        messages: messages.clone(),
        temperature,
        max_tokens,
        stream: Some(false),
        top_p,
        tools: tools.clone(),
        tool_choice,
    };

    let chat_resp: ChatCompletionResponse = if let Some(router) = state
        .sglang_router
        .as_ref()
        .filter(|router| router.routes_model(&chat_req.model))
    {
        router.complete_chat(&chat_req).await.map_err(|e| {
            let code = if e.is_client_error() {
                400
            } else if e.is_timeout() {
                504
            } else if e.is_unavailable() {
                503
            } else {
                502
            };
            (code, e.to_string())
        })?
    } else {
        send_and_wait(
            &state.inference_tx,
            |tx| InferenceRequest::Chat {
                request: chat_req,
                response_tx: tx,
            },
            RESPONSES_TIMEOUT,
        )
        .await
        .map_err(|e| {
            let detail = e.detail.unwrap_or(e.name);
            let low = detail.to_ascii_lowercase();
            let status = if low.contains("context_window_exceeded")
                || low.contains("context_length_exceeded")
                || low.contains("maximum context length")
            {
                400
            } else {
                e.code.as_u16()
            };
            (status, format!("LLM inference failed: {detail}"))
        })?
    };

    let (output, assistant_msg, emitted_calls, status) =
        chat_response_to_responses_output(&chat_resp, &resp_id);
    let input_tokens = chat_resp.usage.prompt_tokens;
    let output_tokens = chat_resp.usage.completion_tokens;
    let cached_tokens = cached_est.min(input_tokens);

    if store && !retention_none && status == "completed" {
        let mut saved_msgs = messages;
        if let Some(msg) = assistant_msg {
            saved_msgs.push(msg);
        }
        let mut st = state.response_store.write().await;
        st.insert(ResponseAnchor {
            id: resp_id.clone(),
            model: model.clone(),
            messages: saved_msgs,
            tools,
            temperature,
            estimated_tokens: input_tokens.saturating_add(output_tokens),
            last_used: 0,
            pinned_until: None,
        });
        if let Some(ttl) = pin_ttl_ms {
            st.pin(&resp_id, ttl);
        }
    }

    let mut usage = json!({
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": chat_resp.usage.total_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
        "kv_tier": if cached_tokens > 0 { "l1" } else { "cold" },
    });
    if let Some(cp) = select_semantic_checkpoint(body, input_tokens, cached_tokens) {
        usage["semantic_checkpoint"] = cp;
    }

    let response_obj = json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model,
        "output": output,
        "usage": usage,
    });
    Ok((response_obj, emitted_calls))
}

/// Build the canonical sequence of OpenAI Responses streaming events from a completed
/// response object, tagging each event with `stream_id` when provided (WS multiplexing).
fn build_response_stream_events(
    response_obj: &Value,
    emitted_calls: &[(String, String, String, String)],
    stream_id: Option<&str>,
) -> Vec<Value> {
    let tag = |mut ev: Value| {
        if let Some(sid) = stream_id {
            ev["stream_id"] = Value::String(sid.to_string());
        }
        ev
    };

    let mut events = Vec::new();
    let id = response_obj["id"].as_str().unwrap_or("");
    let model = response_obj["model"].as_str().unwrap_or("");
    let created_at = response_obj["created_at"].as_i64().unwrap_or(0);
    let input_tokens = response_obj["usage"]["input_tokens"].as_u64().unwrap_or(0);

    events.push(tag(json!({
        "type": "response.created",
        "response": {
            "id": id,
            "object": "response",
            "created_at": created_at,
            "status": "in_progress",
            "model": model,
            "output": [],
            "usage": {"input_tokens": input_tokens}
        }
    })));

    if let Some(items) = response_obj["output"].as_array() {
        for item in items {
            match item["type"].as_str().unwrap_or("") {
                "reasoning" => {
                    if let Some(parts) = item["content"].as_array() {
                        for p in parts {
                            if let Some(t) = p["text"].as_str().filter(|s| !s.is_empty()) {
                                events.push(tag(json!({
                                    "type": "response.reasoning_text.delta",
                                    "delta": t,
                                })));
                            }
                        }
                    }
                }
                "message" => {
                    if let Some(parts) = item["content"].as_array() {
                        for p in parts {
                            if let Some(t) = p["text"].as_str().filter(|s| !s.is_empty()) {
                                events.push(tag(json!({
                                    "type": "response.output_text.delta",
                                    "delta": t,
                                })));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for (item_id, call_id, name, args) in emitted_calls {
        events.push(tag(json!({
            "type": "response.output_item.added",
            "item": {
                "type": "function_call",
                "id": item_id,
                "call_id": call_id,
                "name": name,
                "arguments": "",
                "status": "in_progress"
            }
        })));
        events.push(tag(json!({
            "type": "response.function_call_arguments.delta",
            "item_id": item_id,
            "delta": args,
        })));
    }

    let terminal_type = if response_obj["status"].as_str() == Some("incomplete") {
        "response.incomplete"
    } else {
        "response.completed"
    };
    events.push(tag(json!({
        "type": terminal_type,
        "response": response_obj,
    })));
    events
}

pub(crate) fn should_use_upstream<'a>(
    state: &'a AppState,
    body: &Value,
) -> Option<&'a ResponsesUpstream> {
    let up = state.responses_upstream.as_ref()?;
    let model = body.get("model").and_then(Value::as_str).unwrap_or("");
    if model.is_empty() || up.routes_model(model) {
        Some(up)
    } else {
        None
    }
}

/// If ADR 0005 cluster scheduling claims the model in `body`, acquire a `ReplicaLease`
/// (transparently triggering lazy load + bounded pending queue wait + prefix-affinity selection).
async fn try_acquire_cluster_for_responses(
    state: &AppState,
    body: &Value,
) -> Option<Result<crate::cluster::ReplicaLease, crate::cluster::ClusterError>> {
    let cluster = state.cluster.as_ref()?;
    let model = body.get("model").and_then(Value::as_str).unwrap_or("");
    if state
        .sglang_router
        .as_ref()
        .is_some_and(|r| r.routes_model(model))
        || (!cluster.is_elastic_model(model).await && state.kdn_router.has_kdn_prefill_pair(model).await)
    {
        return None;
    }
    if cluster.is_model_rejected(model).await {
        return Some(Err(crate::cluster::ClusterError::UnknownModel(
            model.to_string(),
        )));
    }
    if !cluster.routes_model(model).await {
        return None;
    }
    let prefix_key = crate::backend::extract_prefix_key_from_responses(body);
    let sched_class = body
        .pointer("/x_ominix_schedule/class")
        .and_then(Value::as_str)
        .unwrap_or("agent")
        .to_string();
    let priority = body
        .pointer("/x_ominix_schedule/priority")
        .and_then(Value::as_u64)
        .map(|p| p.min(255) as u8)
        .unwrap_or(140);
    let opts = crate::cluster::AcquireOptions {
        prefix_key,
        preferred_replica_id: None,
        strict_replica_pin: false,
        schedule_class: sched_class,
        priority,
    };
    Some(cluster.acquire_replica(model, opts, None).await)
}

/// POST /v1/responses — OpenAI Responses API (JSON and SSE streaming)
#[handler]
pub async fn responses_create(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let mut body: Value = req
        .parse_json_with_max_size(128 * 1024 * 1024)
        .await
        .map_err(|e| {
            tracing::error!("Failed to parse /v1/responses body: {}", e);
            StatusError::bad_request()
        })?;

    let http_sched =
        crate::handlers::oasp::types::resolve_http_schedule(req, Some(&body), "llm");
    crate::handlers::oasp::types::inject_resolved_schedule(&mut body, &http_sched);
    crate::handlers::oasp::types::apply_schedule_headers(res, &http_sched, 0, None);

    let is_streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    // ADR 0005 multi-upstream cluster routing (lazy-load + prefix-affinity + least-loaded)
    if let Some(lease_res) = try_acquire_cluster_for_responses(state, &body).await {
        if let Err((code, msg)) = crate::handlers::files::prepare_deepseek_value(&mut body).await {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
            crate::error::render_error(res, sc, &msg, "invalid_request_error");
            return Ok(());
        }
        let lease = match lease_res {
            Ok(l) => l,
            Err(err) => {
                let sc = salvo::http::StatusCode::from_u16(err.http_status())
                    .unwrap_or(salvo::http::StatusCode::SERVICE_UNAVAILABLE);
                crate::error::render_error(res, sc, &err.to_string(), err.error_code());
                return Ok(());
            }
        };
        let upstream = lease.responses_upstream();
        if let Ok(hv) = lease.replica_id.parse() {
            res.headers_mut().insert("x-ominix-replica-id", hv);
        }
        if let Ok(hv) = lease.node_id.parse() {
            res.headers_mut().insert("x-ominix-node-id", hv);
        }
        let guard = InflightGuard::acquire(&state.active_responses);
        if is_streaming {
            match upstream.post_sse(&body).await {
                Ok(up_resp) => {
                    res.headers_mut().insert(
                        salvo::http::header::CONTENT_TYPE,
                        "text/event-stream; charset=utf-8".parse().unwrap(),
                    );
                    res.headers_mut().insert(
                        salvo::http::header::CACHE_CONTROL,
                        "no-cache".parse().unwrap(),
                    );
                    let mut up_stream = up_resp.bytes_stream();
                    let stream = async_stream::stream! {
                        let _guard = guard;
                        let _lease = lease;
                        while let Some(chunk) = up_stream.next().await {
                            match chunk {
                                Ok(bytes) => yield Ok::<Bytes, std::io::Error>(bytes),
                                Err(e) => {
                                    yield Err(std::io::Error::other(e.to_string()));
                                    break;
                                }
                            }
                        }
                    };
                    res.stream(stream);
                }
                Err((status, msg)) => {
                    drop(guard);
                    drop(lease);
                    let sc = salvo::http::StatusCode::from_u16(status)
                        .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                    crate::error::render_error(res, sc, &msg, "upstream_error");
                }
            }
            return Ok(());
        } else {
            let result = upstream.post_json(&body).await;
            drop(guard);
            drop(lease);
            match result {
                Ok((status, val)) => {
                    let sc = salvo::http::StatusCode::from_u16(status)
                        .unwrap_or(salvo::http::StatusCode::OK);
                    res.status_code(sc);
                    res.render(Json(val));
                }
                Err((status, msg)) => {
                    let sc = salvo::http::StatusCode::from_u16(status)
                        .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                    crate::error::render_error(res, sc, &msg, "upstream_error");
                }
            }
            return Ok(());
        }
    }

    // Unified health-aware KV-directory router (handles multi-upstream Ascend 910B / MLX / CUDA)
    if !state.kdn_router.is_empty().await {
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let claimed_by_sglang = state
            .sglang_router
            .as_ref()
            .is_some_and(|r| r.routes_model(&model));
        if !claimed_by_sglang && state.kdn_router.has_route_for_model(&model).await {
            if let Err((code, msg)) = crate::handlers::files::prepare_deepseek_value(&mut body).await {
                let sc = salvo::http::StatusCode::from_u16(code)
                    .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
                crate::error::render_error(res, sc, &msg, "invalid_request_error");
                return Ok(());
            }
            let body_str = body.to_string();
            let body_len_est = body_str.len() / 4;
            let topo_links = state.topology_registry.snapshot().await.links;
            let live_link = crate::backend::select_best_kdn_link(&topo_links);
            let ctx_id = body
                .pointer("/x_ominix_cache/ctx_id")
                .or_else(|| body.get("previous_response_id"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let route_req = crate::backend::KdnRouteRequest {
                model_id: model,
                prefix_key: crate::backend::extract_prefix_key_from_responses(&body),
                preferred_replica_id: None,
                strict_preferred: body.get("previous_response_id").is_some(),
                estimated_prompt_tokens: Some(body_len_est),
                require_vision: body_str.contains("input_image")
                    || body_str.contains("image_url"),
                link: live_link.clone(),
            };
            let orch_out = match state
                .kdn_router
                .orchestrate_prefill_and_lease(crate::backend::KdnOrchestrationRequest {
                    route: route_req,
                    total_prompt_tokens: body_len_est,
                    cached_edge_tokens: 0,
                    ctx_id,
                    prompt_token_ids: None,
                    explicit_chunk_ids: None,
                    link: live_link,
                    prefill_http_body: serde_json::to_vec(&body).ok(),
                })
                .await
            {
                Ok(out) => out,
                Err(err) => {
                    let sc = salvo::http::StatusCode::from_u16(err.status)
                        .unwrap_or(salvo::http::StatusCode::SERVICE_UNAVAILABLE);
                    crate::error::render_error(res, sc, &err.message, &err.code);
                    return Ok(());
                }
            };
            if let Some(policy) = orch_out.transfer_policy {
                if let Ok(hv) = format!("{policy:?}").parse() {
                    res.headers_mut().insert("x-ominix-kdn-policy", hv);
                }
            }
            if let Some(ref hint) = orch_out.swa_hint {
                if let Ok(hv) = hint.swa_tail_tokens.to_string().parse() {
                    res.headers_mut().insert("x-ominix-kdn-swa-tail", hv);
                }
            }
            if let Some(ref origin_id) = orch_out.origin_replica_id {
                if !orch_out.used_fallback {
                    if let Ok(hv) = origin_id.parse() {
                        res.headers_mut().insert("x-ominix-kdn-origin", hv);
                    }
                }
            }
            if let Some(ref imported_ctx) = orch_out.imported_ctx_id {
                if let Ok(hv) = imported_ctx.parse() {
                    res.headers_mut().insert("x-ominix-kdn-ctx-id", hv);
                }
                if let Some(obj) = body.as_object_mut() {
                    obj.insert("x_ominix_kdn_ctx_id".into(), json!(imported_ctx));
                }
            }
            let lease = orch_out.decode_lease;
            if lease.capabilities.supports_responses_api {
                let replica_id = lease.replica_id.clone();
                if let Ok(hv) = replica_id.parse() {
                    res.headers_mut().insert("x-ominix-replica-id", hv);
                }
                if let Ok(hv) = lease.node_id.parse() {
                    res.headers_mut().insert("x-ominix-node-id", hv);
                }
                let guard = InflightGuard::acquire(&state.active_responses);
                if is_streaming {
                    match lease.backend.responses_sse(body).await {
                        Ok(up_resp) => {
                            res.headers_mut().insert(
                                salvo::http::header::CONTENT_TYPE,
                                "text/event-stream; charset=utf-8".parse().unwrap(),
                            );
                            res.headers_mut().insert(
                                salvo::http::header::CACHE_CONTROL,
                                "no-cache".parse().unwrap(),
                            );
                            let mut up_stream = up_resp.bytes_stream();
                            let stream = async_stream::stream! {
                                let _guard = guard;
                                let _lease = lease;
                                while let Some(chunk) = up_stream.next().await {
                                    match chunk {
                                        Ok(bytes) => yield Ok::<Bytes, std::io::Error>(bytes),
                                        Err(e) => {
                                            yield Err(std::io::Error::other(e.to_string()));
                                            break;
                                        }
                                    }
                                }
                            };
                            res.stream(stream);
                        }
                        Err(err) => {
                            if err.status == 502 {
                                state.kdn_router.mark_unhealthy(&replica_id).await;
                            }
                            drop(guard);
                            drop(lease);
                            let sc = salvo::http::StatusCode::from_u16(err.status)
                                .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                            crate::error::render_error(res, sc, &err.message, &err.code);
                        }
                    }
                    return Ok(());
                } else {
                    let result = lease.backend.responses_json(body).await;
                    drop(guard);
                    drop(lease);
                    match result {
                        Ok((status, val)) => {
                            let sc = salvo::http::StatusCode::from_u16(status)
                                .unwrap_or(salvo::http::StatusCode::OK);
                            res.status_code(sc);
                            res.render(Json(val));
                        }
                        Err(err) => {
                            if err.status == 502 {
                                state.kdn_router.mark_unhealthy(&replica_id).await;
                            }
                            let sc = salvo::http::StatusCode::from_u16(err.status)
                                .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                            crate::error::render_error(res, sc, &err.message, &err.code);
                        }
                    }
                    return Ok(());
                }
            }
        }
    }

    // Optional passthrough to an OminiX DS4F cluster (`OMINIX_RESPONSES_UPSTREAM_URL`)
    if let Some(upstream) = should_use_upstream(state, &body) {
        if let Err((code, msg)) = crate::handlers::files::prepare_deepseek_value(&mut body).await {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
            crate::error::render_error(res, sc, &msg, "invalid_request_error");
            return Ok(());
        }
        let guard = InflightGuard::acquire(&state.active_responses);
        if is_streaming {
            match upstream.post_sse(&body).await {
                Ok(up_resp) => {
                    res.headers_mut().insert(
                        salvo::http::header::CONTENT_TYPE,
                        "text/event-stream; charset=utf-8".parse().unwrap(),
                    );
                    res.headers_mut().insert(
                        salvo::http::header::CACHE_CONTROL,
                        "no-cache".parse().unwrap(),
                    );
                    let mut up_stream = up_resp.bytes_stream();
                    let stream = async_stream::stream! {
                        let _guard = guard;
                        while let Some(chunk) = up_stream.next().await {
                            match chunk {
                                Ok(bytes) => yield Ok::<Bytes, std::io::Error>(bytes),
                                Err(e) => {
                                    yield Err(std::io::Error::other(e.to_string()));
                                    break;
                                }
                            }
                        }
                    };
                    res.stream(stream);
                }
                Err((status, msg)) => {
                    drop(guard);
                    let sc = salvo::http::StatusCode::from_u16(status)
                        .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                    crate::error::render_error(res, sc, &msg, "upstream_error");
                }
            }
            return Ok(());
        } else {
            let result = upstream.post_json(&body).await;
            drop(guard);
            match result {
                Ok((status, val)) => {
                    let sc = salvo::http::StatusCode::from_u16(status)
                        .unwrap_or(salvo::http::StatusCode::OK);
                    res.status_code(sc);
                    res.render(Json(val));
                }
                Err((status, msg)) => {
                    let sc = salvo::http::StatusCode::from_u16(status)
                        .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                    crate::error::render_error(res, sc, &msg, "upstream_error");
                }
            }
            return Ok(());
        }
    }

    match execute_responses_local(state, &body).await {
        Ok((response_obj, emitted_calls)) => {
            if is_streaming {
                let events = build_response_stream_events(&response_obj, &emitted_calls, None);
                let mut sse_body = String::new();
                for ev in events {
                    sse_body.push_str("data: ");
                    sse_body.push_str(&ev.to_string());
                    sse_body.push_str("\n\n");
                }
                sse_body.push_str("data: [DONE]\n\n");
                res.headers_mut().insert(
                    salvo::http::header::CONTENT_TYPE,
                    "text/event-stream; charset=utf-8".parse().unwrap(),
                );
                res.headers_mut().insert(
                    salvo::http::header::CACHE_CONTROL,
                    "no-cache".parse().unwrap(),
                );
                res.write_body(sse_body).ok();
            } else {
                res.render(Json(response_obj));
            }
        }
        Err((status, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(status)
                .unwrap_or(salvo::http::StatusCode::INTERNAL_SERVER_ERROR);
            let err_type = if status < 500 {
                "invalid_request_error"
            } else {
                "server_error"
            };
            crate::error::render_error(res, sc, &msg, err_type);
        }
    }
    Ok(())
}

/// DELETE /v1/responses/{id} — Delete a stored response anchor
#[handler]
pub async fn responses_delete(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let id = req.param::<String>("id").unwrap_or_default();
    if id.is_empty() {
        crate::error::render_error(
            res,
            salvo::http::StatusCode::BAD_REQUEST,
            "response id is required",
            "invalid_request_error",
        );
        return Ok(());
    }

    if let Some(cluster) = state.cluster.as_ref() {
        for up in cluster.ready_upstreams().await {
            if let Ok((200, val)) = up.delete_id(&id).await {
                res.status_code(salvo::http::StatusCode::OK);
                res.render(Json(val));
                return Ok(());
            }
        }
    }

    if let Some(upstream) = state.responses_upstream.as_ref() {
        if let Ok((status, val)) = upstream.delete_id(&id).await {
            let sc = salvo::http::StatusCode::from_u16(status)
                .unwrap_or(salvo::http::StatusCode::OK);
            res.status_code(sc);
            res.render(Json(val));
            return Ok(());
        }
    }

    let removed = state.response_store.write().await.remove(&id);
    if removed {
        res.render(Json(json!({
            "id": id,
            "object": "response.deleted",
            "deleted": true,
        })));
    } else {
        crate::error::render_error(
            res,
            salvo::http::StatusCode::NOT_FOUND,
            &format!("response '{id}' not found"),
            "invalid_request_error",
        );
    }
    Ok(())
}

/// Stream an upstream Responses SSE response into a WebSocket outbound channel,
/// tagging every event with `stream_id` when supplied.
async fn forward_upstream_sse_to_ws(
    upstream: &ResponsesUpstream,
    mut body: Value,
    stream_id: Option<String>,
    out_tx: &mpsc::UnboundedSender<String>,
) -> Result<Option<Value>, (u16, String)> {
    crate::handlers::files::prepare_deepseek_value(&mut body).await?;
    body["stream"] = json!(true);
    let up_resp = upstream.post_sse(&body).await?;
    let events = super::sse::events(up_resp.bytes_stream());
    tokio::pin!(events);
    let mut completed_resp: Option<Value> = None;

    while let Some(event) = events.next().await {
        let mut ev = event.map_err(|e| (502, format!("upstream SSE read error: {e}")))?;
        if ev["type"].as_str() == Some("response.failed") {
            let msg = ev
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("upstream response failed")
                .to_string();
            return Err((502, msg));
        }
        if matches!(
            ev["type"].as_str(),
            Some("response.completed" | "response.incomplete")
        ) {
            completed_resp = Some(ev["response"].clone());
        }
        if let Some(ref sid) = stream_id {
            ev["stream_id"] = Value::String(sid.clone());
        }
        let _ = out_tx.send(ev.to_string());
    }
    Ok(completed_resp)
}

/// GET /v1/responses — OpenAI Responses WebSocket Mode (`wss://.../v1/responses`)
///
/// Accepts multiplexed `{"type": "response.create", ...}` frames with optional
/// `stream_id`, `previous_response_id`, `generate: false`, and `store: false`.
/// Compatible with `octos-llm`'s `OpenAIResponsesProvider::with_websocket_transport(true)`.
#[handler]
pub async fn responses_ws(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?.clone();
    WebSocketUpgrade::new()
        .upgrade(req, res, |ws| handle_responses_websocket(ws, state))
        .await
}

async fn handle_responses_websocket(mut ws: WebSocket, state: AppState) {
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();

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
        let frame: Value = match serde_json::from_str(text) {
            Ok(v) => v,
            Err(e) => {
                let _ = out_tx.send(
                    json!({"type": "error", "status": 400, "error": {"message": format!("invalid JSON: {e}")}})
                        .to_string(),
                );
                continue;
            }
        };

        let stream_id = frame
            .get("stream_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let frame_type = frame.get("type").and_then(Value::as_str).unwrap_or("");

        if frame_type != "response.create" {
            let mut err = json!({
                "type": "error",
                "status": 400,
                "error": {"message": format!("unsupported Responses WebSocket event type: '{frame_type}'")}
            });
            if let Some(ref sid) = stream_id {
                err["stream_id"] = Value::String(sid.clone());
            }
            let _ = out_tx.send(err.to_string());
            continue;
        }

        let st = state.clone();
        let tx = out_tx.clone();
        tokio::spawn(async move {
            let mut body = frame;
            if let Some(obj) = body.as_object_mut() {
                obj.remove("type");
                obj.remove("stream_id");
            }
            if let Some(lease_res) = try_acquire_cluster_for_responses(&st, &body).await {
                match lease_res {
                    Ok(lease) => {
                        let _guard = InflightGuard::acquire(&st.active_responses);
                        let upstream = lease.responses_upstream();
                        if let Err((status, msg)) =
                            forward_upstream_sse_to_ws(&upstream, body, stream_id.clone(), &tx)
                                .await
                        {
                            let mut err = json!({
                                "type": "error",
                                "status": status,
                                "error": {"message": msg}
                            });
                            if let Some(ref sid) = stream_id {
                                err["stream_id"] = Value::String(sid.clone());
                            }
                            let _ = tx.send(err.to_string());
                        }
                        drop(lease);
                    }
                    Err(cerr) => {
                        let mut err = json!({
                            "type": "error",
                            "status": cerr.http_status(),
                            "error": {"message": cerr.to_string(), "code": cerr.error_code()}
                        });
                        if let Some(ref sid) = stream_id {
                            err["stream_id"] = Value::String(sid.clone());
                        }
                        let _ = tx.send(err.to_string());
                    }
                }
                return;
            }
            if let Some(upstream) = should_use_upstream(&st, &body) {
                let _guard = InflightGuard::acquire(&st.active_responses);
                if let Err((status, msg)) =
                    forward_upstream_sse_to_ws(upstream, body, stream_id.clone(), &tx).await
                {
                    let mut err = json!({
                        "type": "error",
                        "status": status,
                        "error": {"message": msg}
                    });
                    if let Some(ref sid) = stream_id {
                        err["stream_id"] = Value::String(sid.clone());
                    }
                    let _ = tx.send(err.to_string());
                }
                return;
            }

            match execute_responses_local(&st, &body).await {
                Ok((response_obj, emitted_calls)) => {
                    for ev in
                        build_response_stream_events(&response_obj, &emitted_calls, stream_id.as_deref())
                    {
                        if tx.send(ev.to_string()).is_err() {
                            break;
                        }
                    }
                }
                Err((status, msg)) => {
                    let mut err = json!({
                        "type": "error",
                        "status": status,
                        "error": {"message": msg}
                    });
                    if let Some(ref sid) = stream_id {
                        err["stream_id"] = Value::String(sid.clone());
                    }
                    let _ = tx.send(err.to_string());
                }
            }
        });
    }
}

/// Build an ADR 0002 `engine/state` telemetry snapshot from live `AppState`.
async fn build_engine_state_params(state: &AppState) -> Value {
    if let Some(cluster) = state.ascend_cluster.as_ref() {
        return cluster.build_oasp_engine_state(state).await;
    }
    if let Some(cluster) = state.cluster.as_ref() {
        let reps = cluster.oasp_replicas_json().await;
        if !reps.is_empty() {
            return json!({
                "ts_ms": now_unix_ms(),
                "replicas": reps,
            });
        }
    }
    let active = state.active_responses.load(Ordering::Relaxed);
    let max_slots: usize = if state.responses_upstream.is_some() { 8 } else { 1 };
    let stored = state.response_store.read().await.len();
    let replica_id = if state.responses_upstream.is_some() {
        "ominix-cluster-0"
    } else if state.sglang_router.is_some() {
        "sglang-0"
    } else {
        "mlx-local-0"
    };
    json!({
        "ts_ms": now_unix_ms(),
        "replicas": [{
            "id": replica_id,
            "active_slots": active,
            "max_slots": max_slots,
            "stored_responses": stored,
            "overload": active >= max_slots,
        }]
    })
}

/// GET /v1/ominix/ws — ADR 0002 `ominix-inference/v1` Bidirectional JSON-RPC 2.0
///
/// Supports:
/// - `engine/hello`      — capability negotiation (`ominix-inference/v1`)
/// - `response.create`   — multiplexed stateful inference & `generate: false` warm-up
/// - `session/hint`      — lifecycle hints (`tool_wait`, `prefetch`, `done`, `pin`, `unpin`)
/// - `engine/state.get`  — on-demand cluster telemetry snapshot (plus periodic `engine/state` push)
#[handler]
pub async fn ominix_inference_ws(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?.clone();
    WebSocketUpgrade::new()
        .upgrade(req, res, |ws| handle_ominix_jsonrpc_ws(ws, state))
        .await
}

async fn handle_ominix_jsonrpc_ws(mut ws: WebSocket, state: AppState) {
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
        let frame: Value = match serde_json::from_str(text) {
            Ok(v) => v,
            Err(e) => {
                let _ = out_tx.send(
                    json!({"jsonrpc": "2.0", "id": Value::Null, "error": {"code": -32700, "message": format!("parse error: {e}")}})
                        .to_string(),
                );
                continue;
            }
        };

        let id = frame.get("id").cloned();
        let method = frame.get("method").and_then(Value::as_str).unwrap_or("");
        let params = frame.get("params").cloned().unwrap_or_else(|| json!({}));

        match method {
            "engine/hello" => {
                let requested: Vec<String> = params
                    .get("capabilities")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let accepted: Vec<&str> = if requested.is_empty() {
                    SUPPORTED_CAPABILITIES.to_vec()
                } else {
                    SUPPORTED_CAPABILITIES
                        .iter()
                        .copied()
                        .filter(|cap| requested.iter().any(|r| r == cap))
                        .collect()
                };
                let wants_push = accepted.contains(&"engine.state_push.v1");
                if wants_push && state_push_task.is_none() {
                    let st_push = state.clone();
                    let tx_push = out_tx.clone();
                    state_push_task = Some(tokio::spawn(async move {
                        let mut tick = tokio::time::interval(ENGINE_STATE_PUSH_INTERVAL);
                        loop {
                            tick.tick().await;
                            let snapshot = build_engine_state_params(&st_push).await;
                            let notif = json!({
                                "jsonrpc": "2.0",
                                "method": "engine/state",
                                "params": snapshot,
                            });
                            if tx_push.send(notif.to_string()).is_err() {
                                break;
                            }
                        }
                    }));
                }
                let state_params = build_engine_state_params(&state).await;
                let reply = json!({
                    "jsonrpc": "2.0",
                    "id": id.unwrap_or(Value::Null),
                    "result": {
                        "protocol": OMINIX_PROTOCOL_VERSION,
                        "replicas": state_params["replicas"],
                        "accepted_capabilities": accepted,
                    }
                });
                let _ = out_tx.send(reply.to_string());
            }

            "engine/state.get" => {
                let snapshot = build_engine_state_params(&state).await;
                let reply = json!({
                    "jsonrpc": "2.0",
                    "id": id.unwrap_or(Value::Null),
                    "result": snapshot,
                });
                let _ = out_tx.send(reply.to_string());
            }

            "session/hint" => {
                let rid = params
                    .get("response_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let hint_state = params.get("state").and_then(Value::as_str).unwrap_or("");
                let mut ok = false;
                if !rid.is_empty() {
                    match hint_state {
                        "done" => {
                            ok = state.response_store.write().await.remove(&rid);
                            if let Some(up) = state.responses_upstream.as_ref() {
                                if let Ok((200, _)) = up.delete_id(&rid).await {
                                    ok = true;
                                }
                            }
                        }
                        "pin" => {
                            let ttl = params
                                .get("ttl_ms")
                                .and_then(Value::as_u64)
                                .unwrap_or(120_000);
                            ok = state.response_store.write().await.pin(&rid, ttl);
                        }
                        "unpin" => {
                            ok = state.response_store.write().await.unpin(&rid);
                        }
                        "tool_wait" | "prefetch" => {
                            // Recorded for telemetry & forward compatibility with L1.5/L2 tier hints.
                            tracing::debug!(response_id = %rid, hint = %hint_state, "received session/hint");
                            ok = true;
                        }
                        _ => {}
                    }
                }
                if let Some(req_id) = id {
                    let reply = json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"ok": ok, "response_id": rid, "state": hint_state}
                    });
                    let _ = out_tx.send(reply.to_string());
                }
            }

            "response.create" => {
                let st = state.clone();
                let tx = out_tx.clone();
                let req_id = id.unwrap_or(Value::Null);
                let stream_id = params
                    .get("stream_id")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                tokio::spawn(async move {
                    let mut req_body = params;
                    if let Some(obj) = req_body.as_object_mut() {
                        obj.remove("stream_id");
                    }
                    if let Some(lease_res) = try_acquire_cluster_for_responses(&st, &req_body).await {
                        match lease_res {
                            Ok(lease) => {
                                let _guard = InflightGuard::acquire(&st.active_responses);
                                let upstream = lease.responses_upstream();
                                let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<String>();
                                let tx_fwd = tx.clone();
                                let sid_fwd = stream_id.clone();
                                let forwarder = tokio::spawn(async move {
                                    while let Some(raw) = ev_rx.recv().await {
                                        if let Ok(ev) = serde_json::from_str::<Value>(&raw) {
                                            let ev_type =
                                                ev["type"].as_str().unwrap_or("").to_string();
                                            if matches!(
                                                ev_type.as_str(),
                                                "response.output_text.delta"
                                                    | "response.reasoning_text.delta"
                                                    | "response.output_item.added"
                                                    | "response.function_call_arguments.delta"
                                            ) {
                                                let mut notif_params = ev;
                                                if let Some(ref sid) = sid_fwd {
                                                    notif_params["stream_id"] =
                                                        Value::String(sid.clone());
                                                }
                                                let notif = json!({
                                                    "jsonrpc": "2.0",
                                                    "method": ev_type,
                                                    "params": notif_params,
                                                });
                                                let _ = tx_fwd.send(notif.to_string());
                                            }
                                        }
                                    }
                                });
                                let res = forward_upstream_sse_to_ws(
                                    &upstream,
                                    req_body,
                                    stream_id.clone(),
                                    &ev_tx,
                                )
                                .await;
                                drop(ev_tx);
                                drop(lease);
                                let _ = forwarder.await;
                                match res {
                                    Ok(Some(resp_obj)) => {
                                        let reply = json!({"jsonrpc": "2.0", "id": req_id, "result": resp_obj});
                                        let _ = tx.send(reply.to_string());
                                    }
                                    Ok(None) => {
                                        let reply = json!({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "upstream stream ended without response.completed"}});
                                        let _ = tx.send(reply.to_string());
                                    }
                                    Err((status, msg)) => {
                                        let code = if status == 404 { -32010 } else { -32000 };
                                        let reply = json!({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": msg, "data": {"status": status}}});
                                        let _ = tx.send(reply.to_string());
                                    }
                                }
                            }
                            Err(cerr) => {
                                let reply = json!({
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "error": {"code": -32000, "message": cerr.to_string(), "data": {"status": cerr.http_status(), "error_code": cerr.error_code()}},
                                });
                                let _ = tx.send(reply.to_string());
                            }
                        }
                        return;
                    }
                    if let Some(upstream) = should_use_upstream(&st, &req_body) {
                        let _guard = InflightGuard::acquire(&st.active_responses);
                        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<String>();
                        let tx_fwd = tx.clone();
                        let sid_fwd = stream_id.clone();
                        let forwarder = tokio::spawn(async move {
                            while let Some(raw) = ev_rx.recv().await {
                                if let Ok(ev) = serde_json::from_str::<Value>(&raw) {
                                    let ev_type =
                                        ev["type"].as_str().unwrap_or("").to_string();
                                    if matches!(
                                        ev_type.as_str(),
                                        "response.output_text.delta"
                                            | "response.reasoning_text.delta"
                                            | "response.output_item.added"
                                            | "response.function_call_arguments.delta"
                                    ) {
                                        let mut notif_params = ev;
                                        if let Some(ref sid) = sid_fwd {
                                            notif_params["stream_id"] = Value::String(sid.clone());
                                        }
                                        let notif = json!({
                                            "jsonrpc": "2.0",
                                            "method": ev_type,
                                            "params": notif_params,
                                        });
                                        let _ = tx_fwd.send(notif.to_string());
                                    }
                                }
                            }
                        });
                        let res = forward_upstream_sse_to_ws(
                            upstream,
                            req_body,
                            stream_id.clone(),
                            &ev_tx,
                        )
                        .await;
                        drop(ev_tx);
                        let _ = forwarder.await;
                        match res {
                            Ok(Some(resp_obj)) => {
                                let reply = json!({"jsonrpc": "2.0", "id": req_id, "result": resp_obj});
                                let _ = tx.send(reply.to_string());
                            }
                            Ok(None) => {
                                let reply = json!({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "upstream stream ended without response.completed"}});
                                let _ = tx.send(reply.to_string());
                            }
                            Err((status, msg)) => {
                                let code = if status == 404 { -32010 } else { -32000 };
                                let reply = json!({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": msg, "data": {"status": status}}});
                                let _ = tx.send(reply.to_string());
                            }
                        }
                        return;
                    }

                    match execute_responses_local(&st, &req_body).await {
                        Ok((response_obj, emitted_calls)) => {
                            for ev in build_response_stream_events(
                                &response_obj,
                                &emitted_calls,
                                stream_id.as_deref(),
                            ) {
                                let ev_type = ev["type"].as_str().unwrap_or("");
                                if matches!(
                                    ev_type,
                                    "response.output_text.delta"
                                        | "response.reasoning_text.delta"
                                        | "response.output_item.added"
                                        | "response.function_call_arguments.delta"
                                ) {
                                    let notif = json!({
                                        "jsonrpc": "2.0",
                                        "method": ev_type,
                                        "params": ev,
                                    });
                                    let _ = tx.send(notif.to_string());
                                }
                            }
                            let reply =
                                json!({"jsonrpc": "2.0", "id": req_id, "result": response_obj});
                            let _ = tx.send(reply.to_string());
                        }
                        Err((status, msg)) => {
                            let code = if status == 404 { -32010 } else { -32000 };
                            let reply = json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {"code": code, "message": msg, "data": {"status": status}},
                            });
                            let _ = tx.send(reply.to_string());
                        }
                    }
                });
            }

            _ => {
                if let Some(req_id) = id {
                    let reply = json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": format!("method not found: '{method}'")}
                    });
                    let _ = out_tx.send(reply.to_string());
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
    use crate::server_config::ServerConfig;
    use crate::types::{
        ChatChoice, ChatUsage, FunctionCall, MessageContent, ResponseStore, ToolCall,
    };
    use tokio::sync::{broadcast, RwLock};

    fn make_test_state(inference_tx: mpsc::Sender<InferenceRequest>) -> AppState {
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
            oasp_runtime: Arc::new(crate::handlers::oasp::OaspRuntime::default()),
            cluster: None,
            model_catalog: Arc::new(crate::backend::ModelCatalog::new()),
            kdn_router: Arc::new(crate::backend::KdnRouter::new()),
            topology_registry: Arc::new(crate::cluster::ClusterTopologyRegistry::default()),
            ops: Arc::new(crate::ops::OpsEngine::default()),
        }
    }

    #[tokio::test]
    async fn local_responses_warmup_continuation_tool_flow_and_store_false() {
        let (tx, mut rx) = mpsc::channel::<InferenceRequest>(8);
        let mock_worker = tokio::spawn(async move {
            let mut turn = 0usize;
            while let Some(req) = rx.recv().await {
                if let InferenceRequest::Chat {
                    request,
                    response_tx,
                } = req
                {
                    turn += 1;
                    let resp = if turn == 1 {
                        // First generation turn emits a tool call
                        assert_eq!(request.messages.len(), 3);
                        assert_eq!(request.messages[0].role, "system");
                        assert_eq!(request.messages[1].role, "user");
                        assert_eq!(request.messages[2].role, "user");
                        ChatCompletionResponse {
                            id: "chatcmpl-1".into(),
                            object: "chat.completion".into(),
                            created: 1,
                            model: request.model,
                            choices: vec![ChatChoice {
                                index: 0,
                                message: ChatMessage {
                                    role: "assistant".into(),
                                    content: None,
                                    reasoning_content: None,
                                    tool_calls: Some(vec![ToolCall {
                                        id: "call_metric_1".into(),
                                        call_type: "function".into(),
                                        function: FunctionCall {
                                            name: "get_metric".into(),
                                            arguments: "{\"key\":\"q4_arr\"}".into(),
                                        },
                                    }]),
                                    tool_call_id: None,
                                },
                                finish_reason: "tool_calls".into(),
                            }],
                            usage: ChatUsage {
                                prompt_tokens: 120,
                                completion_tokens: 18,
                                total_tokens: 138,
                            },
                        }
                    } else {
                        // Continuation turn includes assistant tool_call + delta tool output
                        assert_eq!(request.messages.len(), 5);
                        assert_eq!(request.messages[3].role, "assistant");
                        assert_eq!(request.messages[4].role, "tool");
                        assert_eq!(
                            request.messages[4].tool_call_id.as_deref(),
                            Some("call_metric_1")
                        );
                        ChatCompletionResponse {
                            id: "chatcmpl-2".into(),
                            object: "chat.completion".into(),
                            created: 2,
                            model: request.model,
                            choices: vec![ChatChoice {
                                index: 0,
                                message: ChatMessage {
                                    role: "assistant".into(),
                                    content: Some(MessageContent::Text("Q4 ARR is $42.5M.".into())),
                                    reasoning_content: None,
                                    tool_calls: None,
                                    tool_call_id: None,
                                },
                                finish_reason: "stop".into(),
                            }],
                            usage: ChatUsage {
                                prompt_tokens: 150,
                                completion_tokens: 10,
                                total_tokens: 160,
                            },
                        }
                    };
                    let _ = response_tx.send(Ok(resp));
                }
            }
        });

        let state = make_test_state(tx);

        // 1. generate: false prefix warm-up stores anchor without calling inference worker
        let (warm_resp, warm_calls) = execute_responses_local(
            &state,
            &json!({
                "model": "qwen3-test",
                "instructions": "You are a financial analyst.",
                "input": [{"role": "user", "content": "Shared context block for multiple forks."}],
                "generate": false,
                "x_ominix_cache": {
                    "pin_ttl_ms": 60000,
                    "semantic_boundaries": [
                        {"boundary_id": "b_root", "prefix_token_estimate": 5}
                    ]
                }
            }),
        )
        .await
        .expect("warm-up succeeds");
        assert!(warm_calls.is_empty());
        assert_eq!(warm_resp["status"], "completed");
        assert_eq!(warm_resp["output"], json!([]));
        let warm_id = warm_resp["id"].as_str().unwrap().to_string();

        // 2. Continuation turn 1: fork from warm_id and trigger tool call
        let (turn1_resp, turn1_calls) = execute_responses_local(
            &state,
            &json!({
                "model": "qwen3-test",
                "previous_response_id": warm_id,
                "input": [{"role": "user", "content": "Fetch q4_arr"}],
                "tools": [{
                    "type": "function",
                    "name": "get_metric",
                    "parameters": {"type": "object"}
                }],
                "x_ominix_cache": {
                    "semantic_boundaries": [
                        {"boundary_id": "b_root", "prefix_token_estimate": 5}
                    ]
                }
            }),
        )
        .await
        .expect("turn 1 succeeds");
        assert_eq!(turn1_calls.len(), 1);
        assert_eq!(turn1_calls[0].1, "call_metric_1");
        assert_eq!(
            turn1_resp["usage"]["semantic_checkpoint"]["restored_boundary_id"],
            "b_root"
        );
        let turn1_id = turn1_resp["id"].as_str().unwrap().to_string();

        // Verify multiplexed WS stream events preserve stream_id and function_call deltas
        let events = build_response_stream_events(&turn1_resp, &turn1_calls, Some("s_42"));
        assert!(events.iter().all(|e| e["stream_id"] == "s_42"));
        assert_eq!(events.first().unwrap()["type"], "response.created");
        assert!(events
            .iter()
            .any(|e| e["type"] == "response.output_item.added"));
        assert!(events
            .iter()
            .any(|e| e["type"] == "response.function_call_arguments.delta"));
        assert_eq!(events.last().unwrap()["type"], "response.completed");

        // 3. Continuation turn 2: delta-only function_call_output with store: false
        let (turn2_resp, _) = execute_responses_local(
            &state,
            &json!({
                "previous_response_id": turn1_id,
                "input": [{
                    "type": "function_call_output",
                    "call_id": "call_metric_1",
                    "output": "{\"q4_arr\":\"$42.5M\"}"
                }],
                "store": false
            }),
        )
        .await
        .expect("turn 2 succeeds");
        assert_eq!(
            turn2_resp["output"][0]["content"][0]["text"],
            "Q4 ARR is $42.5M."
        );
        let turn2_id = turn2_resp["id"].as_str().unwrap().to_string();

        // 4. store: false must NOT persist an anchor (continuation returns 404)
        let err = execute_responses_local(
            &state,
            &json!({
                "previous_response_id": turn2_id,
                "input": "Follow up"
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err.0, 404);

        // 5. engine/state telemetry reflects stored anchors and idle slots
        let snapshot = build_engine_state_params(&state).await;
        assert_eq!(snapshot["replicas"][0]["active_slots"], 0);
        assert_eq!(snapshot["replicas"][0]["stored_responses"], 2);

        drop(state);
        mock_worker.await.unwrap();
    }
}

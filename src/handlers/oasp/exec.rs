//! OASP/1.0-draft Task execution engines (upstream SSE via `crate::handlers::sse`,
//! unified `KdnRouter` backend, local MLX LLM/VLM, local ASR, and local TTS).

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use base64::Engine as _;
use oasp_sdk::OaspErrorCode;
use serde_json::{json, Value};
use tokio::sync::oneshot;
use tokio_stream::StreamExt;

use crate::backend::KdnRouteLease;
use crate::handlers::responses::{execute_responses_local, ResponsesUpstream};
use crate::inference::{InferenceRequest, TtsRequest};
use crate::state::AppState;
use crate::types::{SpeechCloneRequest, SpeechRequest, TranscriptionRequest};

use super::types::{classify_upstream_error, next_id, now_ms, ContextRecord};

#[allow(clippy::too_many_arguments)]
pub(super) async fn run_kdn_oasp_task(
    state: &AppState,
    lease: &KdnRouteLease,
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
    let resp_res = lease.backend.responses_sse(body).await;
    let up_resp = match resp_res {
        Ok(r) => r,
        Err(err) => {
            if err.status == 502 {
                state.kdn_router.mark_unhealthy(&lease.replica_id).await;
            }
            state.active_responses.fetch_sub(1, Ordering::Relaxed);
            emit_classified_failure(state, task_id, err.status, &err.code, &err.message).await;
            return;
        }
    };
    consume_upstream_sse_events(
        state,
        up_resp,
        task_id,
        owner_principal,
        parent_ctx_id,
        model,
        replica_id,
        cache_write,
        t_submit,
    )
    .await;
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn run_upstream_oasp_task(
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
            emit_classified_failure(state, task_id, status, "", &msg).await;
            return;
        }
    };
    consume_upstream_sse_events(
        state,
        up_resp,
        task_id,
        owner_principal,
        parent_ctx_id,
        model,
        replica_id,
        cache_write,
        t_submit,
    )
    .await;
}

async fn emit_classified_failure(
    state: &AppState,
    task_id: &str,
    status: u16,
    symbolic: &str,
    msg: &str,
) {
    let (code, sym) = classify_upstream_error(status, symbolic, msg);
    if code == OaspErrorCode::DeadlineMissed {
        state
            .oasp_runtime
            .emit_task_event(
                task_id,
                json!({
                    "type": "task.deadline_missed",
                    "code": code.as_i32(),
                    "error_code": sym,
                    "message": msg,
                }),
            )
            .await;
        state
            .oasp_runtime
            .on_task_terminal(state, task_id, "deadline_missed")
            .await;
    } else {
        state
            .oasp_runtime
            .emit_task_event(
                task_id,
                json!({
                    "type": "task.failed",
                    "status": status,
                    "code": code.as_i32(),
                    "error_code": sym,
                    "message": msg,
                }),
            )
            .await;
        state
            .oasp_runtime
            .on_task_terminal(state, task_id, "failed")
            .await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn consume_upstream_sse_events(
    state: &AppState,
    up_resp: reqwest::Response,
    task_id: &str,
    owner_principal: String,
    parent_ctx_id: Option<String>,
    model: String,
    replica_id: String,
    cache_write: bool,
    t_submit: Instant,
) {
    // Graceful JSON fallback for non-streaming HTTP workers (e.g., if a worker replies with
    // `Content-Type: application/json` instead of `text/event-stream` on `/v1/responses`).
    let is_json = up_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.to_ascii_lowercase().contains("application/json"))
        .unwrap_or(false);

    if is_json {
        let outcome = match up_resp.json::<Value>().await {
            Ok(resp_obj) => {
                let first_token_ms = t_submit.elapsed().as_millis() as u64;
                if let Some(outputs) = resp_obj.get("output").and_then(Value::as_array) {
                    for item in outputs {
                        match item.get("type").and_then(Value::as_str).unwrap_or("") {
                            "reasoning" => {
                                if let Some(summaries) = item.get("summary").and_then(Value::as_array) {
                                    for s in summaries {
                                        if let Some(txt) = s.get("text").and_then(Value::as_str) {
                                            if !txt.is_empty() {
                                                state
                                                    .oasp_runtime
                                                    .emit_task_event(
                                                        task_id,
                                                        json!({"type": "task.delta", "kind": "reasoning", "delta": txt}),
                                                    )
                                                    .await;
                                            }
                                        }
                                    }
                                }
                            }
                            "message" => {
                                if let Some(parts) = item.get("content").and_then(Value::as_array) {
                                    for p in parts {
                                        if let Some(txt) = p.get("text").and_then(Value::as_str) {
                                            if !txt.is_empty() {
                                                state
                                                    .oasp_runtime
                                                    .emit_task_event(
                                                        task_id,
                                                        json!({"type": "task.delta", "kind": "text", "delta": txt}),
                                                    )
                                                    .await;
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let is_incomplete = resp_obj["status"].as_str() == Some("incomplete");
                let output_ctx_id = if cache_write && !is_incomplete {
                    let cid = next_id("ctx");
                    let anchor_id = resp_obj
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::to_string);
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
                            anchors: Vec::new(),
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
                let mut completed_ev = json!({
                    "type": "task.completed",
                    "status": resp_obj.get("status").cloned().unwrap_or_else(|| json!("completed")),
                    "output_ctx_id": output_ctx_id,
                    "output": resp_obj["output"],
                    "usage": resp_obj["usage"],
                    "timing": {
                        "ttft_ms": first_token_ms,
                        "total_ms": total_ms,
                        "decode_ms": 0,
                        "tok_per_s": if total_ms > 0 && out_toks > 0 { ((out_toks as f64) / (total_ms as f64 / 1000.0) * 10.0).round() / 10.0 } else { 0.0 },
                    }
                });
                if is_incomplete {
                    completed_ev["incomplete_details"] = resp_obj
                        .get("incomplete_details")
                        .cloned()
                        .unwrap_or_else(|| json!({"reason": "max_output_tokens"}));
                    completed_ev["finish_reason"] = json!("length");
                }
                state
                    .oasp_runtime
                    .emit_task_event(task_id, completed_ev)
                    .await;
                "completed"
            }
            Err(e) => {
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({
                            "type": "task.failed",
                            "code": OaspErrorCode::UpstreamError.as_i32(),
                            "error_code": "upstream_error",
                            "message": format!("upstream JSON response parse error: {e}"),
                        }),
                    )
                    .await;
                "failed"
            }
        };
        state.active_responses.fetch_sub(1, Ordering::Relaxed);
        state
            .oasp_runtime
            .on_task_terminal(state, task_id, outcome)
            .await;
        return;
    }

    // Preserve exact UTF-8 byte-boundary lossless SSE framing (`crate::handlers::sse::events`).
    let events = crate::handlers::sse::events(up_resp.bytes_stream());
    tokio::pin!(events);
    let mut first_token_ms: Option<u64> = None;
    let mut outcome = "failed";
    let mut emitted_terminal = false;

    while let Some(event) = events.next().await {
        let ev = match event {
            Ok(value) => value,
            Err(e) => {
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({
                            "type": "task.failed",
                            "code": OaspErrorCode::UpstreamError.as_i32(),
                            "error_code": "upstream_error",
                            "message": format!("upstream stream error: {e}"),
                        }),
                    )
                    .await;
                emitted_terminal = true;
                break;
            }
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
                let is_incomplete = ev["type"] == "response.incomplete"
                    || resp_obj["status"].as_str() == Some("incomplete");
                let output_ctx_id = if cache_write && !is_incomplete {
                    let cid = next_id("ctx");
                    let anchor_id = resp_obj
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::to_string);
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
                            anchors: Vec::new(),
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
                let mut completed_ev = json!({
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
                });
                if is_incomplete {
                    let details = resp_obj
                        .get("incomplete_details")
                        .cloned()
                        .unwrap_or_else(|| json!({"reason": "max_output_tokens"}));
                    completed_ev["incomplete_details"] = details;
                    completed_ev["finish_reason"] = json!("length");
                }
                state
                    .oasp_runtime
                    .emit_task_event(task_id, completed_ev)
                    .await;
                outcome = "completed";
                emitted_terminal = true;
            }
            "response.cancelled" => {
                state
                    .oasp_runtime
                    .emit_task_event(
                        task_id,
                        json!({"type": "task.cancelled", "reason": "engine_cancelled"}),
                    )
                    .await;
                outcome = "cancelled";
                emitted_terminal = true;
            }
            "response.failed" => {
                let sym = ev
                    .pointer("/error/code")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let msg = ev
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("upstream failed");
                let (code, norm_sym) = classify_upstream_error(500, sym, msg);
                if code == OaspErrorCode::DeadlineMissed {
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({
                                "type": "task.deadline_missed",
                                "code": code.as_i32(),
                                "error_code": norm_sym,
                                "message": msg,
                            }),
                        )
                        .await;
                    outcome = "deadline_missed";
                } else {
                    state
                        .oasp_runtime
                        .emit_task_event(
                            task_id,
                            json!({
                                "type": "task.failed",
                                "code": code.as_i32(),
                                "error_code": norm_sym,
                                "message": msg,
                            }),
                        )
                        .await;
                    outcome = "failed";
                }
                emitted_terminal = true;
            }
            _ => {}
        }
    }

    // Never leave an OASP WebSocket client hanging until 30s stream timeout if an upstream
    // closed the connection without sending a terminal SSE event.
    if !emitted_terminal {
        state
            .oasp_runtime
            .emit_task_event(
                task_id,
                json!({
                    "type": "task.failed",
                    "code": OaspErrorCode::UpstreamError.as_i32(),
                    "error_code": "upstream_error",
                    "message": "upstream stream closed without a terminal response event",
                }),
            )
            .await;
    }

    state.active_responses.fetch_sub(1, Ordering::Relaxed);
    state
        .oasp_runtime
        .on_task_terminal(state, task_id, outcome)
        .await;
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn run_local_oasp_task(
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
            let is_incomplete = resp_obj["status"].as_str() == Some("incomplete");
            let output_ctx_id = if cache_write && !is_incomplete {
                let cid = next_id("ctx");
                let anchor_id = resp_obj
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_string);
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
                        anchors: Vec::new(),
                    },
                );
                Some(cid)
            } else {
                None
            };
            let total_ms = t_submit.elapsed().as_millis() as u64;
            let mut completed_ev = json!({
                "type": "task.completed",
                "status": resp_obj["status"],
                "output_ctx_id": output_ctx_id,
                "output": resp_obj["output"],
                "usage": resp_obj["usage"],
                "timing": {"ttft_ms": total_ms, "total_ms": total_ms, "decode_ms": 0, "tok_per_s": 0.0},
            });
            if is_incomplete {
                completed_ev["incomplete_details"] = json!({"reason": "max_output_tokens"});
                completed_ev["finish_reason"] = json!("length");
            }
            state
                .oasp_runtime
                .emit_task_event(task_id, completed_ev)
                .await;
            state
                .oasp_runtime
                .on_task_terminal(state, task_id, "completed")
                .await;
        }
        Err((status, msg)) => {
            emit_classified_failure(state, task_id, status, "", &msg).await;
        }
    }
}

/// Execute an OASP `modality: "asr"` task via `state.inference_tx` (`InferenceRequest::Transcribe`).
pub(super) async fn run_local_oasp_asr_task(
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
        emit_classified_failure(state, task_id, 500, "", "inference channel closed").await;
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
            state
                .oasp_runtime
                .on_task_terminal(state, task_id, "completed")
                .await;
        }
        Ok(Ok(Err(e))) => {
            emit_classified_failure(state, task_id, 500, "", &format!("ASR failed: {e}")).await;
        }
        Ok(Err(_)) => {
            emit_classified_failure(state, task_id, 500, "", "ASR worker dropped response").await;
        }
        Err(_) => {
            emit_classified_failure(state, task_id, 504, "", "ASR timed out").await;
        }
    }
}

/// Execute an OASP `modality: "tts"` task via `state.inference_tx`
/// (`InferenceRequest::Qwen3Tts` by default, or `InferenceRequest::Speech` for GPT-SoVITS).
pub(super) async fn run_local_oasp_tts_task(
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
                emit_classified_failure(
                    state,
                    task_id,
                    400,
                    "",
                    &format!("invalid reference_audio base64: {e}"),
                )
                .await;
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
        emit_classified_failure(state, task_id, 500, "", "inference channel closed").await;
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
            state
                .oasp_runtime
                .on_task_terminal(state, task_id, "completed")
                .await;
        }
        Ok(Ok(Err(e))) => {
            emit_classified_failure(state, task_id, 500, "", &format!("TTS failed: {e}")).await;
        }
        Ok(Err(_)) => {
            emit_classified_failure(state, task_id, 500, "", "TTS worker dropped response").await;
        }
        Err(_) => {
            emit_classified_failure(state, task_id, 504, "", "TTS timed out").await;
        }
    }
}

/// Execute an OASP `modality: "wam"` (World Action Model) task via `IMAGEWAM_UPSTREAM_URL`.
pub(super) async fn run_oasp_wam_task(
    state: &AppState,
    task_id: &str,
    model: String,
    payload: Value,
    t_submit: Instant,
) {
    match crate::handlers::robotics::call_predict_action(&payload).await {
        Ok(res) => {
            let action = res.get("action").cloned().unwrap_or_else(|| json!([]));
            let action_dim = res.get("action_dim").and_then(Value::as_u64).unwrap_or(14);
            let horizon = res.get("horizon").and_then(Value::as_u64).unwrap_or(16);
            let infer_ms = res.get("infer_ms").and_then(Value::as_f64).unwrap_or(0.0);
            let prompt_ms = res.get("prompt_ms").and_then(Value::as_f64).unwrap_or(0.0);
            let backbone = res.get("backbone").and_then(Value::as_str).unwrap_or("");
            let quant = res.get("quant").and_then(Value::as_str).unwrap_or("q8");
            let steps = res.get("steps").and_then(Value::as_u64).unwrap_or(10);
            let resolved_model = res
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(&model)
                .to_string();

            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.delta",
                        "kind": "action_chunk",
                        "action": action,
                        "action_dim": action_dim,
                        "horizon": horizon,
                        "infer_ms": infer_ms,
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
                        "modality": "wam",
                        "model": resolved_model,
                        "backbone": backbone,
                        "quant": quant,
                        "steps": steps,
                        "action": action,
                        "action_dim": action_dim,
                        "horizon": horizon,
                        "infer_ms": infer_ms,
                        "prompt_ms": prompt_ms,
                        "output": [{
                            "type": "action_chunk",
                            "action": action,
                            "action_dim": action_dim,
                            "horizon": horizon,
                        }],
                        "timing": { "ttft_ms": total_ms, "total_ms": total_ms },
                    }),
                )
                .await;
            state
                .oasp_runtime
                .on_task_terminal(state, task_id, "completed")
                .await;
        }
        Err((code, msg)) => {
            emit_classified_failure(state, task_id, code, "", &format!("ImageWAM failed: {msg}")).await;
        }
    }
}

/// Execute an OASP `modality: "video"` (MiniMax-H3) task via `H3_UPSTREAM_URL`
/// with strict OASP priority queueing and GPU contention deferral behind active `dsv41-serve` slots.
pub(super) async fn run_oasp_video_task(
    state: &AppState,
    task_id: &str,
    model: String,
    payload: Value,
    sched: super::types::ResolvedSchedule,
    t_submit: Instant,
) {
    let st_cb = state.clone();
    let tid_cb = task_id.to_string();
    let on_contention: crate::cluster::AdmissionEventCallback =
        std::sync::Arc::new(move |ev: crate::cluster::AdmissionStatus| {
            let st = st_cb.clone();
            let tid = tid_cb.clone();
            tokio::spawn(async move {
                match ev {
                    crate::cluster::AdmissionStatus::ContentionDeferred {
                        model_id,
                        node_id,
                        primary_active_slots,
                        defer_ms,
                    } => {
                        st.oasp_runtime
                            .emit_task_event(
                                &tid,
                                json!({
                                    "type": "task.admission",
                                    "state": "contention_deferred",
                                    "model": model_id,
                                    "node_id": node_id,
                                    "primary_active_slots": primary_active_slots,
                                    "defer_ms": defer_ms,
                                }),
                            )
                            .await;
                    }
                    crate::cluster::AdmissionStatus::ReplicaSelected {
                        model_id,
                        replica_id,
                        node_id,
                        base_url,
                        ..
                    } => {
                        st.oasp_runtime
                            .emit_task_event(
                                &tid,
                                json!({
                                    "type": "task.started",
                                    "model": model_id,
                                    "replica_id": replica_id,
                                    "node_id": node_id,
                                    "upstream": base_url,
                                }),
                            )
                            .await;
                    }
                    _ => {}
                }
            });
        });

    match crate::handlers::video::call_video_generate_scheduled(
        state.cluster.as_ref(),
        &payload,
        &sched,
        Some(&on_contention),
    )
    .await
    {
        Ok((res, queue_wait_ms, contention_deferred_ms)) => {
            let total_ms = t_submit.elapsed().as_millis() as u64;
            let resolved_model = res
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(&model)
                .to_string();
            let mp4_path = res.get("mp4_path").cloned().unwrap_or(Value::Null);
            let download_url = res.get("download_url").cloned().unwrap_or(Value::Null);
            let frames = res.get("frames").and_then(Value::as_u64).unwrap_or(0);
            let clip_s = res.get("clip_s").and_then(Value::as_f64).unwrap_or(0.0);

            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.delta",
                        "kind": "video",
                        "mp4_path": mp4_path,
                        "download_url": download_url,
                        "frames": frames,
                        "clip_s": clip_s,
                    }),
                )
                .await;

            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.completed",
                        "status": "completed",
                        "modality": "video",
                        "model": resolved_model,
                        "result": res,
                        "mp4_path": mp4_path,
                        "download_url": download_url,
                        "frames": frames,
                        "clip_s": clip_s,
                        "output": [{
                            "type": "video",
                            "mp4_path": mp4_path,
                            "download_url": download_url,
                            "frames": frames,
                            "clip_s": clip_s,
                        }],
                        "timing": {
                            "ttft_ms": total_ms,
                            "total_ms": total_ms,
                            "queue_wait_ms": queue_wait_ms,
                            "contention_deferred_ms": contention_deferred_ms,
                        },
                    }),
                )
                .await;
            state
                .oasp_runtime
                .on_task_terminal(state, task_id, "completed")
                .await;
        }
        Err((code, msg)) => {
            tracing::error!(
                "OASP video task {} (model={}) failed (status={}): {}",
                task_id,
                model,
                code,
                msg
            );
            emit_classified_failure(
                state,
                task_id,
                code,
                "",
                &format!("{model} video failed: {msg}"),
            )
            .await;
        }
    }
}

/// Execute an OASP `modality: "search"` (SearXNG) task via `SEARXNG_UPSTREAM_URL`
/// with OASP priority queueing.
pub(super) async fn run_oasp_search_task(
    state: &AppState,
    task_id: &str,
    model: String,
    payload: Value,
    sched: super::types::ResolvedSchedule,
    t_submit: Instant,
) {
    match crate::handlers::search::call_searxng_search_scheduled(&payload, &sched).await {
        Ok((res, queue_wait_ms)) => {
            let total_ms = t_submit.elapsed().as_millis() as u64;
            let results = res.get("results").cloned().unwrap_or_else(|| json!([]));
            let count = results.as_array().map(|a| a.len()).unwrap_or(0);
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.delta",
                        "kind": "search_results",
                        "count": count,
                        "results": results,
                    }),
                )
                .await;
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.completed",
                        "status": "completed",
                        "modality": "search",
                        "model": model,
                        "result": res,
                        "results": results,
                        "output": [{
                            "type": "search_results",
                            "count": count,
                            "results": results,
                        }],
                        "timing": {
                            "ttft_ms": total_ms,
                            "total_ms": total_ms,
                            "queue_wait_ms": queue_wait_ms,
                        },
                    }),
                )
                .await;
            state
                .oasp_runtime
                .on_task_terminal(state, task_id, "completed")
                .await;
        }
        Err((code, msg)) => {
            emit_classified_failure(state, task_id, code, "", &format!("SearXNG search failed: {msg}")).await;
        }
    }
}

/// Execute an OASP `modality: "agent_search"` (Agent-Reach) task via `AGENT_REACH_UPSTREAM_URL`
/// with OASP priority queueing.
pub(super) async fn run_oasp_agent_search_task(
    state: &AppState,
    task_id: &str,
    model: String,
    op: String,
    payload: Value,
    sched: super::types::ResolvedSchedule,
    t_submit: Instant,
) {
    let body_opt = if matches!(op.as_str(), "channels" | "doctor") {
        None
    } else {
        Some(&payload)
    };
    match crate::handlers::search::call_agent_reach_scheduled(&op, body_opt, &sched).await {
        Ok((res, queue_wait_ms)) => {
            let total_ms = t_submit.elapsed().as_millis() as u64;
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.delta",
                        "kind": "agent_search",
                        "op": op,
                        "result": res,
                    }),
                )
                .await;
            state
                .oasp_runtime
                .emit_task_event(
                    task_id,
                    json!({
                        "type": "task.completed",
                        "status": "completed",
                        "modality": "agent_search",
                        "model": model,
                        "op": op,
                        "result": res,
                        "output": [{
                            "type": "agent_search",
                            "op": op,
                            "result": res,
                        }],
                        "timing": {
                            "ttft_ms": total_ms,
                            "total_ms": total_ms,
                            "queue_wait_ms": queue_wait_ms,
                        },
                    }),
                )
                .await;
            state
                .oasp_runtime
                .on_task_terminal(state, task_id, "completed")
                .await;
        }
        Err((code, msg)) => {
            emit_classified_failure(
                state,
                task_id,
                code,
                "",
                &format!("Agent-Reach '{op}' failed: {msg}"),
            )
            .await;
        }
    }
}

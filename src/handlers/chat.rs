use std::time::Duration;

use salvo::hyper::body::Bytes;
use salvo::prelude::*;
use tokio_stream::StreamExt;

use crate::engines::ascend;
use crate::inference::InferenceRequest;
use crate::types::{ChatCompletionRequest, MessageContent, VlmCompletionRequest};

use super::helpers::{get_state, send_and_wait};

/// Timeout for LLM chat completions (can be long for large responses)
const CHAT_TIMEOUT: Duration = Duration::from_secs(300); // 5 minutes

fn chat_stream<G: Send + 'static>(
    response: reqwest::Response,
    lease: Option<G>,
) -> impl tokio_stream::Stream<Item = std::io::Result<Bytes>> {
    let is_sse = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.contains("text/event-stream"));
    async_stream::try_stream! {
        // A cluster slot remains occupied until the stream is dropped.
        let _lease = lease;
        let mut chunks = response.bytes_stream();
        if is_sse {
            let lines = super::sse::lines(chunks);
            tokio::pin!(lines);
            while let Some(line) = lines.next().await {
                yield enrich_chat_line(line?);
            }
        } else {
            while let Some(chunk) = chunks.next().await {
                yield chunk.map_err(std::io::Error::other)?;
            }
        }
    }
}

fn enrich_chat_line(line: Bytes) -> Bytes {
    let Ok(text) = std::str::from_utf8(&line) else {
        return line;
    };
    let body = text.trim_end_matches(['\r', '\n']);
    let Some(mut enriched) = super::files::enrich_deepseek_sse_line(body) else {
        return line;
    };
    enriched.push_str(&text[body.len()..]);
    Bytes::from(enriched)
}

/// POST /v1/chat/completions - OpenAI-compatible chat completions
#[handler]
pub async fn chat_completions(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;

    let raw_payload = req
        .payload_with_max_size(128 * 1024 * 1024)
        .await
        .map_err(|e| {
            tracing::error!("Failed to read chat request payload: {}", e);
            StatusError::bad_request()
        })?;
    let raw_bytes = raw_payload.to_vec();
    let parsed_top = serde_json::from_slice::<serde_json::Value>(&raw_bytes).ok();
    let http_sched =
        crate::handlers::oasp::types::resolve_http_schedule(req, parsed_top.as_ref(), "llm");

    // If a Huawei Ascend 8x910B / 2x8x910B cluster (OminiX-ds4f-ascend or vLLM-Ascend) is configured
    // and no explicit SGLang route claims this model, sticky-route and proxy raw JSON + SSE losslessly
    // so reasoning_content, tool_calls, and cached_tokens pass through.
    if let Some(cluster) = state.ascend_cluster.as_ref() {
        let parsed = serde_json::from_slice::<serde_json::Value>(&raw_bytes).ok();
        let model_name = parsed
            .as_ref()
            .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(String::from))
            .unwrap_or_default();
        let claimed_by_sglang = state
            .sglang_router
            .as_ref()
            .is_some_and(|r| r.routes_model(&model_name));
        if !claimed_by_sglang && cluster.routes_model(&model_name) {
            let accept_hdr = req
                .headers()
                .get(salvo::http::header::ACCEPT)
                .and_then(|v| v.to_str().ok())
                .map(String::from);
            let affinity_key = req
                .headers()
                .get("x-session-id")
                .and_then(|v| v.to_str().ok())
                .map(String::from)
                .or_else(|| {
                    parsed.as_ref().and_then(|v| {
                        v.get("prompt_cache_key")
                            .or_else(|| v.get("user"))
                            .and_then(|s| s.as_str())
                            .map(String::from)
                    })
                });
            let active_mode = cluster.active_mode().await;
            let sched_bytes =
                crate::handlers::oasp::types::inject_resolved_schedule_bytes(raw_bytes, &http_sched);
            match cluster
                .post_chat_completions(sched_bytes, accept_hdr.as_deref(), affinity_key.as_deref())
                .await
            {
                Ok((replica_id, upstream_resp)) => {
                    let status = salvo::http::StatusCode::from_u16(upstream_resp.status().as_u16())
                        .unwrap_or(salvo::http::StatusCode::OK);
                    res.status_code(status);
                    crate::handlers::oasp::types::apply_schedule_headers(res, &http_sched, 0, None);
                    if let Ok(hv) = replica_id.parse() {
                        res.headers_mut().insert("x-ominix-replica", hv);
                    }
                    if let Ok(hv) = active_mode.as_str().parse() {
                        res.headers_mut().insert("x-ominix-ascend-mode", hv);
                    }
                    if let Some(ct) = upstream_resp.headers().get(reqwest::header::CONTENT_TYPE) {
                        if let Ok(ct_str) = ct.to_str() {
                            if let Ok(hv) = ct_str.parse() {
                                res.headers_mut()
                                    .insert(salvo::http::header::CONTENT_TYPE, hv);
                            }
                        }
                    }
                    res.headers_mut().insert(
                        salvo::http::header::CACHE_CONTROL,
                        "no-cache".parse().unwrap(),
                    );
                    let mut byte_stream = upstream_resp.bytes_stream();
                    let body_stream = async_stream::stream! {
                        while let Some(item) = byte_stream.next().await {
                            match item {
                                Ok(chunk) => yield Ok::<Bytes, std::io::Error>(chunk),
                                Err(err) => {
                                    tracing::warn!("Ascend cluster chat stream error: {err}");
                                    yield Err(std::io::Error::other(err.to_string()));
                                    break;
                                }
                            }
                        }
                    };
                    res.stream(body_stream);
                }
                Err((code, msg)) => {
                    let status = salvo::http::StatusCode::from_u16(code)
                        .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                    crate::error::render_error(res, status, &msg, "upstream_error");
                }
            }
            return Ok(());
        }
    }

    // ADR 0005 multi-upstream cluster routing (supports lazy-loading cold models,
    // bounded pending admission queue, prefix-affinity + least-loaded replica selection).
    if let Some(cluster) = state.cluster.as_ref() {
        let parsed_val = serde_json::from_slice::<serde_json::Value>(&raw_bytes).ok();
        let model_name = parsed_val
            .as_ref()
            .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(String::from))
            .unwrap_or_default();
        let claimed_by_sglang = state
            .sglang_router
            .as_ref()
            .is_some_and(|r| r.routes_model(&model_name))
            || (!cluster.is_elastic_model(&model_name).await && state.kdn_router.has_kdn_prefill_pair(&model_name).await);
        if !claimed_by_sglang && cluster.is_model_rejected(&model_name).await {
            crate::error::render_error(
                res,
                salvo::http::StatusCode::NOT_FOUND,
                &format!("model '{model_name}' is disabled or not enabled in cluster config"),
                "model_not_found",
            );
            return Ok(());
        }
        if !claimed_by_sglang && cluster.routes_model(&model_name).await {
            let prefix_key = parsed_val
                .as_ref()
                .and_then(crate::backend::extract_prefix_key_from_chat);
            let opts = crate::cluster::AcquireOptions {
                prefix_key,
                preferred_replica_id: None,
                strict_replica_pin: false,
                schedule_class: http_sched.class.clone(),
                priority: http_sched.priority,
            };
            let lease = match cluster.acquire_replica(&model_name, opts, None).await {
                Ok(l) => l,
                Err(err) => {
                    let sc = salvo::http::StatusCode::from_u16(err.http_status())
                        .unwrap_or(salvo::http::StatusCode::SERVICE_UNAVAILABLE);
                    crate::error::render_error(res, sc, &err.to_string(), err.error_code());
                    return Ok(());
                }
            };

            let prepared_bytes =
                match crate::handlers::files::prepare_deepseek_chat_bytes(raw_bytes).await {
                    Ok(b) => crate::handlers::oasp::types::inject_resolved_schedule_bytes(
                        b,
                        &http_sched,
                    ),
                    Err((code, msg)) => {
                        let sc = salvo::http::StatusCode::from_u16(code)
                            .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
                        crate::error::render_error(res, sc, &msg, "invalid_request_error");
                        return Ok(());
                    }
                };
            let accept_hdr = req
                .headers()
                .get(salvo::http::header::ACCEPT)
                .and_then(|v| v.to_str().ok())
                .map(String::from);
            match lease
                .post_chat_completions(prepared_bytes, accept_hdr.as_deref())
                .await
            {
                Ok(upstream_resp) => {
                    let status = salvo::http::StatusCode::from_u16(upstream_resp.status().as_u16())
                        .unwrap_or(salvo::http::StatusCode::OK);
                    res.status_code(status);
                    crate::handlers::oasp::types::apply_schedule_headers(res, &http_sched, 0, None);
                    let ct_string = upstream_resp
                        .headers()
                        .get(reqwest::header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    if let Some(ref ct_str) = ct_string {
                        if let Ok(hv) = ct_str.parse() {
                            res.headers_mut()
                                .insert(salvo::http::header::CONTENT_TYPE, hv);
                        }
                    }
                    if let Ok(hv) = lease.replica_id.parse() {
                        res.headers_mut().insert("x-ominix-replica-id", hv);
                    }
                    if let Ok(hv) = lease.node_id.parse() {
                        res.headers_mut().insert("x-ominix-node-id", hv);
                    }
                    let is_json = ct_string
                        .as_deref()
                        .is_some_and(|s| s.contains("application/json"));
                    if is_json {
                        match upstream_resp.bytes().await {
                            Ok(body_bytes) => {
                                if let Ok(mut val) =
                                    serde_json::from_slice::<serde_json::Value>(&body_bytes)
                                {
                                    crate::handlers::files::enrich_deepseek_usage(&mut val);
                                    res.render(Json(val));
                                } else {
                                    let _ = res.write_body(body_bytes);
                                }
                            }
                            Err(err) => {
                                crate::error::render_error(
                                    res,
                                    salvo::http::StatusCode::BAD_GATEWAY,
                                    &format!("cluster upstream response read error: {err}"),
                                    "upstream_error",
                                );
                            }
                        }
                    } else {
                        res.headers_mut().insert(
                            salvo::http::header::CACHE_CONTROL,
                            "no-cache".parse().unwrap(),
                        );
                        res.stream(chat_stream(upstream_resp, Some(lease)));
                    }
                }
                Err((code, msg)) => {
                    let status = salvo::http::StatusCode::from_u16(code)
                        .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                    crate::error::render_error(res, status, &msg, "upstream_error");
                }
            }
            return Ok(());
        }
    }

    // Unified health-aware KV-directory router (merges Ascend 910B, MLX, and multi-upstream
    // HTTP backends while excluding unhealthy/draining replicas automatically).
    if !state.kdn_router.is_empty().await {
        let parsed_val = serde_json::from_slice::<serde_json::Value>(&raw_bytes).ok();
        let model_name = parsed_val
            .as_ref()
            .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(String::from))
            .unwrap_or_default();
        let claimed_by_sglang = state
            .sglang_router
            .as_ref()
            .is_some_and(|r| r.routes_model(&model_name));
        if !claimed_by_sglang && state.kdn_router.has_route_for_model(&model_name).await {
            let prefix_key = parsed_val
                .as_ref()
                .and_then(crate::backend::extract_prefix_key_from_chat);
            let require_vision = raw_bytes.windows(9).any(|w| w == b"image_url")
                || raw_bytes.windows(11).any(|w| w == b"input_image")
                || raw_bytes.windows(7).any(|w| w == b"file_id");
            let estimated_tokens = raw_bytes.len() / 4;
            let topo_links = state.topology_registry.snapshot().await.links;
            let live_link = crate::backend::select_best_kdn_link(&topo_links);
            let ctx_id = parsed_val
                .as_ref()
                .and_then(|v| v.pointer("/x_ominix_cache/ctx_id").and_then(|c| c.as_str()))
                .map(str::to_string);
            let route_req = crate::backend::KdnRouteRequest {
                model_id: model_name.clone(),
                prefix_key,
                preferred_replica_id: None,
                strict_preferred: false,
                estimated_prompt_tokens: Some(estimated_tokens),
                require_vision,
                link: live_link.clone(),
            };
            let prepared_bytes =
                match crate::handlers::files::prepare_deepseek_chat_bytes(raw_bytes).await {
                    Ok(b) => crate::handlers::oasp::types::inject_resolved_schedule_bytes(
                        b,
                        &http_sched,
                    ),
                    Err((code, msg)) => {
                        let sc = salvo::http::StatusCode::from_u16(code)
                            .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
                        crate::error::render_error(res, sc, &msg, "invalid_request_error");
                        return Ok(());
                    }
                };
            let orch_out = match state
                .kdn_router
                .orchestrate_prefill_and_lease(crate::backend::KdnOrchestrationRequest {
                    route: route_req,
                    total_prompt_tokens: estimated_tokens,
                    cached_edge_tokens: 0,
                    ctx_id,
                    prompt_token_ids: None,
                    explicit_chunk_ids: None,
                    link: live_link,
                    prefill_http_body: Some(prepared_bytes.clone()),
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
            }
            let lease = orch_out.decode_lease;
            let accept_hdr = req
                .headers()
                .get(salvo::http::header::ACCEPT)
                .and_then(|v| v.to_str().ok())
                .map(String::from);
            let replica_id = lease.replica_id.clone();
            let node_id = lease.node_id.clone();
            match lease.backend.chat_completions(prepared_bytes, accept_hdr).await {
                Ok(crate::backend::BackendChatResponse::Stream { response: upstream_resp }) => {
                    let status = salvo::http::StatusCode::from_u16(upstream_resp.status().as_u16())
                        .unwrap_or(salvo::http::StatusCode::OK);
                    res.status_code(status);
                    crate::handlers::oasp::types::apply_schedule_headers(res, &http_sched, 0, None);
                    let ct_string = upstream_resp
                        .headers()
                        .get(reqwest::header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    if let Some(ref ct_str) = ct_string {
                        if let Ok(hv) = ct_str.parse() {
                            res.headers_mut()
                                .insert(salvo::http::header::CONTENT_TYPE, hv);
                        }
                    }
                    if let Ok(hv) = replica_id.parse() {
                        res.headers_mut().insert("x-ominix-replica-id", hv);
                    }
                    if let Ok(hv) = node_id.parse() {
                        res.headers_mut().insert("x-ominix-node-id", hv);
                    }
                    let is_json = ct_string
                        .as_deref()
                        .is_some_and(|s| s.contains("application/json"));
                    if is_json {
                        match upstream_resp.bytes().await {
                            Ok(body_bytes) => {
                                if let Ok(mut val) =
                                    serde_json::from_slice::<serde_json::Value>(&body_bytes)
                                {
                                    crate::handlers::files::enrich_deepseek_usage(&mut val);
                                    res.render(Json(val));
                                } else {
                                    let _ = res.write_body(body_bytes);
                                }
                            }
                            Err(err) => {
                                crate::error::render_error(
                                    res,
                                    salvo::http::StatusCode::BAD_GATEWAY,
                                    &format!("upstream response read error: {err}"),
                                    "upstream_error",
                                );
                            }
                        }
                    } else {
                        res.headers_mut().insert(
                            salvo::http::header::CACHE_CONTROL,
                            "no-cache".parse().unwrap(),
                        );
                        res.stream(chat_stream(upstream_resp, Some(lease)));
                    }
                }
                Ok(crate::backend::BackendChatResponse::Json { status, mut body, .. }) => {
                    let sc = salvo::http::StatusCode::from_u16(status)
                        .unwrap_or(salvo::http::StatusCode::OK);
                    res.status_code(sc);
                    crate::handlers::oasp::types::apply_schedule_headers(res, &http_sched, 0, None);
                    crate::handlers::files::enrich_deepseek_usage(&mut body);
                    res.render(Json(body));
                }
                Err(err) => {
                    if err.status == 502 {
                        state.kdn_router.mark_unhealthy(&replica_id).await;
                    }
                    let status = salvo::http::StatusCode::from_u16(err.status)
                        .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                    crate::error::render_error(res, status, &err.message, &err.code);
                }
            }
            return Ok(());
        }
    }

    // Fallback single upstream passthrough when KdnRouter is empty (`OMINIX_RESPONSES_UPSTREAM_URL`)
    if let Some(upstream) = state.responses_upstream.as_ref() {
        let model_name = serde_json::from_slice::<serde_json::Value>(&raw_bytes)
            .ok()
            .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(String::from))
            .unwrap_or_default();
        let claimed_by_sglang = state
            .sglang_router
            .as_ref()
            .is_some_and(|r| r.routes_model(&model_name));
        if !claimed_by_sglang && (model_name.is_empty() || upstream.routes_model(&model_name)) {
            let prepared_bytes = match crate::handlers::files::prepare_deepseek_chat_bytes(raw_bytes).await {
                Ok(b) => crate::handlers::oasp::types::inject_resolved_schedule_bytes(b, &http_sched),
                Err((code, msg)) => {
                    let sc = salvo::http::StatusCode::from_u16(code)
                        .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
                    crate::error::render_error(res, sc, &msg, "invalid_request_error");
                    return Ok(());
                }
            };
            let accept_hdr = req
                .headers()
                .get(salvo::http::header::ACCEPT)
                .and_then(|v| v.to_str().ok())
                .map(String::from);
            match upstream
                .post_chat_completions(prepared_bytes, accept_hdr.as_deref())
                .await
            {
                Ok(upstream_resp) => {
                    let status = salvo::http::StatusCode::from_u16(upstream_resp.status().as_u16())
                        .unwrap_or(salvo::http::StatusCode::OK);
                    res.status_code(status);
                    crate::handlers::oasp::types::apply_schedule_headers(res, &http_sched, 0, None);
                    let ct_string = upstream_resp
                        .headers()
                        .get(reqwest::header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    if let Some(ref ct_str) = ct_string {
                        if let Ok(hv) = ct_str.parse() {
                            res.headers_mut()
                                .insert(salvo::http::header::CONTENT_TYPE, hv);
                        }
                    }
                    let is_json = ct_string
                        .as_deref()
                        .is_some_and(|s| s.contains("application/json"));
                    if is_json {
                        match upstream_resp.bytes().await {
                            Ok(body_bytes) => {
                                if let Ok(mut val) = serde_json::from_slice::<serde_json::Value>(&body_bytes) {
                                    crate::handlers::files::enrich_deepseek_usage(&mut val);
                                    res.render(Json(val));
                                } else {
                                    let _ = res.write_body(body_bytes);
                                }
                            }
                            Err(err) => {
                                crate::error::render_error(
                                    res,
                                    salvo::http::StatusCode::BAD_GATEWAY,
                                    &format!("upstream response read error: {err}"),
                                    "upstream_error",
                                );
                            }
                        }
                    } else {
                        res.headers_mut().insert(
                            salvo::http::header::CACHE_CONTROL,
                            "no-cache".parse().unwrap(),
                        );
                        res.stream(chat_stream::<crate::cluster::ReplicaLease>(upstream_resp, None));
                    }
                }
                Err((code, msg)) => {
                    let status = salvo::http::StatusCode::from_u16(code)
                        .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                    crate::error::render_error(res, status, &msg, "upstream_error");
                }
            }
            return Ok(());
        }
    }

    let request: ChatCompletionRequest =
        serde_json::from_slice(&raw_bytes).map_err(|e| {
            tracing::error!("Failed to parse request: {}", e);
            StatusError::bad_request()
        })?;

    let is_streaming = request.stream.unwrap_or(false);

    // Exact, administrator-configured model ids route to OminiX-SGLang. A
    // mapped route is fail-closed: transport/protocol failures never fall back
    // to a different local MLX model.
    if let Some(router) = state
        .sglang_router
        .as_ref()
        .filter(|router| router.routes_model(&request.model))
    {
        if let Err(error) = router.render_chat_completion(&request, res).await {
            tracing::error!(
                model = %request.model,
                error_class = error.log_class(),
                "OminiX-SGLang request failed"
            );
            let status = if error.is_client_error() {
                salvo::http::StatusCode::BAD_REQUEST
            } else if error.is_timeout() {
                salvo::http::StatusCode::GATEWAY_TIMEOUT
            } else if error.is_unavailable() {
                salvo::http::StatusCode::SERVICE_UNAVAILABLE
            } else {
                salvo::http::StatusCode::BAD_GATEWAY
            };
            crate::error::render_error(res, status, error.public_message(), "upstream_error");
        }
        return Ok(());
    }

    // Detect multimodal (image) content → route to VLM engine
    let image_b64 = request.messages.iter().rev().find_map(|m| {
        m.content.as_ref().and_then(|c| c.image_base64())
    });
    if let Some(image) = image_b64 {
        let prompt = request.messages.iter().rev().find_map(|m| {
            m.content.as_ref().map(|c| c.as_text().to_string()).filter(|t| !t.is_empty())
        }).unwrap_or_default();

        let vlm_req = VlmCompletionRequest {
            model: request.model.clone(),
            image,
            prompt,
            temperature: request.temperature,
            max_tokens: request.max_tokens,
        };

        let vlm_response = send_and_wait(
            &state.inference_tx,
            |tx| InferenceRequest::VlmCompletion { request: vlm_req, response_tx: tx },
            CHAT_TIMEOUT,
        )
        .await?;

        // Wrap VLM response in OpenAI chat completions format
        let chat_response = serde_json::json!({
            "id": vlm_response.id,
            "object": "chat.completion",
            "created": vlm_response.created,
            "model": vlm_response.model,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": vlm_response.content },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": vlm_response.usage.prompt_tokens,
                "completion_tokens": vlm_response.usage.completion_tokens,
                "total_tokens": vlm_response.usage.total_tokens
            }
        });

        if is_streaming {
            let content = vlm_response.content;
            let sse = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                serde_json::json!({
                    "id": vlm_response.id,
                    "object": "chat.completion.chunk",
                    "created": vlm_response.created,
                    "model": vlm_response.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": "stop"}]
                })
            );
            res.headers_mut().insert("Content-Type", "text/event-stream".parse().unwrap());
            res.write_body(sse).ok();
        } else {
            res.render(Json(chat_response));
        }
        return Ok(());
    }

    let response = send_and_wait(
        &state.inference_tx,
        |tx| InferenceRequest::Chat { request, response_tx: tx },
        CHAT_TIMEOUT,
    )
    .await?;

    if is_streaming {
        // Convert non-streaming response to SSE format for clients that expect streaming
        let content = response.choices.first()
            .and_then(|c| c.message.content.as_ref().map(|mc| mc.as_text().to_string()))
            .unwrap_or_default();
        let tool_calls = response.choices.first()
            .and_then(|c| c.message.tool_calls.clone());
        let finish_reason = response.choices.first()
            .map(|c| c.finish_reason.clone())
            .unwrap_or_else(|| "stop".to_string());

        // Build delta with role, optional content, and optional tool_calls
        let mut delta = serde_json::json!({ "role": "assistant" });
        if !content.is_empty() {
            delta["content"] = serde_json::json!(content);
        }
        if let Some(tc) = &tool_calls {
            // Add index to each tool call for OpenAI streaming compatibility
            let indexed_tc: Vec<serde_json::Value> = tc.iter().enumerate().map(|(i, call)| {
                let mut v = serde_json::to_value(call).unwrap_or_default();
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("index".to_string(), serde_json::json!(i));
                }
                v
            }).collect();
            delta["tool_calls"] = serde_json::json!(indexed_tc);
        }

        let chunk1 = serde_json::json!({
            "id": response.id,
            "object": "chat.completion.chunk",
            "created": response.created,
            "model": response.model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": serde_json::Value::Null
            }]
        });
        let chunk2 = serde_json::json!({
            "id": response.id,
            "object": "chat.completion.chunk",
            "created": response.created,
            "model": response.model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        });

        let chunk1_str = serde_json::to_string(&chunk1).unwrap_or_default();
        let chunk2_str = serde_json::to_string(&chunk2).unwrap_or_default();
        let body = format!("data: {}\n\ndata: {}\n\ndata: [DONE]\n\n", chunk1_str, chunk2_str);

        res.headers_mut().insert(
            salvo::http::header::CONTENT_TYPE,
            "text/event-stream; charset=utf-8".parse().unwrap(),
        );
        res.headers_mut().insert(
            salvo::http::header::CACHE_CONTROL,
            "no-cache".parse().unwrap(),
        );
        res.write_body(body).ok();
    } else {
        res.render(Json(response));
    }
    Ok(())
}

/// POST /v1/chat/completions/ascend — LLM chat on Ascend NPU
///
/// Proxies to a llama-server instance running on the Ascend NPU.
/// Supports the full OpenAI chat completions API (100+ model architectures).
#[handler]
pub async fn chat_completions_ascend(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;

    let ascend_cfg = state.ascend_config.as_ref().ok_or_else(|| {
        tracing::error!("Ascend backend not configured");
        StatusError::internal_server_error()
    })?;

    if !ascend_cfg.has_llm() {
        crate::error::render_error(
            res,
            salvo::http::StatusCode::SERVICE_UNAVAILABLE,
            "Ascend LLM not available. Set ASCEND_LLM_MODEL.",
            "unavailable",
        );
        return Ok(());
    }

    let request: ChatCompletionRequest = req.parse_json().await.map_err(|e| {
        tracing::error!("Failed to parse request: {}", e);
        StatusError::bad_request()
    })?;

    let cfg = ascend_cfg.clone();
    let response = tokio::task::spawn_blocking(move || {
        let server = ascend::AscendLlmServer::new((*cfg).clone())?;
        server.chat_completions(&request)
    })
    .await
    .map_err(|e| {
        tracing::error!("Ascend LLM task failed: {}", e);
        StatusError::internal_server_error()
    })?
    .map_err(|e| {
        tracing::error!("Ascend LLM error: {}", e);
        StatusError::internal_server_error()
    })?;

    res.render(Json(response));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn usage_enrichment_preserves_chinese_text_and_line_endings() {
        let data = "data: {\"delta\":\"现金流\",\"usage\":{\"prompt_tokens\":12}}\r\n\r\ndata: [DONE]\n\n";
        let bytes = data.as_bytes().chunks(1).map(|s| Ok(Bytes::copy_from_slice(s)));
        let lines = super::super::sse::lines(tokio_stream::iter(bytes));
        tokio::pin!(lines);
        let mut output = Vec::new();
        while let Some(line) = lines.next().await {
            output.extend_from_slice(&enrich_chat_line(line.unwrap()));
        }
        let output = std::str::from_utf8(&output).unwrap();
        let json = output.strip_prefix("data: ").unwrap()
            .strip_suffix("\r\n\r\ndata: [DONE]\n\n").unwrap();
        let event: serde_json::Value = serde_json::from_str(json).unwrap();
        assert_eq!(event["delta"], "现金流");
        assert_eq!(event["usage"]["prompt_cache_miss_tokens"], 12);
    }
}

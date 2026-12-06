use salvo::prelude::*;
use tokio::sync::oneshot;

use crate::inference::{InferenceRequest, ModelStatus};

use super::helpers::get_state;

/// GET /health - Health check (includes version for quick identification)
#[handler]
pub async fn health(res: &mut Response) {
    res.render(Json(serde_json::json!({
        "status": "healthy",
        "service": "ominix-api",
        "version": crate::version::full_version()
    })));
}

/// GET /readyz - Readiness check for configured external inference routes.
///
/// Process liveness remains `/health`. When neither Ascend vLLM cluster nor
/// OminiX-SGLang route is configured, local-only operation is immediately ready.
#[handler]
pub async fn readiness(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let mut ready = true;
    let ascend_status = match &state.ascend_cluster {
        Some(cluster) => {
            let (ok, summary) = cluster.readiness_summary().await;
            if !ok {
                ready = false;
            }
            summary
        }
        None => serde_json::json!({"configured": false}),
    };
    let sglang_status = match &state.sglang_router {
        Some(router) => {
            let st = router.status().await;
            if !st.model_ready {
                ready = false;
            }
            serde_json::to_value(st).unwrap_or_default()
        }
        None => serde_json::json!({"configured": false}),
    };

    let ds4f_mlx_status = match &state.responses_upstream {
        Some(up) => serde_json::json!({
            "configured": true,
            "backend": "ominix-ds4f-mlx",
            "url": up.base_url(),
        }),
        None => serde_json::json!({"configured": false}),
    };

    if !ready {
        res.status_code(salvo::http::StatusCode::SERVICE_UNAVAILABLE);
    }
    res.render(Json(serde_json::json!({
        "status": if ready { "ready" } else { "not_ready" },
        "ascend": ascend_status,
        "ascend_vllm": ascend_status,
        "ds4f_mlx": ds4f_mlx_status,
        "sglang_cuda": sglang_status
    })));
    Ok(())
}

/// GET /v1/models - List available models (queries live status + TTS pool)
#[handler]
pub async fn list_models(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;

    let (response_tx, response_rx) = oneshot::channel();
    state
        .inference_tx
        .send(InferenceRequest::GetModelStatus { response_tx })
        .await
        .map_err(|_| StatusError::internal_server_error())?;

    let status: ModelStatus = response_rx
        .await
        .map_err(|_| StatusError::internal_server_error())?;

    let now = chrono::Utc::now().timestamp();
    let mut data = Vec::new();
    let mut upstream_machine: Option<serde_json::Value> = None;
    let mut backends_meta = serde_json::Map::new();

    if let Some(cluster) = &state.ascend_cluster {
        let (ascend_models, machine) = cluster.models_and_machine().await;
        data.extend(ascend_models);
        let key = machine
            .get("backend")
            .and_then(|v| v.as_str())
            .unwrap_or(cluster.backend_str())
            .to_string();
        backends_meta.insert(key, machine.clone());
        upstream_machine = Some(machine);
    }

    if let Some(upstream) = &state.responses_upstream {
        if let Some(val) = upstream.get_models().await {
            if let Some(m) = val.get("machine").cloned() {
                backends_meta.insert("ominix-ds4f-mlx".to_string(), m.clone());
                if upstream_machine.is_none() {
                    upstream_machine = Some(m);
                }
            }
            let max_model_len = std::env::var("OMINIX_MAX_MODEL_LEN")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(262_144);
            let max_output_tokens = std::env::var("OMINIX_MAX_OUTPUT_TOKENS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(131_072);
            if let Some(items) = val.get("data").and_then(|v| v.as_array()) {
                for item in items {
                    if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                        if !upstream.routes_model(id) {
                            continue;
                        }
                    }
                    let mut obj = item.clone();
                    if let Some(map) = obj.as_object_mut() {
                        map.entry("backend")
                            .or_insert_with(|| serde_json::json!("ominix-ds4f-mlx"));
                        map.entry("max_model_len")
                            .or_insert_with(|| serde_json::json!(max_model_len));
                        map.entry("context_length")
                            .or_insert_with(|| serde_json::json!(max_model_len));
                        map.entry("max_output_tokens")
                            .or_insert_with(|| serde_json::json!(max_output_tokens));
                        map.entry("endpoints").or_insert_with(|| {
                            serde_json::json!([
                                "/v1/chat/completions",
                                "/v1/responses",
                                "/v1/oasp/ws"
                            ])
                        });
                    }
                    data.push(obj);
                }
            }
        }
    }

    if let Some(router) = &state.sglang_router {
        if router.status().await.model_ready {
            for id in router.model_ids() {
                data.push(serde_json::json!({
                    "id": id, "object": "model", "created": now,
                    "owned_by": "ominix-sglang", "type": "llm",
                    "backend": "cuda-worker-v0",
                    "endpoints": ["/v1/chat/completions"]
                }));
            }
        }
    }

    if let Some(ref id) = status.llm {
        let routed_remotely = state
            .sglang_router
            .as_ref()
            .is_some_and(|router| router.routes_model(id));
        if !routed_remotely {
            data.push(serde_json::json!({
                "id": id, "object": "model", "created": now,
                "owned_by": "local", "type": "llm",
                "endpoints": ["/v1/chat/completions"]
            }));
        }
    }
    if let Some(ref id) = status.asr {
        let endpoint = match id.as_str() {
            "qwen3-asr" => "/v1/audio/asr/qwen3",
            "paraformer" => "/v1/audio/asr/paraformer",
            _ => "/v1/audio/transcriptions",
        };
        data.push(serde_json::json!({
            "id": id, "object": "model", "created": now,
            "owned_by": "local", "type": "asr",
            "endpoints": [endpoint, "/v1/audio/transcriptions"]
        }));
    }
    if let Some(ref id) = status.tts {
        data.push(serde_json::json!({
            "id": id, "object": "model", "created": now,
            "owned_by": "local", "type": "tts",
            "endpoints": ["/v1/audio/tts/sovits"]
        }));
    }
    // TTS pool models (Qwen3-TTS): scan disk for available models
    // The pool auto-loads these on demand, so report whatever is on disk.
    for (variant, endpoint) in [
        ("customvoice", "/v1/audio/tts/qwen3"),
        ("base", "/v1/audio/tts/clone"),
    ] {
        if let Some(name) = find_tts_model_name(variant) {
            data.push(serde_json::json!({
                "id": name, "object": "model", "created": now,
                "owned_by": "local", "type": "qwen3_tts",
                "endpoints": [endpoint]
            }));
        }
    }
    if let Some(ref id) = status.image {
        data.push(serde_json::json!({
            "id": id, "object": "model", "created": now,
            "owned_by": "local", "type": "image",
            "endpoints": ["/v1/images/generations"]
        }));
    }
    if let Some(ref id) = status.vlm {
        data.push(serde_json::json!({
            "id": id, "object": "model", "created": now,
            "owned_by": "local", "type": "vlm",
            "endpoints": ["/v1/vlm/completions"]
        }));
    }

    let mut payload = serde_json::json!({
        "object": "list",
        "data": data
    });
    if let Some(machine) = upstream_machine {
        payload["machine"] = machine;
    }
    if !backends_meta.is_empty() {
        payload["backends"] = serde_json::Value::Object(backends_meta);
    }
    res.render(Json(payload));
    Ok(())
}

/// GET /v1/oasp/state - Live OASP/1.0-draft engine telemetry snapshot
#[handler]
pub async fn oasp_state(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    if let Some(cluster) = &state.ascend_cluster {
        let mut snap = cluster.build_oasp_engine_state(state).await;
        if let Some(upstream) = &state.responses_upstream {
            if let Some(mlx_snap) = upstream.oasp_state().await {
                snap["secondary_backends"] = serde_json::json!({
                    "ominix-ds4f-mlx": mlx_snap
                });
            }
        }
        res.render(Json(snap));
        return Ok(());
    }
    if let Some(upstream) = &state.responses_upstream {
        if let Some(snap) = upstream.oasp_state().await {
            res.render(Json(snap));
            return Ok(());
        }
    }
    res.render(Json(serde_json::json!({
        "protocol": crate::handlers::oasp::OASP_PROTOCOL_VERSION,
        "upstream": state.responses_upstream.as_ref().map(|u| u.base_url()),
        "status": "ready"
    })));
    Ok(())
}

/// Scan standard TTS model directories for a specific variant.
/// Returns the directory name if found, None otherwise.
fn find_tts_model_name(variant: &str) -> Option<String> {
    fn has_qwen3_tts_weights(path: &std::path::Path) -> bool {
        path.join("model.safetensors").is_file()
            || path.join("model.safetensors.index.json").is_file()
    }

    let home = dirs::home_dir()?;
    for subdir in &[".OminiX/models", ".ominix/models"] {
        let dir = home.join(subdir);
        if let Ok(entries) = std::fs::read_dir(&dir) {
            let mut candidates = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().to_lowercase();
                if path.is_dir() && name.contains("tts") && name.contains(variant) {
                    candidates.push(path);
                }
            }

            candidates.sort_by_key(|path| {
                let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                (
                    !has_qwen3_tts_weights(path),
                    !name.to_lowercase().contains("8bit"),
                    name.len(),
                )
            });

            if let Some(path) = candidates.into_iter().next() {
                return path.file_name().map(|s| s.to_string_lossy().to_string());
            }
        }
    }
    None
}

/// GET /v1/models/report - Model availability report
#[handler]
pub async fn models_report(res: &mut Response) {
    let report = crate::model_config::get_model_report();
    res.render(Json(report));
}

/// GET /v1/models/status - Get current model status
#[handler]
pub async fn model_status(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;

    let (response_tx, response_rx) = oneshot::channel();
    state
        .inference_tx
        .send(InferenceRequest::GetModelStatus { response_tx })
        .await
        .map_err(|_| StatusError::internal_server_error())?;

    let mut status: ModelStatus = response_rx
        .await
        .map_err(|_| StatusError::internal_server_error())?;

    // Augment with Ascend backend status
    if let Some(ref cfg) = state.ascend_config {
        status.ascend = Some(crate::inference::AscendStatus {
            llm: cfg.has_llm(),
            vlm: cfg.has_vlm(),
            asr: cfg.has_asr(),
            tts: cfg.has_tts(),
            outetts: cfg.has_outetts(),
            image: cfg.has_diffusion(),
        });
    }

    let sglang_cuda = match &state.sglang_router {
        Some(router) => serde_json::to_value(router.status().await).unwrap_or_default(),
        None => serde_json::json!({
            "configured": false,
            "models": [],
            "shim_reachable": false,
            "model_ready": false
        }),
    };

    let ascend_vllm = match &state.ascend_cluster {
        Some(cluster) => cluster.readiness_summary().await.1,
        None => serde_json::json!({"configured": false}),
    };

    res.render(Json(serde_json::json!({
        "status": "success",
        "models": status,
        "ascend_vllm": ascend_vllm,
        "sglang_cuda": sglang_cuda
    })));
    Ok(())
}

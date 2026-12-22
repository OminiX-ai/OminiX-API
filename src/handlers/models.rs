use std::time::Duration;

use salvo::prelude::*;
use tokio::sync::oneshot;
use tokio::time::timeout;

use crate::error::render_error;
use crate::inference::InferenceRequest;

use super::helpers::get_state;

/// Timeout for model loading
const MODEL_LOAD_TIMEOUT: Duration = Duration::from_secs(300); // 5 minutes

/// POST /v1/models/load - Load a model dynamically
///
/// Request body:
/// - model: Model ID or path (required)
/// - model_type: "llm", "asr", "tts", or "image" (default: "llm")
#[handler]
pub async fn load_model(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;

    #[derive(serde::Deserialize)]
    struct LoadModelRequest {
        #[serde(alias = "model_id")]
        model: String,
        #[serde(default = "default_model_type")]
        model_type: String,
        #[serde(default)]
        node_id: Option<String>,
    }

    fn default_model_type() -> String {
        "llm".to_string()
    }

    let request: LoadModelRequest = req.parse_json().await.map_err(|e| {
        tracing::error!("Failed to parse request: {}", e);
        StatusError::bad_request()
    })?;

    let model_type = request.model_type.as_str();
    tracing::info!("Loading model: {} (type: {})", request.model, model_type);

    // Validate model paths to prevent directory traversal
    if !crate::utils::is_safe_path(&request.model) {
        render_error(
            res,
            salvo::http::StatusCode::BAD_REQUEST,
            "Model path contains invalid directory traversal",
            "invalid_request_error",
        );
        return Ok(());
    }

    // Gatekeeper: check if this model is allowed by server config
    if !state.server_config.is_model_allowed(model_type, &request.model) {
        render_error(
            res,
            salvo::http::StatusCode::FORBIDDEN,
            &format!(
                "Model '{}' is not allowed for category '{}' by server configuration",
                request.model, model_type
            ),
            "forbidden",
        );
        return Ok(());
    }

    // An exact public alias has one backend. Do not let dynamic loading create
    // a hidden local model that chat routing will continue to send remotely.
    if model_type == "llm"
        && state
            .sglang_router
            .as_ref()
            .is_some_and(|router| router.routes_model(&request.model))
    {
        render_error(
            res,
            salvo::http::StatusCode::CONFLICT,
            "This model id is reserved for an OminiX-SGLang CUDA route",
            "model_route_conflict",
        );
        return Ok(());
    }

    // Single-Flight on-demand cluster model loading when claimed by ClusterScheduler.
    if let Some(cluster) = state.cluster.as_ref() {
        if cluster.routes_model(&request.model).await {
            match cluster
                .load_model_single_flight(&request.model, request.node_id.as_deref())
                .await
            {
                Ok(report) => {
                    res.render(Json(report));
                }
                Err(err) => {
                    let sc = salvo::http::StatusCode::from_u16(err.http_status())
                        .unwrap_or(salvo::http::StatusCode::SERVICE_UNAVAILABLE);
                    render_error(res, sc, &err.to_string(), err.error_code());
                }
            }
            return Ok(());
        }
    }

    let inference_request = match model_type {
        "llm" => {
            let (response_tx, response_rx) = oneshot::channel();
            state
                .inference_tx
                .send(InferenceRequest::LoadLlmModel {
                    model_id: request.model.clone(),
                    response_tx,
                })
                .await
                .map_err(|_| StatusError::internal_server_error())?;
            response_rx
        }
        "asr" => {
            let (response_tx, response_rx) = oneshot::channel();
            state
                .inference_tx
                .send(InferenceRequest::LoadAsrModel {
                    model_dir: request.model.clone(),
                    response_tx,
                })
                .await
                .map_err(|_| StatusError::internal_server_error())?;
            response_rx
        }
        "tts" => {
            // Route Qwen3-TTS model IDs to the Qwen3-TTS engine.
            // GPT-SoVITS uses ref audio paths; Qwen3-TTS uses model IDs.
            let lower = request.model.to_lowercase();
            if lower.contains("qwen3-tts") || lower.contains("qwen3_tts") {
                let (response_tx, response_rx) = oneshot::channel();
                state
                    .inference_tx
                    .send(InferenceRequest::LoadQwen3TtsModel {
                        model_dir: request.model.clone(),
                        response_tx,
                    })
                    .await
                    .map_err(|_| StatusError::internal_server_error())?;
                response_rx
            } else {
                let (response_tx, response_rx) = oneshot::channel();
                state
                    .inference_tx
                    .send(InferenceRequest::LoadTtsModel {
                        ref_audio: request.model.clone(),
                        response_tx,
                    })
                    .await
                    .map_err(|_| StatusError::internal_server_error())?;
                response_rx
            }
        }
        "image" => {
            let (response_tx, response_rx) = oneshot::channel();
            state
                .inference_tx
                .send(InferenceRequest::LoadImageModel {
                    model_id: request.model.clone(),
                    response_tx,
                })
                .await
                .map_err(|_| StatusError::internal_server_error())?;
            response_rx
        }
        "vlm" => {
            let (response_tx, response_rx) = oneshot::channel();
            state
                .inference_tx
                .send(InferenceRequest::LoadVlmModel {
                    model_id: request.model.clone(),
                    response_tx,
                })
                .await
                .map_err(|_| StatusError::internal_server_error())?;
            response_rx
        }
        "qwen3_tts" => {
            let (response_tx, response_rx) = oneshot::channel();
            state
                .inference_tx
                .send(InferenceRequest::LoadQwen3TtsModel {
                    model_dir: request.model.clone(),
                    response_tx,
                })
                .await
                .map_err(|_| StatusError::internal_server_error())?;
            response_rx
        }
        _ => {
            render_error(
                res,
                salvo::http::StatusCode::BAD_REQUEST,
                &format!(
                    "Unknown model_type: {}. Use: llm, asr, tts, qwen3_tts, image, or vlm",
                    model_type
                ),
                "invalid_request_error",
            );
            return Ok(());
        }
    };

    let result = timeout(MODEL_LOAD_TIMEOUT, inference_request)
        .await
        .map_err(|_| {
            tracing::error!("Model loading timed out after {:?}", MODEL_LOAD_TIMEOUT);
            StatusError::gateway_timeout()
        })?
        .map_err(|_| StatusError::internal_server_error())?;

    match result {
        Ok(loaded_model) => {
            res.render(Json(serde_json::json!({
                "status": "success",
                "model": loaded_model,
                "model_type": model_type
            })));
        }
        Err(e) => {
            render_error(
                res,
                salvo::http::StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            );
        }
    }

    Ok(())
}

/// POST /v1/models/unload - Unload a model to free memory
///
/// Request body:
/// - model_type: "llm", "asr", "tts", "image", or "all"
#[handler]
pub async fn unload_model(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;

    #[derive(serde::Deserialize)]
    struct UnloadModelRequest {
        #[serde(default)]
        model_type: String,
        #[serde(default, alias = "model_id")]
        model: Option<String>,
        #[serde(default)]
        node_id: Option<String>,
        #[serde(default)]
        force: bool,
    }

    let request: UnloadModelRequest = req.parse_json().await.map_err(|e| {
        tracing::error!("Failed to parse request: {}", e);
        StatusError::bad_request()
    })?;

    // Cluster-managed model unload when `model` / `model_id` matches a cluster policy.
    if let (Some(cluster), Some(ref model_id)) = (state.cluster.as_ref(), &request.model) {
        if cluster.routes_model(model_id).await {
            match cluster
                .unload_model_on_demand(model_id, request.node_id.as_deref(), request.force)
                .await
            {
                Ok(report) => res.render(Json(report)),
                Err((code, msg)) => {
                    let sc = salvo::http::StatusCode::from_u16(code)
                        .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
                    render_error(res, sc, &msg, "cluster_unload_error");
                }
            }
            return Ok(());
        }
    }

    tracing::info!("Unloading model type: {}", request.model_type);

    let (response_tx, response_rx) = oneshot::channel();
    state
        .inference_tx
        .send(InferenceRequest::UnloadModel {
            model_type: request.model_type.clone(),
            response_tx,
        })
        .await
        .map_err(|_| StatusError::internal_server_error())?;

    let result = timeout(Duration::from_secs(30), response_rx)
        .await
        .map_err(|_| {
            tracing::error!("Model unloading timed out");
            StatusError::gateway_timeout()
        })?
        .map_err(|_| StatusError::internal_server_error())?;

    match result {
        Ok(message) => {
            res.render(Json(serde_json::json!({
                "status": "success",
                "message": message
            })));
        }
        Err(e) => {
            render_error(
                res,
                salvo::http::StatusCode::BAD_REQUEST,
                &e.to_string(),
                "invalid_request_error",
            );
        }
    }

    Ok(())
}

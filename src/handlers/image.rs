use std::sync::OnceLock;
use std::time::Duration;

use salvo::prelude::*;

use crate::engines::ascend;
use crate::error::render_error;
use crate::inference::InferenceRequest;
use crate::types::ImageGenerationRequest;

use super::helpers::{get_state, send_and_wait};

/// Timeout for image generation (can be slow depending on model)
const IMAGE_TIMEOUT: Duration = Duration::from_secs(600); // 10 minutes

/// Shared HTTP client for proxying to external `qwen-image21-daemon`
fn qwen_image21_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .expect("failed to build reqwest client for qwen-image21 upstream")
    })
}

/// Shared short-timeout HTTP client for probing `qwen-image21-daemon` `/health`
fn qwen_image21_health_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_millis(1500))
            .build()
            .expect("failed to build reqwest health client for qwen-image21")
    })
}

/// Return configured `QWEN_IMAGE21_UPSTREAM_URL` (trimmed, no trailing slash), if set.
pub fn qwen_image21_upstream_url() -> Option<String> {
    std::env::var("QWEN_IMAGE21_UPSTREAM_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

/// Probe `qwen-image21-daemon` `/health`. Returns `Some((ready, world))` if reachable.
pub async fn probe_qwen_image21_health(base_url: &str) -> Option<(bool, usize)> {
    let url = format!("{base_url}/health");
    let resp = qwen_image21_health_client().get(&url).send().await.ok()?;
    let val: serde_json::Value = resp.json().await.ok()?;
    let ready = val.get("ready").and_then(|v| v.as_bool()).unwrap_or(false);
    let world = val.get("world").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
    Some((ready, world))
}

fn should_route_to_qwen_image21(model: Option<&str>, has_local_image_model: bool) -> bool {
    match model.map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref m) if !m.is_empty() => {
            m.starts_with("qwen-image-2.1")
                || m.starts_with("qwen-image21")
                || m.starts_with("qwen_image_2.1")
                || m.starts_with("qwen_image21")
        }
        _ => !has_local_image_model,
    }
}

fn prepare_qwen_image21_payload(mut val: serde_json::Value) -> serde_json::Value {
    if let Some(obj) = val.as_object_mut() {
        let missing_size = match obj.get("size") {
            None => true,
            Some(serde_json::Value::Null) => true,
            Some(serde_json::Value::String(s)) => s.trim().is_empty(),
            _ => false,
        };
        if missing_size {
            obj.insert("size".to_string(), serde_json::json!("1024x1024"));
        }
    }
    val
}

/// POST /v1/images/generations (and POST /images/generations) - Image generation
#[handler]
pub async fn images_generations(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;

    // Use larger body size limit for image uploads (10MB for img2img)
    let raw = req
        .payload_with_max_size(10 * 1024 * 1024)
        .await
        .map_err(|e| {
            tracing::error!("Failed to read image request body: {}", e);
            StatusError::bad_request()
        })?;

    if let Some(base_url) = qwen_image21_upstream_url() {
        let val: serde_json::Value = serde_json::from_slice(raw).map_err(|e| {
            tracing::error!("Failed to parse image request JSON: {}", e);
            StatusError::bad_request()
        })?;
        let req_model = val.get("model").and_then(|v| v.as_str());
        let has_local_image = std::env::var("IMAGE_MODEL")
            .ok()
            .is_some_and(|s| !s.trim().is_empty());

        if should_route_to_qwen_image21(req_model, has_local_image) {
            let payload = prepare_qwen_image21_payload(val);
            let url = format!("{base_url}/v1/images/generations");
            match qwen_image21_client().post(&url).json(&payload).send().await {
                Ok(up_resp) => {
                    let status = salvo::http::StatusCode::from_u16(up_resp.status().as_u16())
                        .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
                    match up_resp.text().await {
                        Ok(body) => {
                            res.status_code(status);
                            res.render(salvo::writing::Text::Json(body));
                            return Ok(());
                        }
                        Err(e) => {
                            tracing::error!("Failed reading qwen-image21 upstream body: {}", e);
                            render_error(
                                res,
                                salvo::http::StatusCode::BAD_GATEWAY,
                                &format!("Failed reading qwen-image21 upstream response: {e}"),
                                "upstream_error",
                            );
                            return Ok(());
                        }
                    }
                }
                Err(e) => {
                    tracing::error!("Failed contacting qwen-image21 upstream {}: {}", url, e);
                    render_error(
                        res,
                        salvo::http::StatusCode::SERVICE_UNAVAILABLE,
                        &format!("qwen-image21 upstream unavailable: {e}"),
                        "upstream_unavailable",
                    );
                    return Ok(());
                }
            }
        }
    }

    let request: ImageGenerationRequest = serde_json::from_slice(raw).map_err(|e| {
        tracing::error!("Failed to parse request: {}", e);
        StatusError::bad_request()
    })?;

    let response = send_and_wait(
        &state.inference_tx,
        |tx| InferenceRequest::Image { request, response_tx: tx },
        IMAGE_TIMEOUT,
    )
    .await?;

    res.render(Json(response));
    Ok(())
}

/// POST /v1/images/generations/ascend — Image generation on Ascend NPU
///
/// Routes directly to the Ascend backend (ominix-diffusion-cli).
#[handler]
pub async fn images_generations_ascend(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;

    let ascend_cfg = state.ascend_config.as_ref().ok_or_else(|| {
        tracing::error!("Ascend backend not configured");
        StatusError::internal_server_error()
    })?;

    if !ascend_cfg.has_diffusion() {
        render_error(
            res,
            salvo::http::StatusCode::SERVICE_UNAVAILABLE,
            "Ascend diffusion not available",
            "unavailable",
        );
        return Ok(());
    }

    let request: ImageGenerationRequest = req
        .parse_json_with_max_size(10 * 1024 * 1024)
        .await
        .map_err(|e| {
            tracing::error!("Failed to parse request: {}", e);
            StatusError::bad_request()
        })?;

    let cfg = ascend_cfg.clone();
    let response = tokio::task::spawn_blocking(move || {
        let engine = ascend::AscendImageEngine::new((*cfg).clone())?;
        engine.generate(&request)
    })
    .await
    .map_err(|e| {
        tracing::error!("Ascend image task failed: {}", e);
        StatusError::internal_server_error()
    })?
    .map_err(|e| {
        tracing::error!("Ascend image error: {}", e);
        StatusError::internal_server_error()
    })?;

    res.render(Json(response));
    Ok(())
}

/// POST /v1/models/quantize - Quantize a FLUX model's transformer weights to 8-bit
///
/// Request body: { "model_id": "flux" } or any model ID containing "flux"
///
/// This is a one-time operation. Loads the bf16 transformer, quantizes to INT8,
/// and saves alongside the original weights as `transformer/quantized_8bit.safetensors`.
/// Requires enough RAM to hold the full bf16 model (~30GB peak).
#[handler]
pub async fn quantize_model(req: &mut Request, res: &mut Response) {
    #[derive(serde::Deserialize)]
    struct QuantizeRequest {
        model_id: String,
    }

    let request: QuantizeRequest = match req.parse_json::<QuantizeRequest>().await {
        Ok(r) => r,
        Err(e) => {
            render_error(
                res,
                salvo::http::StatusCode::BAD_REQUEST,
                &format!("Invalid request: {}", e),
                "invalid_request_error",
            );
            return;
        }
    };

    let model_id = request.model_id.clone();
    tracing::info!("Quantizing FLUX model: {}", model_id);

    #[cfg(not(feature = "mlx"))]
    {
        let _ = model_id;
        render_error(
            res,
            salvo::http::StatusCode::NOT_IMPLEMENTED,
            "FLUX MLX quantization requires the `mlx` feature (Apple Silicon only)",
            "unsupported_feature",
        );
        return;
    }

    // Run quantization in a blocking thread (it's CPU/memory intensive)
    #[cfg(feature = "mlx")]
    let result = tokio::task::spawn_blocking(move || -> eyre::Result<String> {
        use flux_klein_mlx::quantize_and_save_flux_klein;

        // Find the model directory using known aliases + the original model_id
        let model_type = crate::engines::image::ImageModelType::from_model_id(&model_id);
        let config_ids: Vec<&str> = model_type.config_aliases()
            .iter()
            .copied()
            .chain(std::iter::once(model_id.as_str()))
            .collect();
        let model_dir = 'lookup: {
            for config_id in &config_ids {
                match crate::model_config::check_model(
                    config_id,
                    crate::model_config::ModelCategory::Image,
                ) {
                    crate::model_config::ModelAvailability::Ready { local_path, .. } => {
                        let path =
                            local_path.ok_or_else(|| eyre::eyre!("Model path not available"))?;
                        break 'lookup crate::utils::resolve_hf_snapshot(&path)?;
                    }
                    crate::model_config::ModelAvailability::NotInConfig => continue,
                    _ => continue,
                }
            }
            // Try hub cache
            if let Some(hub_path) = crate::utils::resolve_from_hub_cache(&model_id) {
                hub_path
            } else {
                return Err(eyre::eyre!("Model '{}' not found", model_id));
            }
        };

        let transformer_path = model_dir.join("transformer/diffusion_pytorch_model.safetensors");
        let transformer_path = if transformer_path.exists() {
            transformer_path
        } else {
            model_dir.join("flux.safetensors")
        };
        if !transformer_path.exists() {
            return Err(eyre::eyre!(
                "Transformer weights not found at {:?}",
                transformer_path
            ));
        }

        let output_path = model_dir.join("transformer/quantized_8bit.safetensors");
        quantize_and_save_flux_klein(&transformer_path, &output_path, 64, 8)
            .map_err(|e| eyre::eyre!("Quantization failed: {}", e))?;

        Ok(format!("Quantized weights saved to {:?}", output_path))
    })
    .await;

    #[cfg(feature = "mlx")]
    match result {
        Ok(Ok(msg)) => {
            res.render(Json(serde_json::json!({ "status": "success", "message": msg })));
        }
        Ok(Err(e)) => {
            render_error(
                res,
                salvo::http::StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "quantization_error",
            );
        }
        Err(e) => {
            render_error(
                res,
                salvo::http::StatusCode::INTERNAL_SERVER_ERROR,
                &format!("Task failed: {}", e),
                "internal_error",
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_qwen_image21_aliases_and_fallback() {
        assert!(should_route_to_qwen_image21(Some("qwen-image-2.1-turbo"), true));
        assert!(should_route_to_qwen_image21(Some("Qwen-Image-2.1"), true));
        assert!(should_route_to_qwen_image21(Some("qwen-image21"), true));
        assert!(!should_route_to_qwen_image21(Some("flux"), true));
        assert!(!should_route_to_qwen_image21(None, true));
        assert!(should_route_to_qwen_image21(None, false));
    }

    #[test]
    fn defaults_size_to_1024_only_when_missing() {
        let missing = prepare_qwen_image21_payload(serde_json::json!({"prompt": "hi"}));
        assert_eq!(missing["size"], "1024x1024");

        let explicit = prepare_qwen_image21_payload(serde_json::json!({"prompt": "hi", "size": "768x1024"}));
        assert_eq!(explicit["size"], "768x1024");
    }
}

use std::sync::OnceLock;
use std::time::Duration;

use salvo::prelude::*;

use crate::error::render_error;

fn imagewam_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .expect("failed to build reqwest client for imagewam upstream")
    })
}

fn imagewam_health_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_millis(1500))
            .build()
            .expect("failed to build reqwest health client for imagewam")
    })
}

/// Return configured `IMAGEWAM_UPSTREAM_URL` (trimmed, no trailing slash), if set.
pub fn imagewam_upstream_url() -> Option<String> {
    std::env::var("IMAGEWAM_UPSTREAM_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

/// Probe `imagewam-serve` `/v1/models` with a short timeout.
pub async fn probe_imagewam_models(base_url: &str) -> Vec<serde_json::Value> {
    let url = format!("{base_url}/v1/models");
    let Ok(resp) = imagewam_health_client().get(&url).send().await else {
        return Vec::new();
    };
    let Ok(val) = resp.json::<serde_json::Value>().await else {
        return Vec::new();
    };
    val.get("data")
        .and_then(|d| d.as_array())
        .cloned()
        .unwrap_or_default()
}

async fn forward_post(req: &mut Request, res: &mut Response, path: &str) -> Result<(), StatusError> {
    let Some(base_url) = imagewam_upstream_url() else {
        render_error(
            res,
            salvo::http::StatusCode::SERVICE_UNAVAILABLE,
            "IMAGEWAM_UPSTREAM_URL is not configured on this gateway",
            "upstream_unconfigured",
        );
        return Ok(());
    };
    let raw = req
        .payload_with_max_size(16 * 1024 * 1024)
        .await
        .map_err(|e| {
            tracing::error!("Failed to read robotics request body: {}", e);
            StatusError::bad_request()
        })?;
    let val: serde_json::Value = serde_json::from_slice(raw).map_err(|e| {
        tracing::error!("Failed to parse robotics request JSON: {}", e);
        StatusError::bad_request()
    })?;
    let url = format!("{base_url}{path}");
    match imagewam_client().post(&url).json(&val).send().await {
        Ok(up_resp) => {
            let status = salvo::http::StatusCode::from_u16(up_resp.status().as_u16())
                .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
            match up_resp.text().await {
                Ok(body) => {
                    res.status_code(status);
                    res.render(salvo::writing::Text::Json(body));
                }
                Err(e) => {
                    tracing::error!("Failed reading imagewam upstream body: {}", e);
                    render_error(
                        res,
                        salvo::http::StatusCode::BAD_GATEWAY,
                        &format!("Failed reading imagewam upstream response: {e}"),
                        "upstream_error",
                    );
                }
            }
        }
        Err(e) => {
            tracing::error!("Failed contacting imagewam upstream {}: {}", url, e);
            render_error(
                res,
                salvo::http::StatusCode::SERVICE_UNAVAILABLE,
                &format!("imagewam upstream unavailable: {e}"),
                "upstream_unavailable",
            );
        }
    }
    Ok(())
}

/// POST /v1/robotics/predict_action (and POST /robotics/predict_action)
#[handler]
pub async fn predict_action(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    forward_post(req, res, "/v1/robotics/predict_action").await
}

/// POST /v1/robotics/encode_prompt (and POST /robotics/encode_prompt)
#[handler]
pub async fn encode_prompt(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    forward_post(req, res, "/v1/robotics/encode_prompt").await
}

/// Direct upstream JSON call for OASP `modality: "wam"` tasks.
pub async fn call_predict_action(
    payload: &serde_json::Value,
) -> Result<serde_json::Value, (u16, String)> {
    let Some(base_url) = imagewam_upstream_url() else {
        return Err((503, "IMAGEWAM_UPSTREAM_URL is not configured on this gateway".to_string()));
    };
    let url = format!("{base_url}/v1/robotics/predict_action");
    let up_resp = imagewam_client()
        .post(&url)
        .json(payload)
        .send()
        .await
        .map_err(|e| (503, format!("imagewam upstream unavailable: {e}")))?;
    let code = up_resp.status().as_u16();
    let text = up_resp
        .text()
        .await
        .map_err(|e| (502, format!("failed reading imagewam upstream response: {e}")))?;
    let val: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|_| serde_json::json!({ "error": text }));
    if !(200..300).contains(&code) {
        let msg = val
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or(&text)
            .to_string();
        return Err((code, msg));
    }
    Ok(val)
}

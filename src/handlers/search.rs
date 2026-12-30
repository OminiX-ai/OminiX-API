use std::sync::{Arc, OnceLock};
use std::time::Duration;

use salvo::http::StatusCode;
use salvo::prelude::*;
use serde_json::{json, Value};

use crate::error::render_error;
use crate::handlers::oasp::types::{
    apply_schedule_headers, resolve_http_schedule, PriorityGate, ResolvedSchedule,
};

fn search_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .expect("failed to build reqwest client for search upstreams")
    })
}

fn search_health_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_millis(1500))
            .build()
            .expect("failed to build reqwest health client for search upstreams")
    })
}

/// Priority-ordered concurrency gate for SearXNG (matches gunicorn 2w x 8t = 16).
fn searxng_priority_gate() -> &'static Arc<PriorityGate> {
    static GATE: OnceLock<Arc<PriorityGate>> = OnceLock::new();
    GATE.get_or_init(|| PriorityGate::new(16))
}

/// Priority-ordered concurrency gate for Agent-Reach (matches FastAPI max_concurrency = 8).
fn agent_reach_priority_gate() -> &'static Arc<PriorityGate> {
    static GATE: OnceLock<Arc<PriorityGate>> = OnceLock::new();
    GATE.get_or_init(|| PriorityGate::new(8))
}

/// Return configured `SEARXNG_UPSTREAM_URL` (trimmed, no trailing slash), if set.
pub fn searxng_upstream_url() -> Option<String> {
    std::env::var("SEARXNG_UPSTREAM_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

/// Return configured `AGENT_REACH_UPSTREAM_URL` (trimmed, no trailing slash), if set.
pub fn agent_reach_upstream_url() -> Option<String> {
    std::env::var("AGENT_REACH_UPSTREAM_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

fn agent_reach_bearer_token() -> Option<String> {
    for env_var in ["AGENT_REACH_API_KEY", "OMINIX_API_KEY"] {
        if let Ok(v) = std::env::var(env_var) {
            let trimmed = v.trim().to_string();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    for file_env in [
        "AGENT_REACH_API_KEY_FILE",
        "OMINIX_API_KEY_FILE",
        "OMINIX_RESPONSES_UPSTREAM_TOKEN_FILE",
    ] {
        if let Ok(path) = std::env::var(file_env) {
            let p = path.trim();
            if !p.is_empty() {
                if let Ok(raw) = std::fs::read_to_string(p) {
                    if let Some(line) = raw.lines().next() {
                        let tok = line.trim().to_string();
                        if !tok.is_empty() {
                            return Some(tok);
                        }
                    }
                }
            }
        }
    }
    None
}

/// Probe SearXNG root with a short timeout.
pub async fn probe_searxng_health(base_url: &str) -> bool {
    let url = format!("{base_url}/");
    search_health_client()
        .get(&url)
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
}

/// Probe `agent-reach-api` `/health` with a short timeout. Returns available channels if healthy.
pub async fn probe_agent_reach_health(base_url: &str) -> Option<Vec<String>> {
    let url = format!("{base_url}/health");
    let resp = search_health_client().get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: Value = resp.json().await.ok()?;
    if val.get("status").and_then(Value::as_str) != Some("ok") {
        return None;
    }
    let channels = val
        .get("channels")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Some(channels)
}

/// Priority-scheduled SearXNG JSON search query, shared by HTTP `/v1/search` and OASP `modality: "search"`.
/// Returns `(response_json, queue_wait_ms)`.
pub async fn call_searxng_search_scheduled(
    params: &Value,
    sched: &ResolvedSchedule,
) -> Result<(Value, u64), (u16, String)> {
    let Some(base_url) = searxng_upstream_url() else {
        return Err((
            503,
            "SEARXNG_UPSTREAM_URL is not configured on this gateway".to_string(),
        ));
    };
    let query = params
        .get("q")
        .or_else(|| params.get("query"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (400, "field 'q' (or 'query') is required".to_string()))?;

    let mut pairs: Vec<(String, String)> = vec![
        ("q".to_string(), query.to_string()),
        ("format".to_string(), "json".to_string()),
    ];
    for key in [
        "categories",
        "language",
        "pageno",
        "time_range",
        "safesearch",
        "engines",
    ] {
        if let Some(v) = params.get(key) {
            let s = match v {
                Value::String(s) => s.trim().to_string(),
                Value::Number(n) => n.to_string(),
                _ => String::new(),
            };
            if !s.is_empty() {
                pairs.push((key.to_string(), s));
            }
        }
    }

    let limit = params
        .get("limit")
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
        })
        .map(|n| n as usize);

    let (_permit, queue_wait_ms) = searxng_priority_gate().acquire(sched.priority).await;

    let url = format!("{base_url}/search");
    let up_resp = search_client()
        .get(&url)
        .query(&pairs)
        .send()
        .await
        .map_err(|e| (503, format!("SearXNG upstream unavailable: {e}")))?;

    let code = up_resp.status().as_u16();
    let text = up_resp
        .text()
        .await
        .map_err(|e| (502, format!("failed reading SearXNG response: {e}")))?;
    let mut val: Value =
        serde_json::from_str(&text).unwrap_or_else(|_| json!({ "error": text }));
    if !(200..300).contains(&code) {
        let msg = val
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or(&text)
            .to_string();
        return Err((code, msg));
    }
    if let Some(max_n) = limit {
        if let Some(results) = val.get_mut("results").and_then(Value::as_array_mut) {
            if max_n > 0 && results.len() > max_n {
                results.truncate(max_n);
            }
        }
    }
    Ok((val, queue_wait_ms))
}

/// Priority-scheduled operation forwarded to `agent-reach-api`, shared by HTTP `/v1/agent-reach/*`
/// and OASP `modality: "agent_search"`. Returns `(response_json, queue_wait_ms)`.
pub async fn call_agent_reach_scheduled(
    op: &str,
    payload: Option<&Value>,
    sched: &ResolvedSchedule,
) -> Result<(Value, u64), (u16, String)> {
    let Some(base_url) = agent_reach_upstream_url() else {
        return Err((
            503,
            "AGENT_REACH_UPSTREAM_URL is not configured on this gateway".to_string(),
        ));
    };
    let (is_post, path) = match op {
        "channels" => (false, "/v1/channels"),
        "doctor" => (false, "/v1/doctor"),
        "search" => (true, "/v1/search"),
        "read" => (true, "/v1/read"),
        "action" => (true, "/v1/action"),
        other => {
            return Err((
                400,
                format!(
                    "unsupported agent-reach operation '{other}' (expected: search, read, action, channels, doctor)"
                ),
            ));
        }
    };

    let (_permit, queue_wait_ms) = agent_reach_priority_gate().acquire(sched.priority).await;

    let url = format!("{base_url}{path}");
    let mut req_builder = if is_post {
        let mut body = payload.cloned().unwrap_or_else(|| json!({}));
        if let Some(obj) = body.as_object_mut() {
            obj.remove("schedule");
            obj.remove("x_ominix_schedule");
        }
        search_client().post(&url).json(&body)
    } else {
        search_client().get(&url)
    };
    if let Some(tok) = agent_reach_bearer_token() {
        req_builder = req_builder.bearer_auth(tok);
    }

    let up_resp = req_builder
        .send()
        .await
        .map_err(|e| (503, format!("agent-reach upstream unavailable: {e}")))?;
    let code = up_resp.status().as_u16();
    let text = up_resp
        .text()
        .await
        .map_err(|e| (502, format!("failed reading agent-reach response: {e}")))?;
    let val: Value =
        serde_json::from_str(&text).unwrap_or_else(|_| json!({ "error": text }));
    if !(200..300).contains(&code) {
        let msg = val
            .get("detail")
            .and_then(Value::as_str)
            .or_else(|| val.pointer("/error/message").and_then(Value::as_str))
            .or_else(|| val.get("error").and_then(Value::as_str))
            .unwrap_or(&text)
            .to_string();
        return Err((code, msg));
    }
    Ok((val, queue_wait_ms))
}

fn render_scheduled_proxy_result(
    res: &mut Response,
    sched: &ResolvedSchedule,
    result: Result<(Value, u64), (u16, String)>,
    err_type: &str,
) {
    match result {
        Ok((val, queue_wait_ms)) => {
            apply_schedule_headers(res, sched, queue_wait_ms, None);
            res.render(Json(val));
        }
        Err((code, msg)) => {
            apply_schedule_headers(res, sched, 0, None);
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
            render_error(res, status, &msg, err_type);
        }
    }
}

/// GET/POST /v1/search (and /search, /v1/search/searxng) — SearXNG metasearch
#[handler]
pub async fn searxng_search(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    let params = if req.method() == salvo::http::Method::GET {
        let mut map = serde_json::Map::new();
        for key in [
            "q",
            "query",
            "categories",
            "language",
            "pageno",
            "time_range",
            "safesearch",
            "engines",
            "limit",
        ] {
            if let Some(v) = req.query::<String>(key) {
                map.insert(key.to_string(), json!(v));
            }
        }
        Value::Object(map)
    } else {
        let raw = req
            .payload_with_max_size(1024 * 1024)
            .await
            .map_err(|_| StatusError::bad_request())?;
        serde_json::from_slice(raw).map_err(|_| StatusError::bad_request())?
    };
    let sched = resolve_http_schedule(req, Some(&params), "search");
    render_scheduled_proxy_result(
        res,
        &sched,
        call_searxng_search_scheduled(&params, &sched).await,
        "search_error",
    );
    Ok(())
}

async fn forward_agent_reach_post(
    req: &mut Request,
    res: &mut Response,
    op: &str,
) -> Result<(), StatusError> {
    let raw = req
        .payload_with_max_size(4 * 1024 * 1024)
        .await
        .map_err(|_| StatusError::bad_request())?;
    let payload: Value = serde_json::from_slice(raw).map_err(|_| StatusError::bad_request())?;
    let sched = resolve_http_schedule(req, Some(&payload), "agent_search");
    render_scheduled_proxy_result(
        res,
        &sched,
        call_agent_reach_scheduled(op, Some(&payload), &sched).await,
        "agent_reach_error",
    );
    Ok(())
}

/// GET /v1/agent-reach/channels (and /agent-reach/channels)
#[handler]
pub async fn agent_reach_channels(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    let sched = resolve_http_schedule(req, None, "agent_search");
    render_scheduled_proxy_result(
        res,
        &sched,
        call_agent_reach_scheduled("channels", None, &sched).await,
        "agent_reach_error",
    );
    Ok(())
}

/// GET /v1/agent-reach/doctor (and /agent-reach/doctor)
#[handler]
pub async fn agent_reach_doctor(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    let sched = resolve_http_schedule(req, None, "agent_search");
    render_scheduled_proxy_result(
        res,
        &sched,
        call_agent_reach_scheduled("doctor", None, &sched).await,
        "agent_reach_error",
    );
    Ok(())
}

/// POST /v1/agent-reach/search (and /agent-reach/search, /v1/agent-search, /agent-search)
#[handler]
pub async fn agent_reach_search(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    forward_agent_reach_post(req, res, "search").await
}

/// POST /v1/agent-reach/read (and /agent-reach/read)
#[handler]
pub async fn agent_reach_read(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    forward_agent_reach_post(req, res, "read").await
}

/// POST /v1/agent-reach/action (and /agent-reach/action)
#[handler]
pub async fn agent_reach_action(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    forward_agent_reach_post(req, res, "action").await
}

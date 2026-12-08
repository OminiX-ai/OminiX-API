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
    let mut seen_ids = std::collections::HashSet::<String>::new();
    let mut upstream_machine: Option<serde_json::Value> = None;
    let mut backends_meta = serde_json::Map::new();

    if let Some(cluster) = &state.ascend_cluster {
        let (ascend_models, machine) = cluster.models_and_machine().await;
        for m in &ascend_models {
            if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                seen_ids.insert(id.to_string());
            }
        }
        data.extend(ascend_models);
        let key = machine
            .get("backend")
            .and_then(|v| v.as_str())
            .unwrap_or(cluster.backend_str())
            .to_string();
        backends_meta.insert(key, machine.clone());
        upstream_machine = Some(machine);
    }

    // ADR 0005 cluster-managed models (both resident/loaded and cold/load-on-demand).
    if let Some(cluster) = &state.cluster {
        let env_max_model_len = std::env::var("OMINIX_MAX_MODEL_LEN")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&n| n > 0);
        let env_max_output_tokens = std::env::var("OMINIX_MAX_OUTPUT_TOKENS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&n| n > 0);
        for adv in cluster.model_advertisements().await {
            seen_ids.insert(adv.model_id.clone());
            let mut obj = serde_json::json!({
                "id": adv.model_id,
                "name": adv.model_id,
                "object": "model",
                "created": now,
                "owned_by": if adv.local_in_process { "local" } else { "ominix-cluster" },
                "type": adv.modality,
                "state": adv.state,
                "replicas": adv.replicas,
                "max_replicas": adv.max_replicas,
                "pinned": adv.pinned,
                "est_wired_gb": adv.est_wired_gb,
                "tp_size": adv.tp_size,
                "endpoints": adv.endpoints,
            });
            if adv.modality == "llm" || adv.modality == "vlm" {
                let input_mods = if adv.modality == "vlm" {
                    serde_json::json!(["text", "image"])
                } else {
                    serde_json::json!(["text"])
                };
                obj["input_modalities"] = input_mods;
                obj["output_modalities"] = serde_json::json!(["text"]);
                let mlen = adv.max_model_len.or(env_max_model_len);
                if let Some(mlen) = mlen {
                    obj["context_window"] = serde_json::json!(mlen);
                    obj["max_model_len"] = serde_json::json!(mlen);
                    obj["context_length"] = serde_json::json!(mlen);
                }
                if let Some(mout) = adv.max_output_tokens.or(env_max_output_tokens).or(mlen) {
                    obj["max_output_tokens"] = serde_json::json!(mout);
                }
            }
            data.push(obj);
        }
    }

    if let Some(upstream) = &state.responses_upstream {
        if let Some(val) = upstream.get_models().await {
            if let Some(m) = val.get("machine").cloned() {
                backends_meta.insert("ominix-ds4f-mlx".to_string(), m.clone());
                if upstream_machine.is_none() {
                    upstream_machine = Some(m);
                }
            }
            let upstream_model_dir = std::env::var("OMINIX_UPSTREAM_MODEL_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(|s| std::path::PathBuf::from(crate::utils::expand_tilde(s.trim())));
            let fallback_max_model_len = std::env::var("OMINIX_MAX_MODEL_LEN")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&n| n > 0)
                .or_else(|| {
                    upstream_model_dir
                        .as_deref()
                        .and_then(crate::utils::read_context_length_from_dir)
                });
            let fallback_max_output_tokens = std::env::var("OMINIX_MAX_OUTPUT_TOKENS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&n| n > 0)
                .or_else(|| {
                    upstream_model_dir
                        .as_deref()
                        .and_then(crate::utils::read_max_output_tokens_from_dir)
                });
            if let Some(items) = val.get("data").and_then(|v| v.as_array()) {
                for item in items {
                    if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                        if !upstream.routes_model(id) || seen_ids.contains(id) {
                            continue;
                        }
                        if let Some(cluster) = &state.cluster {
                            if !cluster.is_local_model_allowed(id).await {
                                continue;
                            }
                        }
                        seen_ids.insert(id.to_string());
                    }
                    let mut obj = item.clone();
                    if let Some(map) = obj.as_object_mut() {
                        map.entry("backend")
                            .or_insert_with(|| serde_json::json!("ominix-ds4f-mlx"));
                        map.entry("state")
                            .or_insert_with(|| serde_json::json!("loaded"));
                        map.entry("endpoints").or_insert_with(|| {
                            serde_json::json!([
                                "/v1/chat/completions",
                                "/v1/responses",
                                "/v1/oasp/ws"
                            ])
                        });
                    }
                    enrich_upstream_model_entry(
                        &mut obj,
                        fallback_max_model_len,
                        fallback_max_output_tokens,
                    );
                    data.push(obj);
                }
            }
        }
    }

    if let Some(router) = &state.sglang_router {
        if router.status().await.model_ready {
            for id in router.model_ids() {
                if seen_ids.contains(&id) {
                    continue;
                }
                if let Some(cluster) = &state.cluster {
                    if !cluster.is_local_model_allowed(&id).await {
                        continue;
                    }
                }
                seen_ids.insert(id.clone());
                data.push(serde_json::json!({
                    "id": id, "object": "model", "created": now,
                    "owned_by": "ominix-sglang", "type": "llm",
                    "backend": "cuda-worker-v0",
                    "endpoints": ["/v1/chat/completions"]
                }));
            }
        }
    }

    let allow_local = |id: &str| {
        let cluster = state.cluster.clone();
        let id = id.to_string();
        async move {
            match cluster {
                Some(c) => c.is_local_model_allowed(&id).await,
                None => true,
            }
        }
    };

    if let Some(ref id) = status.llm {
        let routed_remotely = state
            .sglang_router
            .as_ref()
            .is_some_and(|router| router.routes_model(id));
        if !routed_remotely && !seen_ids.contains(id) && allow_local(id).await {
            seen_ids.insert(id.clone());
            let mut entry = serde_json::json!({
                "id": id,
                "name": id,
                "object": "model",
                "created": now,
                "owned_by": "local",
                "type": "llm",
                "input_modalities": ["text"],
                "output_modalities": ["text"],
                "endpoints": ["/v1/chat/completions"]
            });
            if let Some(ctx) = status.llm_context_length {
                if let Some(map) = entry.as_object_mut() {
                    map.insert("context_window".into(), serde_json::json!(ctx));
                    map.insert("max_model_len".into(), serde_json::json!(ctx));
                    map.insert("context_length".into(), serde_json::json!(ctx));
                }
            }
            data.push(entry);
        }
    }
    if let Some(ref id) = status.asr {
        if !seen_ids.contains(id) && allow_local(id).await {
            seen_ids.insert(id.clone());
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
    }
    if let Some(ref id) = status.tts {
        if !seen_ids.contains(id) && allow_local(id).await {
            seen_ids.insert(id.clone());
            data.push(serde_json::json!({
                "id": id, "object": "model", "created": now,
                "owned_by": "local", "type": "tts",
                "endpoints": ["/v1/audio/tts/sovits"]
            }));
        }
    }
    // TTS pool models (Qwen3-TTS): scan disk for available models
    // The pool auto-loads these on demand, so report whatever is on disk.
    for (variant, endpoint) in [
        ("customvoice", "/v1/audio/tts/qwen3"),
        ("base", "/v1/audio/tts/clone"),
    ] {
        if let Some(name) = find_tts_model_name(variant) {
            if !seen_ids.contains(&name) && allow_local(&name).await {
                seen_ids.insert(name.clone());
                data.push(serde_json::json!({
                    "id": name, "object": "model", "created": now,
                    "owned_by": "local", "type": "qwen3_tts",
                    "endpoints": [endpoint]
                }));
            }
        }
    }
    if let Some(ref id) = status.image {
        if !seen_ids.contains(id) && allow_local(id).await {
            seen_ids.insert(id.clone());
            data.push(serde_json::json!({
                "id": id, "object": "model", "created": now,
                "owned_by": "local", "type": "image",
                "endpoints": ["/v1/images/generations"]
            }));
        }
    }
    if let Some(ref id) = status.vlm {
        if !seen_ids.contains(id) && allow_local(id).await {
            seen_ids.insert(id.clone());
            let mut entry = serde_json::json!({
                "id": id,
                "name": id,
                "object": "model",
                "created": now,
                "owned_by": "local",
                "type": "vlm",
                "input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "endpoints": ["/v1/vlm/completions", "/v1/chat/completions"]
            });
            if let Some(ctx) = status.vlm_context_length {
                if let Some(map) = entry.as_object_mut() {
                    map.insert("context_window".into(), serde_json::json!(ctx));
                    map.insert("max_model_len".into(), serde_json::json!(ctx));
                    map.insert("context_length".into(), serde_json::json!(ctx));
                }
            }
            data.push(entry);
        }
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

/// GET /v1/cluster/state - Live ADR 0005 cluster node, model residency, and scheduler telemetry
#[handler]
pub async fn cluster_state(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    match &state.cluster {
        Some(cluster) => {
            res.render(Json(cluster.cluster_state_json().await));
        }
        None => {
            res.render(Json(serde_json::json!({
                "enabled": false,
                "mode": "disabled",
                "nodes": [],
                "models": [],
                "message": "cluster scheduler not configured (set OMINIX_CLUSTER_CONFIG)"
            })));
        }
    }
    Ok(())
}

/// POST /v1/cluster/rebalance - Trigger ADR 0005 maintenance sweep, eviction, preload, scaling, or mode switch
#[handler]
pub async fn cluster_rebalance(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let Some(cluster) = &state.cluster else {
        crate::error::render_error(
            res,
            salvo::http::StatusCode::SERVICE_UNAVAILABLE,
            "cluster scheduler not configured (set OMINIX_CLUSTER_CONFIG)",
            "cluster_disabled",
        );
        return Ok(());
    };

    let raw = req
        .payload_with_max_size(1024 * 1024)
        .await
        .map_err(|_| StatusError::bad_request())?;
    let payload: crate::cluster::RebalanceRequest = if raw.is_empty() {
        crate::cluster::RebalanceRequest::default()
    } else {
        serde_json::from_slice(raw).map_err(|e| {
            tracing::warn!("Invalid /v1/cluster/rebalance JSON: {e}");
            StatusError::bad_request()
        })?
    };

    match cluster.rebalance(payload).await {
        Ok(report) => {
            let state_snap = cluster.cluster_state_json().await;
            res.render(Json(serde_json::json!({
                "ok": report.ok,
                "mode": report.mode,
                "action": report.action,
                "evicted_replicas": report.evicted_replicas,
                "started_replicas": report.started_replicas,
                "notes": report.notes,
                "cluster": state_snap,
            })));
        }
        Err((code, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
            crate::error::render_error(res, sc, &msg, "cluster_rebalance_error");
        }
    }
    Ok(())
}

/// POST /v1/cluster/reload - Hot-reload OMINIX_CLUSTER_CONFIG (enable/disable models live without restart)
#[handler]
pub async fn cluster_reload(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let Some(cluster) = &state.cluster else {
        crate::error::render_error(
            res,
            salvo::http::StatusCode::SERVICE_UNAVAILABLE,
            "cluster scheduler not configured (set OMINIX_CLUSTER_CONFIG)",
            "cluster_disabled",
        );
        return Ok(());
    };
    match cluster.reload_from_env().await {
        Ok(report) => {
            res.render(Json(report));
        }
        Err((code, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(code)
                .unwrap_or(salvo::http::StatusCode::BAD_REQUEST);
            crate::error::render_error(res, sc, &msg, "cluster_reload_error");
        }
    }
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

fn enrich_upstream_model_entry(
    obj: &mut serde_json::Value,
    fallback_max_model_len: Option<u64>,
    fallback_max_output_tokens: Option<u64>,
) {
    if let Some(map) = obj.as_object_mut() {
        // Official DeepSeek `GET /models` fields: id, object, owned_by, name,
        // context_window, max_output_tokens, input_modalities, output_modalities.
        if let Some(id_val) = map.get("id").cloned() {
            map.entry("name").or_insert(id_val);
        }
        let existing_ctx = map
            .get("context_window")
            .or_else(|| map.get("max_model_len"))
            .or_else(|| map.get("context_length"))
            .and_then(|v| v.as_u64())
            .filter(|&n| n > 0);
        if let Some(ctx) = existing_ctx.or(fallback_max_model_len) {
            map.entry("context_window")
                .or_insert_with(|| serde_json::json!(ctx));
            map.entry("max_model_len")
                .or_insert_with(|| serde_json::json!(ctx));
            map.entry("context_length")
                .or_insert_with(|| serde_json::json!(ctx));
        }
        if let Some(out) = fallback_max_output_tokens {
            map.entry("max_output_tokens")
                .or_insert_with(|| serde_json::json!(out));
        }
        let supports_vision = map
            .get("vision")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || map
                .get("input_modalities")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| arr.iter().any(|m| m.as_str() == Some("image")));
        map.entry("input_modalities").or_insert_with(|| {
            if supports_vision {
                serde_json::json!(["text", "image"])
            } else {
                serde_json::json!(["text"])
            }
        });
        map.entry("output_modalities")
            .or_insert_with(|| serde_json::json!(["text"]));
        map.entry("endpoints").or_insert_with(|| {
            serde_json::json!([
                "/v1/chat/completions",
                "/v1/responses",
                "/v1/files",
                "/v1/oasp/ws"
            ])
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_model_entry_does_not_fabricate_hardcoded_context_window() {
        let mut obj = serde_json::json!({ "id": "test-model", "loaded": true });
        enrich_upstream_model_entry(&mut obj, None, None);
        assert!(obj.get("context_window").is_none());
        assert!(obj.get("max_model_len").is_none());
        assert!(obj.get("context_length").is_none());
        assert!(obj.get("max_output_tokens").is_none());
        assert_eq!(obj["name"], "test-model");
        assert_eq!(obj["input_modalities"], serde_json::json!(["text"]));
        assert_eq!(obj["output_modalities"], serde_json::json!(["text"]));
    }

    #[test]
    fn upstream_model_entry_preserves_upstream_value_over_fallback() {
        let mut obj = serde_json::json!({
            "id": "deepseek",
            "vision": true,
            "max_model_len": 1_048_576,
            "max_output_tokens": 131_072
        });
        enrich_upstream_model_entry(&mut obj, Some(65_536), Some(8_192));
        assert_eq!(obj["name"], "deepseek");
        assert_eq!(obj["context_window"], 1_048_576);
        assert_eq!(obj["max_model_len"], 1_048_576);
        assert_eq!(obj["context_length"], 1_048_576);
        assert_eq!(obj["max_output_tokens"], 131_072);
        assert_eq!(obj["input_modalities"], serde_json::json!(["text", "image"]));
        assert_eq!(obj["output_modalities"], serde_json::json!(["text"]));
    }

    #[test]
    fn upstream_model_entry_uses_config_fallback_when_upstream_omits() {
        let mut obj = serde_json::json!({ "id": "legacy-dsv41", "loaded": true });
        enrich_upstream_model_entry(&mut obj, Some(1_048_576), None);
        assert_eq!(obj["context_window"], 1_048_576);
        assert_eq!(obj["max_model_len"], 1_048_576);
        assert_eq!(obj["context_length"], 1_048_576);
        assert!(obj.get("max_output_tokens").is_none());
    }
}

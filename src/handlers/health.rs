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

/// GET /readyz - Readiness check for configured external inference routes (SGLang + KdnRouter).
///
/// Process liveness remains `/health`. When no external route is configured,
/// local-only operation is immediately ready.
#[handler]
pub async fn readiness(depot: &mut Depot, res: &mut Response) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let (kdn_replicas, _) = state.kdn_router.snapshots().await;
    let kdn_healthy_count = kdn_replicas.iter().filter(|r| r.healthy && !r.draining).count();
    let mut ready = kdn_replicas.is_empty() || kdn_healthy_count > 0;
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
        "sglang_cuda": sglang_status,
        "kdn_router": {
            "replicas_total": kdn_replicas.len(),
            "replicas_healthy": kdn_healthy_count,
        }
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
    let mut data: Vec<serde_json::Value> = Vec::new();
    let mut seen_ids = std::collections::HashMap::<String, usize>::new();
    let mut upstream_machine: Option<serde_json::Value> = None;
    let mut backends_meta = serde_json::Map::new();

    if let Some(cluster) = &state.ascend_cluster {
        let (ascend_models, machine) = cluster.models_and_machine().await;
        for m in ascend_models {
            if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                seen_ids.insert(id.to_string(), data.len());
            }
            data.push(m);
        }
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
            let idx = data.len();
            seen_ids.insert(adv.model_id.clone(), idx);
            let is_vision = adv.vision || adv.modality == "vlm" || adv.modality == "ocr";
            let mut obj = serde_json::json!({
                "id": adv.model_id,
                "name": adv.model_id,
                "object": "model",
                "created": now,
                "owned_by": if adv.local_in_process { "local" } else { "ominix-cluster" },
                "type": adv.modality,
                "state": adv.state,
                "vision": is_vision,
                "replicas": adv.replicas,
                "max_replicas": adv.max_replicas,
                "pinned": adv.pinned,
                "est_wired_gb": adv.est_wired_gb,
                "tp_size": adv.tp_size,
                "endpoints": adv.endpoints,
            });
            if let Some(ref topo) = adv.topology {
                obj["topology"] = serde_json::json!(topo);
            }
            if adv.modality == "llm" || adv.modality == "vlm" || adv.modality == "ocr" {
                let input_mods = if is_vision {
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

    // Unified KdnRouter discovered models (Ascend 910B / MLX / CUDA backends) with full
    // vision & dynamic topology passthrough (also enriches already-listed cluster entries).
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

    for (_rid, caps, maybe_models) in state.kdn_router.discovered_model_payloads().await {
        if let Some(val) = maybe_models {
            if upstream_machine.is_none() {
                upstream_machine = val.get("machine").cloned();
            }
            if let Some(items) = val.get("data").and_then(|v| v.as_array()) {
                for item in items {
                    let Some(id) = item.get("id").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    if let Some(&existing_idx) = seen_ids.get(id) {
                        merge_live_vision_and_capabilities(&mut data[existing_idx], item, Some(&caps));
                        continue;
                    }
                    if let Some(cluster) = &state.cluster {
                        if !cluster.is_local_model_allowed(id).await {
                            continue;
                        }
                    }
                    let idx = data.len();
                    seen_ids.insert(id.to_string(), idx);
                    let mut obj = item.clone();
                    if let Some(map) = obj.as_object_mut() {
                        map.entry("state")
                            .or_insert_with(|| serde_json::json!("loaded"));
                        if caps.vision {
                            map.insert("vision".into(), serde_json::json!(true));
                        }
                        if caps.topology.is_distributed() {
                            map.entry("topology")
                                .or_insert_with(|| serde_json::json!(caps.topology));
                        }
                    }
                    enrich_upstream_model_entry(
                        &mut obj,
                        caps.context_window.or(fallback_max_model_len),
                        caps.max_output_tokens.or(fallback_max_output_tokens),
                    );
                    data.push(obj);
                }
            }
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
            if let Some(items) = val.get("data").and_then(|v| v.as_array()) {
                for item in items {
                    if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                        if !upstream.routes_model(id) {
                            continue;
                        }
                        if let Some(&existing_idx) = seen_ids.get(id) {
                            merge_live_vision_and_capabilities(&mut data[existing_idx], item, None);
                            continue;
                        }
                        if let Some(cluster) = &state.cluster {
                            if !cluster.is_local_model_allowed(id).await {
                                continue;
                            }
                        }
                        seen_ids.insert(id.to_string(), data.len());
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
                if seen_ids.contains_key(&id) {
                    continue;
                }
                if let Some(cluster) = &state.cluster {
                    if !cluster.is_local_model_allowed(&id).await {
                        continue;
                    }
                }
                seen_ids.insert(id.clone(), data.len());
                data.push(serde_json::json!({
                    "id": id, "object": "model", "created": now,
                    "owned_by": "ominix-sglang", "type": "llm",
                    "vision": false,
                    "backend": "cuda-worker-v0",
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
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
        if !routed_remotely && !seen_ids.contains_key(id) && allow_local(id).await {
            seen_ids.insert(id.clone(), data.len());
            let mut entry = serde_json::json!({
                "id": id,
                "name": id,
                "object": "model",
                "created": now,
                "owned_by": "local",
                "type": "llm",
                "vision": false,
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
        if !seen_ids.contains_key(id) && allow_local(id).await {
            seen_ids.insert(id.clone(), data.len());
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
        if !seen_ids.contains_key(id) && allow_local(id).await {
            seen_ids.insert(id.clone(), data.len());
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
            if !seen_ids.contains_key(&name) && allow_local(&name).await {
                seen_ids.insert(name.clone(), data.len());
                data.push(serde_json::json!({
                    "id": name, "object": "model", "created": now,
                    "owned_by": "local", "type": "qwen3_tts",
                    "endpoints": [endpoint]
                }));
            }
        }
    }
    if let Some(ref id) = status.image {
        if !seen_ids.contains_key(id) && allow_local(id).await {
            seen_ids.insert(id.clone(), data.len());
            data.push(serde_json::json!({
                "id": id, "object": "model", "created": now,
                "owned_by": "local", "type": "image",
                "endpoints": ["/v1/images/generations", "/images/generations"]
            }));
        }
    }
    if let Some(base_url) = crate::handlers::image::qwen_image21_upstream_url() {
        if let Some((ready, world)) = crate::handlers::image::probe_qwen_image21_health(&base_url).await {
            let id = "qwen-image-2.1-turbo";
            if !seen_ids.contains_key(id) {
                seen_ids.insert(id.to_string(), data.len());
                data.push(serde_json::json!({
                    "id": id,
                    "name": id,
                    "object": "model",
                    "created": now,
                    "owned_by": "ominix-cluster",
                    "type": "image",
                    "state": if ready { "loaded" } else { "loading" },
                    "aliases": ["qwen-image-2.1", "Qwen-Image-2.1-Turbo"],
                    "world": world,
                    "backend": "qwen-image21-mlx",
                    "input_modalities": ["text"],
                    "output_modalities": ["image"],
                    "endpoints": ["/v1/images/generations", "/images/generations"]
                }));
            }
        }
    }
    if let Some(base_url) = crate::handlers::robotics::imagewam_upstream_url() {
        for m in crate::handlers::robotics::probe_imagewam_models(&base_url).await {
            if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                if !seen_ids.contains_key(id) {
                    seen_ids.insert(id.to_string(), data.len());
                    let mut entry = m.clone();
                    if let Some(obj) = entry.as_object_mut() {
                        obj.entry("name").or_insert_with(|| serde_json::json!(id));
                        obj.entry("created").or_insert_with(|| serde_json::json!(now));
                        obj.entry("backend").or_insert_with(|| serde_json::json!("imagewam-mlx"));
                        obj.entry("input_modalities").or_insert_with(|| serde_json::json!(["image", "text", "proprio"]));
                        obj.entry("output_modalities").or_insert_with(|| serde_json::json!(["action"]));
                    }
                    data.push(entry);
                }
            }
        }
    }
    if let Some(base_url) = crate::handlers::video::h3_upstream_url() {
        let loaded = crate::handlers::video::probe_h3_health(&base_url).await;
        if loaded || crate::handlers::video::h3_configured() {
            let id = "minimax-h3";
            if !seen_ids.contains_key(id) {
                seen_ids.insert(id.to_string(), data.len());
                data.push(serde_json::json!({
                    "id": id,
                    "name": id,
                    "object": "model",
                    "created": now,
                    "owned_by": "ominix-cluster",
                    "type": "video",
                    "state": if loaded { "loaded" } else { "on_demand" },
                    "replicas": 1,
                    "tp_size": 4,
                    "aliases": ["h3", "MiniMax-H3", "pi-h3"],
                    "backend": "minimax-h3-mlx",
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["video", "audio"],
                    "endpoints": ["/v1/videos/generations", "/videos/generations", "/v1/videos/files/{path}", "/v1/oasp/ws"]
                }));
            }
        }
    }
    if crate::handlers::video::magi2_configured() {
        let id = "magi-2";
        if !seen_ids.contains_key(id) {
            let loaded = match crate::handlers::video::magi2_upstream_url() {
                Some(u) => crate::handlers::video::probe_magi2_health(&u).await,
                None => false,
            };
            seen_ids.insert(id.to_string(), data.len());
            data.push(serde_json::json!({
                "id": id,
                "name": id,
                "object": "model",
                "created": now,
                "owned_by": "ominix-cluster",
                "type": "video",
                "state": if loaded { "loaded" } else { "on_demand" },
                "replicas": 1,
                "tp_size": 4,
                "aliases": ["MAGI-2", "magi2", "magi-2-nvfp4"],
                "backend": "magi2-mlx",
                "input_modalities": ["text", "image", "audio", "video"],
                "output_modalities": ["video", "audio"],
                "endpoints": ["/v1/videos/generations", "/videos/generations", "/v1/videos/files/{path}", "/v1/oasp/ws"]
            }));
        }
    }
    if let Some(base_url) = crate::handlers::search::searxng_upstream_url() {
        if crate::handlers::search::probe_searxng_health(&base_url).await {
            let id = "searxng";
            if !seen_ids.contains_key(id) {
                seen_ids.insert(id.to_string(), data.len());
                data.push(serde_json::json!({
                    "id": id,
                    "name": id,
                    "object": "model",
                    "created": now,
                    "owned_by": "ominix-cluster",
                    "type": "search",
                    "state": "loaded",
                    "replicas": 1,
                    "backend": "searxng",
                    "input_modalities": ["text"],
                    "output_modalities": ["json"],
                    "endpoints": ["/v1/search", "/search", "/v1/search/searxng", "/v1/oasp/ws"]
                }));
            }
        }
    }
    if let Some(base_url) = crate::handlers::search::agent_reach_upstream_url() {
        if let Some(channels) = crate::handlers::search::probe_agent_reach_health(&base_url).await {
            let id = "agent-reach";
            if !seen_ids.contains_key(id) {
                seen_ids.insert(id.to_string(), data.len());
                data.push(serde_json::json!({
                    "id": id,
                    "name": id,
                    "object": "model",
                    "created": now,
                    "owned_by": "ominix-cluster",
                    "type": "agent_search",
                    "state": "loaded",
                    "replicas": 1,
                    "aliases": ["agent-search"],
                    "backend": "agent-reach-api",
                    "channels": channels,
                    "input_modalities": ["text"],
                    "output_modalities": ["json"],
                    "endpoints": [
                        "/v1/agent-reach/search",
                        "/v1/agent-reach/read",
                        "/v1/agent-reach/action",
                        "/v1/agent-reach/channels",
                        "/v1/agent-reach/doctor",
                        "/v1/agent-search",
                        "/v1/oasp/ws"
                    ]
                }));
            }
        }
    }
    if let Some(ref id) = status.vlm {
        if !seen_ids.contains_key(id) && allow_local(id).await {
            seen_ids.insert(id.clone(), data.len());
            let mut entry = serde_json::json!({
                "id": id,
                "name": id,
                "object": "model",
                "created": now,
                "owned_by": "local",
                "type": "vlm",
                "vision": true,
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

/// Merge live upstream `/v1/models` and `/health` capabilities (notably `vision: true`,
/// `input_modalities`, `context_window`, `max_output_tokens`, and `topology`) into an
/// already-emitted model entry without losing cluster scheduling fields.
fn merge_live_vision_and_capabilities(
    existing: &mut serde_json::Value,
    upstream_item: &serde_json::Value,
    caps: Option<&crate::backend::BackendCapabilities>,
) {
    let Some(map) = existing.as_object_mut() else {
        return;
    };
    let live_vision = crate::backend::capabilities::extract_vision_flag(upstream_item)
        || caps.is_some_and(|c| c.vision);
    if live_vision {
        map.insert("vision".into(), serde_json::json!(true));
        map.insert("input_modalities".into(), serde_json::json!(["text", "image"]));
        if let Some(eps) = map.get_mut("endpoints").and_then(|v| v.as_array_mut()) {
            if !eps.iter().any(|e| e.as_str() == Some("/v1/files")) {
                eps.push(serde_json::json!("/v1/files"));
            }
        }
    }
    let live_ctx = upstream_item
        .get("context_window")
        .or_else(|| upstream_item.get("max_model_len"))
        .or_else(|| upstream_item.get("context_length"))
        .and_then(|v| v.as_u64())
        .filter(|&n| n > 0)
        .or_else(|| caps.and_then(|c| c.context_window));
    if let Some(ctx) = live_ctx {
        map.entry("context_window")
            .or_insert_with(|| serde_json::json!(ctx));
        map.entry("max_model_len")
            .or_insert_with(|| serde_json::json!(ctx));
        map.entry("context_length")
            .or_insert_with(|| serde_json::json!(ctx));
    }
    let live_out = upstream_item
        .get("max_output_tokens")
        .and_then(|v| v.as_u64())
        .filter(|&n| n > 0)
        .or_else(|| caps.and_then(|c| c.max_output_tokens));
    if let Some(out) = live_out {
        map.entry("max_output_tokens")
            .or_insert_with(|| serde_json::json!(out));
    }
    if let Some(c) = caps {
        if c.topology.is_distributed() {
            map.entry("topology")
                .or_insert_with(|| serde_json::json!(c.topology));
        }
    }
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
                .get("supports_vision")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            || map
                .get("input_modalities")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| arr.iter().any(|m| m.as_str() == Some("image")));
        map.insert("vision".into(), serde_json::json!(supports_vision));
        map.entry("input_modalities").or_insert_with(|| {
            if supports_vision {
                serde_json::json!(["text", "image"])
            } else {
                serde_json::json!(["text"])
            }
        });
        if supports_vision {
            map.insert("input_modalities".into(), serde_json::json!(["text", "image"]));
        }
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
        assert_eq!(obj["vision"], false);
    }

    #[test]
    fn vision_passthrough_upgrades_existing_cluster_entry_on_v1_models() {
        let mut cluster_entry = serde_json::json!({
            "id": "DeepSeek-V4.1-Flash-1214",
            "type": "llm",
            "vision": false,
            "input_modalities": ["text"],
            "endpoints": ["/v1/chat/completions", "/v1/responses"]
        });
        let upstream_item = serde_json::json!({
            "id": "DeepSeek-V4.1-Flash-1214",
            "vision": true,
            "max_model_len": 131072
        });
        let caps = crate::backend::BackendCapabilities::from_health_json(
            &serde_json::json!({
                "engine": "ominix-ascend-rust",
                "vision": true,
                "dp_size": 2,
                "tp_size": 8,
                "ep_size": 16,
                "nnodes": 2,
                "local_world_size": 8
            }),
            crate::backend::ArchKind::Ascend,
        );
        merge_live_vision_and_capabilities(&mut cluster_entry, &upstream_item, Some(&caps));
        assert_eq!(cluster_entry["vision"], true);
        assert_eq!(cluster_entry["input_modalities"], serde_json::json!(["text", "image"]));
        assert_eq!(cluster_entry["max_model_len"], 131072);
        assert_eq!(cluster_entry["topology"]["ep_size"], 16);
        assert!(cluster_entry["endpoints"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "/v1/files"));
    }

    #[tokio::test]
    async fn v1_models_and_root_models_passthrough_vision_and_topology_from_kdn_router() {
        use std::sync::Arc;
        use tokio::sync::{broadcast, mpsc, RwLock};

        #[handler]
        async fn up_health(res: &mut Response) {
            res.render(Json(serde_json::json!({
                "status": "ok",
                "engine": "ominix-ascend-rust",
                "oasp_native": true,
                "model": "DeepSeek-V4.1-Flash-1214",
                "mode": "cluster-throughput",
                "dp_size": 2,
                "tp_size": 8,
                "ep_size": 16,
                "nnodes": 2,
                "local_world_size": 8,
                "vision": true
            })));
        }
        #[handler]
        async fn up_models(res: &mut Response) {
            res.render(Json(serde_json::json!({
                "object": "list",
                "data": [{
                    "id": "DeepSeek-V4.1-Flash-1214",
                    "object": "model",
                    "owned_by": "ominix-ascend-rust",
                    "max_model_len": 131072,
                    "vision": true
                }]
            })));
        }

        let up_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let up_router = Router::new()
            .push(Router::with_path("health").get(up_health))
            .push(Router::with_path("v1/models").get(up_models));
        let up_acc = TcpListener::new(format!("127.0.0.1:{up_port}")).bind().await;
        let up_task = tokio::spawn(async move {
            Server::new(up_acc).serve(up_router).await;
        });
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let kdn = Arc::new(crate::backend::KdnRouter::new());
        kdn.register_backend(Arc::new(crate::backend::HttpOpenAiBackend::new(
            "ascend-0",
            "bms-910b-01",
            format!("http://127.0.0.1:{up_port}"),
            None,
            vec!["DeepSeek-V4.1-Flash-1214".into()],
            false,
            crate::backend::BackendCapabilities::default(),
            client.clone(),
        )))
        .await;
        let catalog = Arc::new(crate::backend::ModelCatalog::new());
        kdn.refresh_all_health_and_kv(Some(&catalog)).await;

        let (inf_tx, mut inf_rx) = mpsc::channel::<InferenceRequest>(8);
        let inf_task = tokio::spawn(async move {
            while let Some(req) = inf_rx.recv().await {
                if let InferenceRequest::GetModelStatus { response_tx } = req {
                    let _ = response_tx.send(ModelStatus {
                        llm: None,
                        llm_context_length: None,
                        asr: None,
                        tts: None,
                        qwen3_tts: None,
                        image: None,
                        vlm: None,
                        vlm_context_length: None,
                        ascend: None,
                    });
                }
            }
        });
        let (training_tx, _training_rx) = mpsc::channel(1);
        let (progress_tx, _) = broadcast::channel(1);
        let (download_tx, _download_rx) = mpsc::channel(1);
        let (download_progress_tx, _) = broadcast::channel(1);
        let state = crate::state::AppState {
            inference_tx: inf_tx,
            training_tx,
            progress_tx,
            cancel_flag: Default::default(),
            download_tx,
            download_progress_tx,
            download_cancel_flags: Default::default(),
            server_config: Arc::new(crate::server_config::ServerConfig::default()),
            sglang_router: None,
            ascend_cluster: None,
            ascend_config: None,
            ascend_tts_backend: None,
            response_store: Arc::new(RwLock::new(crate::types::ResponseStore::default())),
            responses_upstream: None,
            active_responses: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            oasp_runtime: Arc::new(crate::handlers::oasp::OaspRuntime::default()),
            cluster: None,
            model_catalog: catalog,
            kdn_router: kdn,
            topology_registry: Arc::new(crate::cluster::ClusterTopologyRegistry::default()),
            ops: Arc::new(crate::ops::OpsEngine::default()),
        };

        let api_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let api_router = crate::router::build_router(state);
        let api_acc = TcpListener::new(format!("127.0.0.1:{api_port}")).bind().await;
        let api_task = tokio::spawn(async move {
            Server::new(api_acc).serve(api_router).await;
        });
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;

        for path in ["/v1/models", "/models"] {
            let body: serde_json::Value = client
                .get(format!("http://127.0.0.1:{api_port}{path}"))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            let items = body["data"].as_array().unwrap();
            let ds = items
                .iter()
                .find(|m| m["id"] == "DeepSeek-V4.1-Flash-1214")
                .expect("DeepSeek model present");
            assert_eq!(ds["vision"], true, "vision passthrough failed on {path}");
            assert_eq!(
                ds["input_modalities"],
                serde_json::json!(["text", "image"]),
                "input_modalities failed on {path}"
            );
            assert_eq!(ds["context_window"], 131_072);
            assert_eq!(ds["max_model_len"], 131_072);
            assert_eq!(ds["topology"]["ep_size"], 16);
        }

        api_task.abort();
        up_task.abort();
        inf_task.abort();
    }
}

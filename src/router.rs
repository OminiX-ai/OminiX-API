use std::sync::OnceLock;

use salvo::cors::*;
use salvo::prelude::*;

use crate::handlers;
use crate::state::AppState;

fn configured_api_key() -> Option<&'static str> {
    static KEY: OnceLock<Option<String>> = OnceLock::new();
    KEY.get_or_init(|| {
        std::env::var("OMINIX_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::var("OMINIX_API_KEY_FILE")
                    .ok()
                    .and_then(|p| std::fs::read_to_string(p).ok())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
    })
    .as_deref()
}

#[handler]
async fn bearer_auth_hoop(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
    ctrl: &mut FlowCtrl,
) {
    let Some(expected) = configured_api_key() else {
        ctrl.call_next(req, depot, res).await;
        return;
    };
    let peer = req.remote_addr().to_string();
    if peer.contains("127.0.0.1") || peer.contains("[::1]") || peer.starts_with("::1") {
        ctrl.call_next(req, depot, res).await;
        return;
    }
    let presented = req
        .headers()
        .get(salvo::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .map(str::trim);
    if presented == Some(expected) {
        ctrl.call_next(req, depot, res).await;
    } else {
        res.status_code(salvo::http::StatusCode::UNAUTHORIZED);
        res.headers_mut().insert(
            salvo::http::header::WWW_AUTHENTICATE,
            "Bearer".parse().unwrap(),
        );
        res.render(Json(serde_json::json!({
            "error": {
                "message": "missing or invalid API key",
                "type": "authentication_error"
            }
        })));
        ctrl.skip_rest();
    }
}

pub fn build_router(state: AppState) -> Router {
    let cuda_routing_enabled = state.sglang_router.is_some();
    let cors = Cors::new()
        .allow_origin(AllowOrigin::any())
        .allow_methods(AllowMethods::any())
        .allow_headers(AllowHeaders::any())
        .into_handler();

    let router = Router::new().hoop(affix_state::inject(state));
    // With a CUDA route, loopback is the default security boundary. Wildcard
    // CORS would let arbitrary web pages spend local/remote compute through a
    // browser, so only the backward-compatible local-MLX mode enables it.
    let router = if cuda_routing_enabled {
        router
    } else {
        router.hoop(cors)
    };

    router
        .push(Router::with_path("health").get(handlers::health::health))
        .push(Router::with_path("readyz").get(handlers::health::readiness))
        .push(Router::with_path("version").get(handlers::version::get_version))
        .push(Router::with_path("metrics").get(handlers::ops::prometheus_metrics))
        // Root-level DeepSeek API routes (official base_url = https://api.deepseek.com without /v1)
        .push(
            Router::new()
                .hoop(bearer_auth_hoop)
                .push(Router::with_path("models").get(handlers::health::list_models))
                .push(Router::with_path("chat/completions").post(handlers::chat::chat_completions))
                .push(
                    Router::with_path("responses")
                        .push(
                            Router::new()
                                .post(handlers::responses::responses_create)
                                .get(handlers::responses::responses_ws),
                        )
                        .push(
                            Router::with_path("{id}")
                                .delete(handlers::responses::responses_delete),
                        ),
                )
                .push(
                    Router::with_path("files")
                        .push(
                            Router::new()
                                .post(handlers::files::upload_file)
                                .get(handlers::files::list_files),
                        )
                        .push(
                            Router::with_path("{id}")
                                .get(handlers::files::get_file)
                                .delete(handlers::files::delete_file)
                                .push(
                                    Router::with_path("content")
                                        .get(handlers::files::get_file_content),
                                ),
                        ),
                ),
        )
        .push(
            Router::with_path("v1")
                .hoop(bearer_auth_hoop)
                // Version
                .push(Router::with_path("version").get(handlers::version::get_version))
                // Models — no handler on "models" itself, use empty-path child for exact match
                .push(Router::with_path("models")
                    .push(Router::new().get(handlers::health::list_models))
                    .push(Router::with_path("status").get(handlers::health::model_status))
                    .push(Router::with_path("report").get(handlers::health::models_report))
                    .push(Router::with_path("load").post(handlers::models::load_model))
                    .push(Router::with_path("unload").post(handlers::models::unload_model))
                    .push(Router::with_path("quantize").post(handlers::image::quantize_model))
                    .push(Router::with_path("catalog").get(handlers::download::model_catalog))
                    .push(Router::with_path("download")
                        .push(Router::new().post(handlers::download::download_model))
                        .push(Router::with_path("progress").get(handlers::download::download_progress_sse))
                        .push(Router::with_path("cancel").post(handlers::download::cancel_download))
                    )
                    .push(Router::with_path("remove").post(handlers::download::remove_model))
                    .push(Router::with_path("scan").post(handlers::download::scan_models))
                )
                // Chat & Stateful Responses / ADR 0002 Session Protocol
                .push(Router::with_path("chat/completions").post(handlers::chat::chat_completions))
                .push(
                    Router::with_path("responses")
                        .push(
                            Router::new()
                                .post(handlers::responses::responses_create)
                                .get(handlers::responses::responses_ws),
                        )
                        .push(
                            Router::with_path("{id}")
                                .delete(handlers::responses::responses_delete),
                        ),
                )
                .push(
                    Router::with_path("files")
                        .push(
                            Router::new()
                                .post(handlers::files::upload_file)
                                .get(handlers::files::list_files),
                        )
                        .push(
                            Router::with_path("{id}")
                                .get(handlers::files::get_file)
                                .delete(handlers::files::delete_file)
                                .push(
                                    Router::with_path("content")
                                        .get(handlers::files::get_file_content),
                                ),
                        ),
                )
                .push(Router::with_path("oasp/ws").get(handlers::oasp::oasp_ws))
                .push(Router::with_path("oasp/state").get(handlers::health::oasp_state))
                .push(Router::with_path("ominix/ws").get(handlers::responses::ominix_inference_ws))
                // ADR 0005 + v2 Dynamic Cluster Control Plane
                .push(
                    Router::with_path("cluster")
                        .push(Router::with_path("state").get(handlers::health::cluster_state))
                        .push(Router::with_path("rebalance").post(handlers::health::cluster_rebalance))
                        .push(Router::with_path("reload").post(handlers::health::cluster_reload))
                        .push(Router::with_path("topology").get(handlers::cluster_nodes::get_topology))
                        .push(
                            Router::with_path("nodes")
                                .push(Router::new().get(handlers::cluster_nodes::list_nodes))
                                .push(Router::with_path("join").post(handlers::cluster_nodes::join_node))
                                .push(
                                    Router::with_path("{id}")
                                        .push(Router::with_path("heartbeat").post(handlers::cluster_nodes::node_heartbeat))
                                        .push(Router::with_path("cordon").post(handlers::cluster_nodes::cordon_node))
                                        .push(Router::with_path("drain").post(handlers::cluster_nodes::drain_node))
                                        .push(Router::with_path("leave").post(handlers::cluster_nodes::leave_node)),
                                ),
                        ),
                )
                // OminiX-API v2 Versioned Ops Control Plane & AIOps APIs (for separate Dashboard repo)
                .push(
                    Router::with_path("ops")
                        .push(Router::with_path("version").get(handlers::ops::ops_version))
                        .push(
                            Router::with_path("topology")
                                .push(Router::new().get(handlers::ops::ops_topology))
                                .push(Router::with_path("stream").get(handlers::ops::ops_topology_stream)),
                        )
                        .push(
                            Router::with_path("telemetry")
                                .push(Router::new().get(handlers::ops::ops_telemetry))
                                .push(Router::with_path("stream").get(handlers::ops::ops_telemetry_stream)),
                        )
                        .push(
                            Router::with_path("models")
                                .push(Router::new().get(handlers::ops::ops_models))
                                .push(Router::with_path("load").post(handlers::ops::ops_model_load))
                                .push(Router::with_path("unload").post(handlers::ops::ops_model_unload)),
                        )
                        .push(
                            Router::with_path("incidents")
                                .push(Router::new().get(handlers::ops::ops_list_incidents))
                                .push(
                                    Router::with_path("{id}/resolve")
                                        .post(handlers::ops::ops_resolve_incident),
                                ),
                        )
                        .push(
                            Router::with_path("approvals")
                                .push(Router::new().get(handlers::ops::ops_list_approvals))
                                .push(
                                    Router::with_path("{id}")
                                        .push(Router::with_path("approve").post(handlers::ops::ops_approve))
                                        .push(Router::with_path("reject").post(handlers::ops::ops_reject)),
                                ),
                        )
                        .push(Router::with_path("audit").get(handlers::ops::ops_audit))
                        .push(
                            Router::with_path("tools")
                                .push(Router::new().get(handlers::ops::ops_tools_list))
                                .push(Router::with_path("execute").post(handlers::ops::ops_tools_execute)),
                        )
                        .push(Router::with_path("mcp").post(handlers::ops::ops_mcp_bridge))
                        .push(
                            Router::with_path("agent")
                                .push(Router::with_path("diagnose").post(handlers::ops::ops_agent_diagnose))
                                .push(Router::with_path("chat").post(handlers::ops::ops_agent_chat)),
                        ),
                )
                // .push(Router::with_path("chat/completions/ascend").post(handlers::chat::chat_completions_ascend))
                // Audio — model-specific endpoints (preferred)
                .push(Router::with_path("audio")
                    // TTS model-specific
                    .push(Router::with_path("tts")
                        .push(Router::with_path("qwen3").post(handlers::audio::tts_qwen3))
                        .push(Router::with_path("clone").post(handlers::audio::tts_clone))
                        .push(Router::with_path("sovits").post(handlers::audio::tts_sovits))
                        // // Ascend TTS endpoints
                        // .push(Router::with_path("ascend").post(handlers::audio::tts_ascend))
                        // .push(Router::with_path("ascend/clone").post(handlers::audio::tts_ascend_clone))
                        // // OuteTTS on Ascend
                        // .push(Router::with_path("outetts").post(handlers::audio::tts_outetts))
                    )
                    // ASR model-specific
                    .push(Router::with_path("asr")
                        .push(Router::with_path("qwen3").post(handlers::audio::asr_qwen3))
                        .push(Router::with_path("paraformer").post(handlers::audio::asr_paraformer))
                        // // Ascend ASR endpoint
                        // .push(Router::with_path("ascend").post(handlers::audio::asr_ascend))
                    )
                    // Legacy endpoints (backward-compatible, auto-routes)
                    .push(Router::with_path("transcriptions").post(handlers::audio::audio_transcriptions))
                    .push(Router::with_path("speech")
                        .push(Router::new().post(handlers::audio::audio_speech))
                        .push(Router::with_path("clone").post(handlers::audio::audio_speech_clone))
                    )
                )
                // Images
                .push(Router::with_path("images/generations").post(handlers::image::images_generations))
                // .push(Router::with_path("images/generations/ascend").post(handlers::image::images_generations_ascend))
                // VLM
                .push(Router::with_path("vlm/completions").post(handlers::vlm::vlm_completions))
                // .push(Router::with_path("vlm/completions/ascend").post(handlers::vlm::vlm_completions_ascend))
                // Voices
                .push(Router::with_path("voices")
                    .push(Router::new().get(handlers::training::list_voices))
                    .push(Router::with_path("train")
                        .push(Router::new().post(handlers::training::start_voice_training))
                        .push(Router::with_path("status").get(handlers::training::get_training_status))
                        .push(Router::with_path("progress").get(handlers::training::training_progress_sse))
                        .push(Router::with_path("cancel").post(handlers::training::cancel_training))
                    )
                )
        )
        .push(Router::with_path("ws/v1/tts").get(handlers::ws_tts::ws_tts))
}

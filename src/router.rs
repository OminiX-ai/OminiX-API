use std::sync::OnceLock;

use salvo::http::{HeaderValue, Method, StatusCode};
use salvo::prelude::*;

use crate::handlers;
use crate::state::AppState;

/// Parsed CORS origin policy from `OMINIX_CORS_ALLOW_ORIGIN`.
#[derive(Debug, Clone)]
enum CorsOriginPolicy {
    /// Disabled (e.g., `OMINIX_CORS_ALLOW_ORIGIN=none` or CUDA loopback mode without explicit override).
    Disabled,
    /// Allow any origin (`*` or default local-dev mode).
    Any,
    /// Allow only explicitly listed origins (comma-separated in `OMINIX_CORS_ALLOW_ORIGIN`).
    AllowList(Vec<String>),
}

impl CorsOriginPolicy {
    fn resolve(cuda_routing_enabled: bool) -> Self {
        if let Ok(raw) = std::env::var("OMINIX_CORS_ALLOW_ORIGIN") {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("disabled")
            {
                return Self::Disabled;
            }
            if trimmed == "*" {
                return Self::Any;
            }
            let list: Vec<String> = trimmed
                .split(',')
                .map(|s| s.trim().trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty())
                .collect();
            return if list.is_empty() {
                Self::Disabled
            } else {
                Self::AllowList(list)
            };
        }
        if cuda_routing_enabled {
            Self::Disabled
        } else {
            Self::Any
        }
    }

    fn allowed_origin_for(&self, origin: Option<&str>) -> Option<String> {
        match self {
            Self::Disabled => None,
            Self::Any => match origin {
                Some(o) if !o.trim().is_empty() => Some(o.trim().to_string()),
                _ => Some("*".to_string()),
            },
            Self::AllowList(list) => {
                let req_origin = origin?.trim().trim_end_matches('/');
                if list
                    .iter()
                    .any(|allowed| allowed.eq_ignore_ascii_case(req_origin))
                {
                    Some(req_origin.to_string())
                } else {
                    None
                }
            }
        }
    }
}

#[handler]
async fn cors_preflight_noop(res: &mut Response) {
    if res.status_code.is_none() {
        res.status_code(StatusCode::NO_CONTENT);
    }
}

#[derive(Clone)]
struct CorsMiddleware {
    policy: CorsOriginPolicy,
}

#[async_trait]
impl Handler for CorsMiddleware {
    async fn handle(
        &self,
        req: &mut Request,
        depot: &mut Depot,
        res: &mut Response,
        ctrl: &mut FlowCtrl,
    ) {
        let req_origin = req
            .headers()
            .get(salvo::http::header::ORIGIN)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);

        if let Some(allowed) = self.policy.allowed_origin_for(req_origin.as_deref()) {
            let headers = res.headers_mut();
            if let Ok(hv) = HeaderValue::from_str(&allowed) {
                headers.insert(salvo::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, hv);
            }
            if allowed != "*" {
                headers.insert(
                    salvo::http::header::VARY,
                    HeaderValue::from_static("Origin"),
                );
            }
            headers.insert(
                salvo::http::header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST, PUT, PATCH, DELETE, OPTIONS"),
            );
            headers.insert(
                salvo::http::header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static(
                    "Authorization, Content-Type, Accept, Cache-Control, Last-Event-ID, X-Requested-With",
                ),
            );
            headers.insert(
                salvo::http::header::ACCESS_CONTROL_EXPOSE_HEADERS,
                HeaderValue::from_static(
                    "X-OminiX-Replica-Id, X-OminiX-Node-Id, X-OminiX-Kdn-Policy, X-OminiX-Kdn-Swa-Tail, X-OminiX-Kdn-Origin, X-OminiX-Kdn-Ctx-Id, X-OminiX-Cluster-Epoch",
                ),
            );
            headers.insert(
                salvo::http::header::ACCESS_CONTROL_MAX_AGE,
                HeaderValue::from_static("86400"),
            );

            if *req.method() == Method::OPTIONS {
                res.status_code(StatusCode::NO_CONTENT);
                ctrl.skip_rest();
                return;
            }
        }

        ctrl.call_next(req, depot, res).await;
    }
}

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
    if *req.method() == Method::OPTIONS {
        ctrl.call_next(req, depot, res).await;
        return;
    }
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
    let cors_policy = CorsOriginPolicy::resolve(cuda_routing_enabled);

    let cors_enabled = !matches!(cors_policy, CorsOriginPolicy::Disabled);
    let router = Router::new().hoop(affix_state::inject(state));
    // With a CUDA route, loopback is the default security boundary unless
    // `OMINIX_CORS_ALLOW_ORIGIN` explicitly configures allowed console origins.
    let router = if !cors_enabled {
        router
    } else {
        router.hoop(CorsMiddleware {
            policy: cors_policy,
        })
    };

    let router = router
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
                .push(Router::with_path("images/generations").post(handlers::image::images_generations))
                .push(
                    Router::with_path("videos")
                        .push(Router::new().post(handlers::oasp::videos_create_async))
                        .push(Router::with_path("generations").post(handlers::video::videos_generations))
                        .push(Router::with_path("files/{**path}").get(handlers::video::videos_file_content))
                        .push(
                            Router::with_path("{id}")
                                .get(handlers::oasp::videos_get_job)
                                .delete(handlers::oasp::videos_cancel_job)
                                .push(
                                    Router::with_path("cancel")
                                        .post(handlers::oasp::videos_cancel_job),
                                ),
                        ),
                )
                .push(
                    Router::with_path("oasp/tasks")
                        .push(
                            Router::new()
                                .post(handlers::oasp::oasp_tasks_create)
                                .get(handlers::oasp::oasp_tasks_list),
                        )
                        .push(
                            Router::with_path("{id}")
                                .get(handlers::oasp::oasp_task_get)
                                .delete(handlers::oasp::oasp_task_cancel)
                                .push(
                                    Router::with_path("cancel")
                                        .post(handlers::oasp::oasp_task_cancel),
                                ),
                        ),
                )
                .push(
                    Router::with_path("search")
                        .push(
                            Router::new()
                                .get(handlers::search::searxng_search)
                                .post(handlers::search::searxng_search),
                        )
                        .push(
                            Router::with_path("searxng")
                                .get(handlers::search::searxng_search)
                                .post(handlers::search::searxng_search),
                        ),
                )
                .push(Router::with_path("agent-search").post(handlers::search::agent_reach_search))
                .push(
                    Router::with_path("agent-reach")
                        .push(Router::with_path("channels").get(handlers::search::agent_reach_channels))
                        .push(Router::with_path("doctor").get(handlers::search::agent_reach_doctor))
                        .push(Router::with_path("search").post(handlers::search::agent_reach_search))
                        .push(Router::with_path("read").post(handlers::search::agent_reach_read))
                        .push(Router::with_path("action").post(handlers::search::agent_reach_action)),
                )
                .push(Router::with_path("robotics/predict_action").post(handlers::robotics::predict_action))
                .push(Router::with_path("robotics/encode_prompt").post(handlers::robotics::encode_prompt))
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
                .push(Router::with_path("robotics/predict_action").post(handlers::robotics::predict_action))
                .push(Router::with_path("robotics/encode_prompt").post(handlers::robotics::encode_prompt))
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
                .push(
                    Router::with_path("oasp/tasks")
                        .push(
                            Router::new()
                                .post(handlers::oasp::oasp_tasks_create)
                                .get(handlers::oasp::oasp_tasks_list),
                        )
                        .push(
                            Router::with_path("{id}")
                                .get(handlers::oasp::oasp_task_get)
                                .delete(handlers::oasp::oasp_task_cancel)
                                .push(
                                    Router::with_path("cancel")
                                        .post(handlers::oasp::oasp_task_cancel),
                                ),
                        ),
                )
                .push(Router::with_path("oasp/anchors").get(handlers::oasp::oasp_anchors_http))
                .push(
                    Router::with_path("oasp/anchor/prefetch")
                        .post(handlers::oasp::oasp_anchor_prefetch_http),
                )
                .push(
                    Router::with_path("oasp/anchor/drop")
                        .post(handlers::oasp::oasp_anchor_drop_http),
                )
                .push(
                    Router::with_path("ascend")
                        .push(Router::with_path("cluster").get(handlers::ascend_cluster::ascend_cluster_status))
                        .push(Router::with_path("mode").post(handlers::ascend_cluster::ascend_switch_mode)),
                )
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
                                .push(Router::with_path("stream").get(handlers::ops::ops_incidents_stream))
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
                // Video (MiniMax-H3 & MAGI-2: sync /generations + shared-task_id async /videos & /{id})
                .push(
                    Router::with_path("videos")
                        .push(Router::new().post(handlers::oasp::videos_create_async))
                        .push(Router::with_path("generations").post(handlers::video::videos_generations))
                        .push(Router::with_path("files/{**path}").get(handlers::video::videos_file_content))
                        .push(
                            Router::with_path("{id}")
                                .get(handlers::oasp::videos_get_job)
                                .delete(handlers::oasp::videos_cancel_job)
                                .push(
                                    Router::with_path("cancel")
                                        .post(handlers::oasp::videos_cancel_job),
                                ),
                        ),
                )
                // Search (SearXNG) & Agent Search (Agent-Reach)
                .push(
                    Router::with_path("search")
                        .push(
                            Router::new()
                                .get(handlers::search::searxng_search)
                                .post(handlers::search::searxng_search),
                        )
                        .push(
                            Router::with_path("searxng")
                                .get(handlers::search::searxng_search)
                                .post(handlers::search::searxng_search),
                        ),
                )
                .push(Router::with_path("agent-search").post(handlers::search::agent_reach_search))
                .push(
                    Router::with_path("agent-reach")
                        .push(Router::with_path("channels").get(handlers::search::agent_reach_channels))
                        .push(Router::with_path("doctor").get(handlers::search::agent_reach_doctor))
                        .push(Router::with_path("search").post(handlers::search::agent_reach_search))
                        .push(Router::with_path("read").post(handlers::search::agent_reach_read))
                        .push(Router::with_path("action").post(handlers::search::agent_reach_action)),
                )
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
        .push(Router::with_path("ws/v1/tts").get(handlers::ws_tts::ws_tts));

    if cors_enabled {
        router.push(
            Router::new()
                .filter(salvo::routing::filters::options())
                .options(cors_preflight_noop)
                .push(Router::with_path("{**rest}").options(cors_preflight_noop)),
        )
    } else {
        router
    }
}

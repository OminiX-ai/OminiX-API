//! OASP/1.0-draft conformance, multimodal, cluster lazy-load, and live `oasp-sdk` client tests.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use salvo::prelude::*;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{broadcast, mpsc, oneshot, RwLock};

use crate::inference::{InferenceRequest, TtsRequest};
use crate::server_config::ServerConfig;
use crate::state::AppState;
use crate::types::{
    ChatChoice, ChatCompletionResponse, ChatMessage, ChatUsage, MessageContent, ResponseStore,
};

use super::{
    handle_oasp_frame, spawn_oasp_uds_listener, OaspRuntime, PrincipalContext,
};

fn test_state(inference_tx: mpsc::Sender<InferenceRequest>, replay_cap: usize) -> AppState {
    let (training_tx, _training_rx) = mpsc::channel(1);
    let (progress_tx, _) = broadcast::channel(1);
    let (download_tx, _download_rx) = mpsc::channel(1);
    let (download_progress_tx, _) = broadcast::channel(1);
    AppState {
        inference_tx,
        training_tx,
        progress_tx,
        cancel_flag: Default::default(),
        download_tx,
        download_progress_tx,
        download_cancel_flags: Default::default(),
        server_config: Arc::new(ServerConfig::default()),
        sglang_router: None,
        ascend_cluster: None,
        ascend_config: None,
        ascend_tts_backend: None,
        response_store: Arc::new(RwLock::new(ResponseStore::default())),
        responses_upstream: None,
        active_responses: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        oasp_runtime: Arc::new(OaspRuntime::with_replay_capacity(replay_cap)),
        cluster: None,
        model_catalog: Arc::new(crate::backend::ModelCatalog::new()),
        kdn_router: Arc::new(crate::backend::KdnRouter::new()),
        topology_registry: Arc::new(crate::cluster::ClusterTopologyRegistry::default()),
        ops: Arc::new(crate::ops::OpsEngine::default()),
    }
}

async fn call_inproc(state: &AppState, principal: &PrincipalContext, req: Value) -> Value {
    let expected_id = req["id"].clone();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut push_h = None;
    handle_oasp_frame(&req.to_string(), state, principal, &tx, &mut push_h).await;
    if let Some(h) = push_h {
        h.abort();
    }
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), rx.recv()).await {
            let v: Value = serde_json::from_str(&raw).unwrap();
            if v.get("id") == Some(&expected_id) {
                return v;
            }
        }
    }
    panic!("timed out waiting for response to {req}");
}

#[tokio::test]
async fn oasp_phase1_conformance_idempotency_acl_groups_and_bounded_replay() {
    let (tx, mut rx) = mpsc::channel::<InferenceRequest>(32);
    let worker = tokio::spawn(async move {
        while let Some(req) = rx.recv().await {
            if let InferenceRequest::Chat {
                request,
                response_tx,
            } = req
            {
                tokio::spawn(async move {
                    let last = request
                        .messages
                        .last()
                        .and_then(|m| m.content.as_ref())
                        .map(|c| c.as_text().to_string())
                        .unwrap_or_default();
                    if last.contains("FAIL") {
                        let _ = response_tx.send(Err(eyre::eyre!("simulated failure")));
                        return;
                    }
                    if last.contains("SLOW") {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                    }
                    let resp = ChatCompletionResponse {
                        id: "chatcmpl-oasp".into(),
                        object: "chat.completion".into(),
                        created: 1,
                        model: request.model,
                        choices: vec![ChatChoice {
                            index: 0,
                            message: ChatMessage {
                                role: "assistant".into(),
                                content: Some(MessageContent::Text(format!("reply:{last}"))),
                                reasoning_content: None,
                                tool_calls: None,
                                tool_call_id: None,
                            },
                            finish_reason: "stop".into(),
                        }],
                        usage: ChatUsage {
                            prompt_tokens: 40,
                            completion_tokens: 6,
                            total_tokens: 46,
                        },
                    };
                    let _ = response_tx.send(Ok(resp));
                });
            }
        }
    });

    // Replay cap = 2 so we can deterministically trigger `-32013 replay_cursor_expired`!
    let state = test_state(tx, 2);
    let alice = PrincipalContext::for_principal("tenant:alice", false, 255);
    let bob_low = PrincipalContext::for_principal("tenant:bob", false, 80);

    let fixture_raw = include_str!("../../../tests/oasp_conformance.json");
    let fixtures: Value = serde_json::from_str(fixture_raw).expect("valid conformance JSON");
    assert_eq!(fixtures["protocol"], "oasp/1.0-draft");
    assert!(fixtures["cases"].as_array().unwrap().len() >= 6);

    // 1. oasp/hello returns draft protocol, engine_epoch_id, principal_id, and bounded limits
    let hello = call_inproc(
        &state,
        &bob_low,
        json!({"jsonrpc": "2.0", "id": 1, "method": "oasp/hello", "params": {"telemetry": {"engine_state_interval_ms": 0}}}),
    )
    .await;
    assert_eq!(hello["result"]["protocol"], "oasp/1.0-draft");
    assert!(!hello["result"]["engine_epoch_id"].as_str().unwrap().is_empty());
    assert_eq!(hello["result"]["principal_id"], "tenant:bob");
    assert_eq!(hello["result"]["limits"]["replay_capacity_events"], 2);
    assert_eq!(hello["result"]["limits"]["max_priority"], 80);

    // 2. ctx.fork idempotency + principal ownership + ACL share_with
    let c1 = call_inproc(
        &state,
        &alice,
        json!({
            "jsonrpc": "2.0", "id": 2, "method": "ctx.fork",
            "params": {"idempotency_key": "k-ctx-1", "model": "qwen3", "items": [{"role": "user", "content": "Alice private root"}], "warm": "eager"}
        }),
    )
    .await;
    let alice_ctx = c1["result"]["ctx_id"].as_str().unwrap().to_string();
    assert_eq!(c1["result"]["deduplicated"], false);

    let c1_retry = call_inproc(
        &state,
        &alice,
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "ctx.fork",
            "params": {"idempotency_key": "k-ctx-1", "model": "qwen3", "items": [{"role": "user", "content": "Alice private root"}], "warm": "eager"}
        }),
    )
    .await;
    assert_eq!(c1_retry["result"]["ctx_id"], alice_ctx);
    assert_eq!(c1_retry["result"]["deduplicated"], true);

    // Bob cannot inspect Alice's private context (-32003 permission_denied)
    let bob_denied = call_inproc(
        &state,
        &bob_low,
        json!({"jsonrpc": "2.0", "id": 4, "method": "ctx.inspect", "params": {"ctx_id": alice_ctx}}),
    )
    .await;
    assert_eq!(bob_denied["error"]["code"], -32003);

    // 3. task.submit idempotency + privilege clamping for bob_low (max_priority=80)
    let t_bob = call_inproc(
        &state,
        &bob_low,
        json!({
            "jsonrpc": "2.0", "id": 5, "method": "task.submit",
            "params": {
                "idempotency_key": "k-task-1",
                "model": "qwen3",
                "delta": "FAST_CLAMP",
                "schedule": {"class": "interactive", "priority": 220}
            }
        }),
    )
    .await;
    let bob_tid = t_bob["result"]["task_id"].as_str().unwrap().to_string();
    assert_eq!(t_bob["result"]["effective_schedule"]["clamped"], true);
    assert_eq!(t_bob["result"]["effective_schedule"]["priority"], 80);
    assert_eq!(t_bob["result"]["effective_schedule"]["class"], "batch");

    let t_bob_retry = call_inproc(
        &state,
        &bob_low,
        json!({
            "jsonrpc": "2.0", "id": 6, "method": "task.submit",
            "params": {"idempotency_key": "k-task-1", "model": "qwen3", "delta": "FAST_CLAMP"}
        }),
    )
    .await;
    assert_eq!(t_bob_retry["result"]["task_id"], bob_tid);
    assert_eq!(t_bob_retry["result"]["deduplicated"], true);

    tokio::time::sleep(Duration::from_millis(80)).await;
    let expired = call_inproc(
        &state,
        &bob_low,
        json!({"jsonrpc": "2.0", "id": 7, "method": "task.attach", "params": {"task_id": bob_tid, "after_seq": 0}}),
    )
    .await;
    assert_eq!(expired["error"]["code"], -32013);
    let earliest = expired["error"]["data"]["earliest_seq"].as_u64().unwrap();
    assert!(earliest >= 2);
    let ok_attach = call_inproc(
        &state,
        &bob_low,
        json!({"jsonrpc": "2.0", "id": 8, "method": "task.attach", "params": {"task_id": bob_tid, "after_seq": earliest - 1}}),
    )
    .await;
    assert_eq!(ok_attach["result"]["state"], "completed");

    // 4. Open `all` group does NOT prematurely satisfy before `group.seal`, rejects late submit with -32014
    let g_open = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 9, "method": "group.create", "params": {"policy": "all", "shared_ctx_id": alice_ctx}}),
    )
    .await;
    let g_open_id = g_open["result"]["group_id"].as_str().unwrap().to_string();
    assert_eq!(g_open["result"]["sealed"], false);

    let _ = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 10, "method": "task.submit", "params": {"group_id": g_open_id, "delta": "PART1"}}),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(60)).await;
    let gst_unsealed = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 11, "method": "group.status", "params": {"group_id": g_open_id}}),
    )
    .await;
    assert_eq!(gst_unsealed["result"]["completed"], 1);
    assert_eq!(
        gst_unsealed["result"]["satisfied"], false,
        "unsealed `all` group must NOT satisfy prematurely"
    );

    let sealed = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 12, "method": "group.seal", "params": {"group_id": g_open_id}}),
    )
    .await;
    assert_eq!(sealed["result"]["state"], "satisfied");

    let late = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 13, "method": "task.submit", "params": {"group_id": g_open_id, "delta": "LATE"}}),
    )
    .await;
    assert_eq!(late["error"]["code"], -32014);

    // 5. Impossible quorum (`quorum: 2`, `expected_members: 2`) -> 1 failure fails group & cancels slow sibling
    let g_q = call_inproc(
        &state,
        &alice,
        json!({
            "jsonrpc": "2.0", "id": 14, "method": "group.create",
            "params": {"policy": {"quorum": 2}, "expected_members": 2, "shared_ctx_id": alice_ctx}
        }),
    )
    .await;
    let gq_id = g_q["result"]["group_id"].as_str().unwrap().to_string();
    let _ = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 15, "method": "task.submit", "params": {"group_id": gq_id, "delta": "SLOW_BRANCH"}}),
    )
    .await;
    let _ = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 16, "method": "task.submit", "params": {"group_id": gq_id, "delta": "FAIL_BRANCH"}}),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(120)).await;
    let gq_st = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 17, "method": "group.status", "params": {"group_id": gq_id}}),
    )
    .await;
    assert_eq!(gq_st["result"]["state"], "failed");
    assert_eq!(gq_st["result"]["cancelled"], 1);

    // 6. Real UDS listener (`0600`, SO_PEERCRED) round-trip
    let tmp = tempfile::tempdir().unwrap();
    let sock_path = tmp.path().join("oasp.sock");
    spawn_oasp_uds_listener(sock_path.clone(), state.clone()).unwrap();
    let stream = tokio::net::UnixStream::connect(&sock_path).await.unwrap();
    let (r, mut w) = stream.into_split();
    let mut reader = BufReader::new(r).lines();
    let req_line = json!({"jsonrpc": "2.0", "id": 99, "method": "oasp/hello", "params": {"telemetry": {"engine_state_interval_ms": 0}}}).to_string() + "\n";
    w.write_all(req_line.as_bytes()).await.unwrap();
    let raw = reader.next_line().await.unwrap().unwrap();
    let uds_hello: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(uds_hello["result"]["protocol"], "oasp/1.0-draft");
    assert!(uds_hello["result"]["principal_id"]
        .as_str()
        .unwrap()
        .starts_with("unix:uid:"));

    drop(w);
    drop(reader);
    drop(state);
    worker.abort();
}

#[tokio::test]
async fn oasp_multimodal_asr_tts_and_cluster_loading_model_events() {
    use crate::cluster::node_agent::{
        build_node_agent_router, MemoryTelemetry, NodeAgentConfig, NodeAgentRuntime,
        StartWorkerRequest, WorkerHandle, WorkerInfo,
    };
    use crate::cluster::policy::{ClusterConfig, ClusterMode, ModelPolicy, NodeConfig};
    use crate::cluster::ClusterScheduler;
    use crate::types::TranscriptionResponse;

    let (tx, mut rx) = mpsc::channel::<InferenceRequest>(32);
    let worker = tokio::spawn(async move {
        while let Some(req) = rx.recv().await {
            match req {
                InferenceRequest::Transcribe {
                    request,
                    response_tx,
                    ..
                } => {
                    let _ = response_tx.send(Ok(TranscriptionResponse {
                        text: format!("transcript:{}", request.file),
                        language: request.language.or(Some("en".into())),
                        duration: Some(1.25),
                    }));
                }
                InferenceRequest::Qwen3Tts(TtsRequest::Speech {
                    request,
                    response_tx,
                }) => {
                    let wav = format!("RIFF-MOCK-TTS:{}", request.input).into_bytes();
                    let _ = response_tx.send(Ok(wav));
                }
                InferenceRequest::Qwen3Tts(TtsRequest::SpeechClone {
                    request,
                    response_tx,
                }) => {
                    let wav = format!(
                        "RIFF-MOCK-CLONE:{}:{}",
                        request.input,
                        request.reference_audio.len()
                    )
                    .into_bytes();
                    let _ = response_tx.send(Ok(wav));
                }
                _ => {}
            }
        }
    });

    let agent_port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let node_rt = Arc::new(NodeAgentRuntime::with_hooks(
        NodeAgentConfig {
            node_id: "ms004".into(),
            advertise_host: "127.0.0.1".into(),
            port_range_start: 0,
            port_range_end: 0,
            total_mem_gb: Some(256.0),
            hard_wired_gb: 200.0,
            token: None,
        },
        Arc::new(|workers: &[WorkerInfo]| {
            let extra: f64 = workers.iter().map(|w| w.est_wired_gb).sum();
            MemoryTelemetry {
                total_gb: 256.0,
                wired_gb: 115.5 + extra,
                active_gb: 40.0,
                free_reclaimable_gb: 90.0 - extra,
                ..MemoryTelemetry::default()
            }
        }),
        Some(Arc::new(
            |_wid: String, port: u16, _req: StartWorkerRequest| {
                Box::pin(async move {
                    let (stop_tx, stop_rx) = oneshot::channel::<()>();
                    #[handler]
                    async fn h_ok(res: &mut Response) {
                        res.render(Json(json!({"status": "ok"})));
                    }
                    #[handler]
                    async fn h_resp(res: &mut Response) {
                        let ev1 = json!({"type": "response.output_text.delta", "delta": "hello from cold qwen4"});
                        let ev2 = json!({
                            "type": "response.completed",
                            "response": {
                                "id": "resp_qwen4_1",
                                "object": "response",
                                "status": "completed",
                                "model": "Qwen4-35B-A3B",
                                "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello from cold qwen4"}]}],
                                "usage": {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17, "kv_tier": "l1"}
                            }
                        });
                        res.headers_mut().insert(
                            salvo::http::header::CONTENT_TYPE,
                            "text/event-stream".parse().unwrap(),
                        );
                        res.write_body(format!("data: {ev1}\n\ndata: {ev2}\n\ndata: [DONE]\n\n"))
                            .ok();
                    }
                    let router = Router::new()
                        .push(Router::with_path("health").get(h_ok))
                        .push(Router::with_path("v1/responses").post(h_resp));
                    let join = tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(80)).await;
                        let acceptor =
                            TcpListener::new(format!("127.0.0.1:{port}")).bind().await;
                        let server = Server::new(acceptor);
                        tokio::select! {
                            _ = server.serve(router) => {}
                            _ = stop_rx => {}
                        }
                    });
                    Ok((
                        WorkerHandle::InProcess {
                            stop_tx: Some(stop_tx),
                            join,
                        },
                        None,
                    ))
                })
            },
        )),
    ));
    let agent_router = build_node_agent_router(node_rt);
    let agent_acc = TcpListener::new(format!("127.0.0.1:{agent_port}"))
        .bind()
        .await;
    let agent_task = tokio::spawn(async move {
        Server::new(agent_acc).serve(agent_router).await;
    });
    tokio::time::sleep(Duration::from_millis(25)).await;

    let cluster_cfg = ClusterConfig {
        mode: ClusterMode::ModeA,
        nodes: vec![NodeConfig {
            node_id: "ms004".into(),
            agent_url: format!("http://127.0.0.1:{agent_port}"),
            worker_host: Some("127.0.0.1".into()),
            total_mem_gb: 256.0,
            soft_wired_gb: None,
            hard_wired_gb: None,
            port_range_start: 8014,
            port_range_end: 8080,
            token: None,
            roles: vec![],
            dedicated_elastic: false,
            preference_penalty_gb: 0.0,
        }],
        models: vec![ModelPolicy {
            model_id: "Qwen4-35B-A3B".into(),
            enabled: true,
            aliases: vec![],
            modality: "llm".into(),
            endpoints: vec![],
            pinned: false,
            min_replicas: 0,
            max_replicas: 1,
            idle_ttl_secs: 600,
            min_resident_secs: 120,
            est_wired_gb: 24.0,
            tp_size: 1,
            launch_cmd: vec!["mock".into()],
            launch_env: HashMap::new(),
            health_path: "/health".into(),
            startup_timeout_secs: 10,
            max_slots: 8,
            scale_out_queue_depth: None,
            scale_out_sustain_ms: None,
            preferred_nodes: vec!["ms004".into()],
            allowed_nodes: vec![],
            static_upstreams: vec![],
            is_primary_distributed: false,
            local_in_process: false,
            max_model_len: None,
            max_output_tokens: None,
            supported_arch: vec![],
            latency_class: None,
            kdn_profile_id: None,
            vision: false,
        }],
        ..ClusterConfig::default()
    };
    let sched = ClusterScheduler::new(cluster_cfg);
    sched.refresh_node_telemetry().await;

    let mut state = test_state(tx, 64);
    state.cluster = Some(sched.clone());
    let alice = PrincipalContext::for_principal("tenant:alice", true, 255);

    let hello = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 1, "method": "oasp/hello", "params": {"telemetry": {"engine_state_interval_ms": 0}}}),
    )
    .await;
    let models = hello["result"]["models"].as_array().unwrap();
    let qwen_m = models.iter().find(|m| m["id"] == "Qwen4-35B-A3B").unwrap();
    assert_eq!(qwen_m["state"], "cold");

    let (out_tx, mut out_rx) = mpsc::unbounded_channel();
    let mut push_h = None;
    handle_oasp_frame(
        &json!({
            "jsonrpc": "2.0", "id": 10, "method": "task.submit",
            "params": {"modality": "asr", "model": "qwen3-asr", "file": "ZmFrZV9hdWRpbw==", "language": "en"}
        })
        .to_string(),
        &state,
        &alice,
        &out_tx,
        &mut push_h,
    )
    .await;
    let mut saw_asr_completed = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && !saw_asr_completed {
        if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), out_rx.recv()).await
        {
            let v: Value = serde_json::from_str(&raw).unwrap();
            if v.pointer("/params/type") == Some(&json!("task.completed"))
                && v.pointer("/params/modality") == Some(&json!("asr"))
            {
                assert_eq!(v["params"]["text"], "transcript:ZmFrZV9hdWRpbw==");
                saw_asr_completed = true;
            }
        }
    }
    assert!(saw_asr_completed, "expected OASP ASR task.completed event");

    handle_oasp_frame(
        &json!({
            "jsonrpc": "2.0", "id": 11, "method": "task.submit",
            "params": {"modality": "tts", "model": "qwen3-tts", "text": "Hello cluster!", "voice": "vivian"}
        })
        .to_string(),
        &state,
        &alice,
        &out_tx,
        &mut push_h,
    )
    .await;
    let mut saw_tts_completed = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && !saw_tts_completed {
        if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), out_rx.recv()).await
        {
            let v: Value = serde_json::from_str(&raw).unwrap();
            if v.pointer("/params/type") == Some(&json!("task.completed"))
                && v.pointer("/params/modality") == Some(&json!("tts"))
            {
                let b64 = v["params"]["output"][0]["audio_base64"].as_str().unwrap();
                let decoded = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
                assert_eq!(decoded, b"RIFF-MOCK-TTS:Hello cluster!");
                saw_tts_completed = true;
            }
        }
    }
    assert!(saw_tts_completed, "expected OASP TTS task.completed event");

    let ref_b64 = base64::engine::general_purpose::STANDARD.encode(b"FAKE_REF_WAV_BYTES");
    handle_oasp_frame(
        &json!({
            "jsonrpc": "2.0", "id": 12, "method": "task.submit",
            "params": {"modality": "tts", "text": "Cloned voice", "reference_audio": ref_b64}
        })
        .to_string(),
        &state,
        &alice,
        &out_tx,
        &mut push_h,
    )
    .await;
    let mut saw_clone_completed = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && !saw_clone_completed {
        if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), out_rx.recv()).await
        {
            let v: Value = serde_json::from_str(&raw).unwrap();
            if v.pointer("/params/type") == Some(&json!("task.completed"))
                && v.pointer("/params/modality") == Some(&json!("tts"))
            {
                let b64 = v["params"]["output"][0]["audio_base64"].as_str().unwrap();
                let decoded = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
                assert_eq!(decoded, b"RIFF-MOCK-CLONE:Cloned voice:18");
                saw_clone_completed = true;
            }
        }
    }
    assert!(
        saw_clone_completed,
        "expected OASP TTS clone task.completed event"
    );

    handle_oasp_frame(
        &json!({
            "jsonrpc": "2.0", "id": 13, "method": "task.submit",
            "params": {"modality": "llm", "model": "Qwen4-35B-A3B", "delta": "Wake up cold model"}
        })
        .to_string(),
        &state,
        &alice,
        &out_tx,
        &mut push_h,
    )
    .await;
    let mut saw_loading_model = false;
    let mut output_ctx_id: Option<String> = None;
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && output_ctx_id.is_none() {
        if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(200), out_rx.recv()).await
        {
            let v: Value = serde_json::from_str(&raw).unwrap();
            if v.pointer("/params/type") == Some(&json!("task.queued"))
                && v.pointer("/params/reason") == Some(&json!("loading_model"))
            {
                saw_loading_model = true;
            }
            if v.pointer("/params/type") == Some(&json!("task.completed"))
                && v.pointer("/params/output_ctx_id")
                    .and_then(Value::as_str)
                    .is_some()
            {
                output_ctx_id = v["params"]["output_ctx_id"].as_str().map(str::to_string);
            }
        }
    }
    assert!(
        saw_loading_model,
        "expected OASP task.queued reason=loading_model event"
    );
    let cid = output_ctx_id.expect("expected output_ctx_id from cold Qwen4 task");

    let pin_res = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 14, "method": "ctx.pin", "params": {"ctx_id": cid, "ttl_ms": 60000}}),
    )
    .await;
    assert_eq!(pin_res["result"]["ok"], true);
    let ev_while_pinned = sched.run_maintenance_sweep(true).await;
    assert!(
        ev_while_pinned.is_empty(),
        "pinned OASP ctx must block idle eviction"
    );

    let unpin_res = call_inproc(
        &state,
        &alice,
        json!({"jsonrpc": "2.0", "id": 15, "method": "ctx.unpin", "params": {"ctx_id": cid}}),
    )
    .await;
    assert_eq!(unpin_res["result"]["ok"], true);
    let ev_after_unpin = sched.run_maintenance_sweep(true).await;
    assert_eq!(
        ev_after_unpin.len(),
        1,
        "unpinned replica should evict cleanly"
    );

    if let Some(h) = push_h {
        h.abort();
    }
    agent_task.abort();
    worker.abort();
}

/// Live end-to-end interoperability test using the real [`oasp_sdk::OaspClient`] crate
/// over Unix Domain Socket to guarantee 100% wire alignment on every primitive & error code.
#[tokio::test]
async fn oasp_sdk_rs_client_end_to_end_wire_parity() {
    use oasp_sdk::{
        CtxForkParams, CtxHintParams, CtxHintState, CtxPinParams, GenerationParams,
        GroupCreateParams, GroupPolicy, HelloParams, KvTier, Modality, OaspClient, OaspEndpoint,
        TaskSubmitParams, WarmMode,
    };

    let (tx, mut rx) = mpsc::channel::<InferenceRequest>(32);
    let worker = tokio::spawn(async move {
        while let Some(req) = rx.recv().await {
            if let InferenceRequest::Chat {
                request,
                response_tx,
            } = req
            {
                let last = request
                    .messages
                    .last()
                    .and_then(|m| m.content.as_ref())
                    .map(|c| c.as_text().to_string())
                    .unwrap_or_default();
                if last.contains("TOO_LONG") {
                    let _ = response_tx.send(Err(eyre::eyre!(
                        "context_window_exceeded: prompt exceeds maximum context length"
                    )));
                    continue;
                }
                let resp = ChatCompletionResponse {
                    id: "chatcmpl-sdk".into(),
                    object: "chat.completion".into(),
                    created: 1,
                    model: request.model,
                    choices: vec![ChatChoice {
                        index: 0,
                        message: ChatMessage {
                            role: "assistant".into(),
                            content: Some(MessageContent::Text(format!("sdk-ok:{last}"))),
                            reasoning_content: None,
                            tool_calls: None,
                            tool_call_id: None,
                        },
                        finish_reason: "stop".into(),
                    }],
                    usage: ChatUsage {
                        prompt_tokens: 20,
                        completion_tokens: 4,
                        total_tokens: 24,
                    },
                };
                let _ = response_tx.send(Ok(resp));
            }
        }
    });

    let state = test_state(tx, 64);
    let tmp = tempfile::tempdir().unwrap();
    let sock_path = tmp.path().join("oasp-sdk-test.sock");
    spawn_oasp_uds_listener(sock_path.clone(), state.clone()).unwrap();

    let endpoint = OaspEndpoint::UnixSocket { path: sock_path };
    let client = OaspClient::connect(endpoint, HelloParams::default())
        .await
        .expect("oasp-sdk client connects cleanly over UDS");

    // 1. engine/state.get decodes cleanly into oasp_sdk::EngineState
    let eng = client.engine_state().await.unwrap();
    assert!(!eng.effective_replicas().is_empty());

    // 2. ctx.fork -> ctx.inspect -> ctx.pin -> ctx.hint -> ctx.unpin -> ctx.drop
    let forked = client
        .ctx_fork(CtxForkParams {
            model: Some("DeepSeek-V4.1-Flash".into()),
            items: Some(vec![json!({"role": "user", "content": "shared system prompt"})]),
            warm: Some(WarmMode::Eager),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(forked.tier, Some(KvTier::L1));

    let inspected = client.ctx_inspect(&forked.ctx_id).await.unwrap();
    assert_eq!(inspected.ctx_id, forked.ctx_id);

    let pinned = client
        .ctx_pin(CtxPinParams {
            ctx_id: forked.ctx_id.clone(),
            tier: Some(KvTier::L1),
            ttl_ms: Some(30_000),
        })
        .await
        .unwrap();
    assert!(pinned.ok);

    let hinted = client
        .ctx_hint(CtxHintParams {
            ctx_id: forked.ctx_id.clone(),
            state: CtxHintState::ToolWait,
            eta_ms: Some(500),
            target_tier: None,
        })
        .await
        .unwrap();
    assert!(hinted.ok);
    assert_eq!(hinted.current_tier, Some(KvTier::L15));

    let unpinned = client.ctx_unpin(&forked.ctx_id).await.unwrap();
    assert!(unpinned.ok);

    // 3. task.submit with Modality::Vlm completes cleanly with typed TaskEvent
    let mut handle = client
        .task_submit(TaskSubmitParams {
            modality: Some(Modality::Vlm),
            model: Some("DeepSeek-V4.1-Flash".into()),
            ctx_id: Some(forked.ctx_id.clone()),
            delta: Some(json!("describe this chart")),
            ..Default::default()
        })
        .await
        .unwrap();
    let terminal = handle.events.wait_terminal().await.unwrap();
    assert_eq!(terminal.event_type, "task.completed");
    assert_eq!(terminal.completed_text(), "sdk-ok:describe this chart");

    // 4. §13 Error parity: invalid output_constraint returns -32031 ConstraintInvalid
    let bad_constraint = client
        .task_submit(TaskSubmitParams {
            model: Some("DeepSeek-V4.1-Flash".into()),
            delta: Some(json!("hi")),
            generation: Some(GenerationParams {
                output_constraint: Some(json!({"type": "json_schema"})), // missing schema object!
                ..Default::default()
            }),
            ..Default::default()
        })
        .await;
    assert!(bad_constraint.is_err());
    assert!(bad_constraint.err().unwrap().is_constraint_invalid());

    // 5. §13 Error parity: context window exceeded maps to -32022 ContextLengthExceeded
    let mut long_handle = client
        .task_submit(TaskSubmitParams {
            model: Some("DeepSeek-V4.1-Flash".into()),
            delta: Some(json!("TOO_LONG prompt")),
            ..Default::default()
        })
        .await
        .unwrap();
    let long_term = long_handle.events.wait_terminal().await.unwrap();
    assert_eq!(long_term.event_type, "task.failed");
    assert!(
        long_term.is_context_length_exceeded(),
        "expected -32022 ContextLengthExceeded on task.failed, got: {long_term:?}"
    );

    // 6. group.create(Race) + seal + status + ctx.drop
    let grp = client
        .group_create(GroupCreateParams::new(GroupPolicy::Race))
        .await
        .unwrap();
    let sealed = client.group_seal(&grp.group_id).await.unwrap();
    assert!(sealed.sealed);
    let dropped = client.ctx_drop(&forked.ctx_id, true).await.unwrap();
    assert!(dropped.deleted);

    // 7. Generic OASP semantic boundaries + anchor RPC lifecycle (ctx.fork -> ctx.anchors -> prefetch -> drop)
    let sem_fork = client
        .ctx_fork(oasp_sdk::CtxForkParams {
            model: Some("DeepSeek-V4.1-Flash".into()),
            warm: Some(WarmMode::None),
            semantic_boundaries: Some(vec![
                oasp_sdk::SemanticBoundary::immutable_prefix("repo_base_v1", 2048),
                oasp_sdk::SemanticBoundary::branch_point("plan_branch_1", 2560),
            ]),
            semantic_auto: Some(oasp_sdk::SemanticAutoConfig::default_agentic()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(sem_fork.anchors.len(), 2);
    let listed = client.ctx_anchors(Some(&sem_fork.ctx_id)).await.unwrap();
    assert_eq!(listed.anchors.len(), 2);
    assert_eq!(listed.anchors[0].boundary_id, "repo_base_v1");

    // Forking directly by boundary_id (`parent_ctx_id: "repo_base_v1"`) resolves to the owning ctx!
    let child_by_anchor = client
        .ctx_fork(oasp_sdk::CtxForkParams {
            parent_ctx_id: Some("repo_base_v1".into()),
            warm: Some(WarmMode::None),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        child_by_anchor.parent_ctx_id.as_deref(),
        Some(sem_fork.ctx_id.as_str())
    );

    let prefetched = client
        .ctx_anchor_prefetch(oasp_sdk::CtxAnchorPrefetchParams {
            boundary_id: Some("repo_base_v1".into()),
            target_tier: Some(oasp_sdk::KvTier::L1),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(prefetched.ok);

    let dropped_anchor = client
        .ctx_anchor_drop(oasp_sdk::CtxAnchorDropParams {
            boundary_id: "repo_base_v1".into(),
            unpin: true,
        })
        .await
        .unwrap();
    assert!(dropped_anchor.ok && dropped_anchor.deleted);

    worker.abort();
}

#[tokio::test]
async fn oasp_http_async_jobs_share_task_id_with_ws_and_support_idempotency_acl_cancel() {
    use salvo::conn::Acceptor;

    assert_eq!(crate::handlers::video::magi2_generate_timeout_secs(), 2400);

    let (tx, mut rx) = mpsc::channel::<InferenceRequest>(32);
    let worker = tokio::spawn(async move {
        while let Some(req) = rx.recv().await {
            if let InferenceRequest::Chat {
                request,
                response_tx,
            } = req
            {
                tokio::spawn(async move {
                    let last = request
                        .messages
                        .last()
                        .and_then(|m| m.content.as_ref())
                        .map(|c| c.as_text().to_string())
                        .unwrap_or_default();
                    if last.contains("SLOW_CANCEL") {
                        tokio::time::sleep(Duration::from_secs(30)).await;
                    }
                    let _ = response_tx.send(Ok(ChatCompletionResponse {
                        id: "chatcmpl-http-test".into(),
                        object: "chat.completion".into(),
                        created: 1,
                        model: request.model,
                        choices: vec![ChatChoice {
                            index: 0,
                            message: ChatMessage {
                                role: "assistant".into(),
                                content: Some(MessageContent::Text(format!("reply:{last}"))),
                                reasoning_content: None,
                                tool_calls: None,
                                tool_call_id: None,
                            },
                            finish_reason: "stop".into(),
                        }],
                        usage: ChatUsage {
                            prompt_tokens: 4,
                            completion_tokens: 3,
                            total_tokens: 7,
                        },
                    }));
                });
            }
        }
    });

    let state = test_state(tx, 64);
    let router = crate::router::build_router(state.clone());
    let acceptor = salvo::conn::TcpListener::new("127.0.0.1:0").bind().await;
    let addr = acceptor
        .holdings()
        .first()
        .expect("bound holding")
        .local_addr
        .clone()
        .into_std()
        .expect("std socket addr");
    let base = format!("http://{addr}");
    let srv = tokio::spawn(async move {
        Server::new(acceptor).serve(router).await;
    });
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();

    // 1. Submit via OASP RPC (same path as /v1/oasp/ws) and poll the SAME task_id over HTTP!
    let ws_principal = PrincipalContext::local_default();
    let ws_sub = call_inproc(
        &state,
        &ws_principal,
        json!({
            "jsonrpc": "2.0",
            "id": "ws-1",
            "method": "task.submit",
            "params": {
                "modality": "llm",
                "model": "test-llm",
                "input": "hello-from-ws"
            }
        }),
    )
    .await;
    let ws_tid = ws_sub["result"]["task_id"]
        .as_str()
        .expect("ws task_id")
        .to_string();

    // Poll via GET /v1/oasp/tasks/{id} until completed
    let mut completed_snap = Value::Null;
    for _ in 0..40 {
        let resp = http
            .get(format!("{base}/v1/oasp/tasks/{ws_tid}"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status().as_u16(), 200);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["id"], ws_tid);
        assert_eq!(body["task_id"], ws_tid);
        assert_eq!(body["object"], "oasp.task");
        if body["status"] == "completed" {
            completed_snap = body;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert_eq!(completed_snap["status"], "completed");
    assert!(completed_snap["latest_seq"].as_u64().unwrap_or(0) >= 2);
    // Same WS task_id is also queryable via GET /v1/videos/{id} (shared OaspRuntime!)
    let video_lookup = http
        .get(format!("{base}/v1/videos/{ws_tid}"))
        .send()
        .await
        .unwrap();
    assert_eq!(video_lookup.status().as_u16(), 200);
    let v_body: Value = video_lookup.json().await.unwrap();
    assert_eq!(v_body["id"], ws_tid);
    assert_eq!(v_body["status"], "completed");

    // Incremental after_seq query returns empty events when caught up
    let latest = completed_snap["latest_seq"].as_u64().unwrap();
    let delta_body: Value = http
        .get(format!(
            "{base}/v1/oasp/tasks/{ws_tid}?after_seq={latest}"
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(delta_body["events"].as_array().unwrap().len(), 0);

    // 2. Submit async task over HTTP POST /v1/oasp/tasks with Idempotency-Key + ACL
    let sub1 = http
        .post(format!("{base}/v1/oasp/tasks"))
        .header("x-ominix-principal", "alice")
        .header("idempotency-key", "idem-http-1")
        .json(&json!({
            "modality": "llm",
            "model": "test-llm",
            "input": "SLOW_CANCEL job"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sub1.status().as_u16(), 202);
    let j1: Value = sub1.json().await.unwrap();
    let http_tid = j1["task_id"].as_str().expect("http task_id").to_string();
    assert_eq!(j1["id"], http_tid);
    assert_eq!(j1["poll_url"], format!("/v1/oasp/tasks/{http_tid}"));

    // Duplicate POST with same Idempotency-Key returns same task_id!
    let sub2 = http
        .post(format!("{base}/v1/oasp/tasks"))
        .header("x-ominix-principal", "alice")
        .header("idempotency-key", "idem-http-1")
        .json(&json!({
            "modality": "llm",
            "model": "test-llm",
            "input": "SLOW_CANCEL job"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sub2.status().as_u16(), 202);
    let j2: Value = sub2.json().await.unwrap();
    assert_eq!(j2["task_id"], http_tid);

    // Bob cannot read Alice's task (403 Forbidden)
    let forbidden = http
        .get(format!("{base}/v1/oasp/tasks/{http_tid}"))
        .header("x-ominix-principal", "bob")
        .send()
        .await
        .unwrap();
    assert_eq!(forbidden.status().as_u16(), 403);

    // Alice cancels via DELETE /v1/oasp/tasks/{id}
    let cancel_resp = http
        .delete(format!("{base}/v1/oasp/tasks/{http_tid}"))
        .header("x-ominix-principal", "alice")
        .send()
        .await
        .unwrap();
    assert_eq!(cancel_resp.status().as_u16(), 200);
    let cancel_body: Value = cancel_resp.json().await.unwrap();
    assert_eq!(cancel_body["status"], "cancelled");
    assert_eq!(cancel_body["cancelled"], true);

    // Unknown task_id -> 404 Not Found on /v1/videos/{id}
    let nf_v = http
        .get(format!("{base}/v1/videos/tsk_does_not_exist"))
        .send()
        .await
        .unwrap();
    assert_eq!(nf_v.status().as_u16(), 404);

    // 3. POST /v1/videos returns 202 Accepted with video.job object & forwards MAGI-2 fields
    let v_sub = http
        .post(format!("{base}/v1/videos"))
        .header("x-ominix-class", "batch")
        .json(&json!({
            "model": "magi-2",
            "prompt": "test native 720p",
            "resolution": "720p",
            "seconds": 8
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(v_sub.status().as_u16(), 202);
    let v_admit: Value = v_sub.json().await.unwrap();
    let v_tid = v_admit["task_id"].as_str().expect("video task_id").to_string();
    assert_eq!(v_admit["object"], "video.job");
    assert_eq!(v_admit["modality"], "video");
    assert_eq!(v_admit["model"], "magi-2");
    assert_eq!(v_admit["replica_id"], "magi2-nvfp4-ep4");
    assert_eq!(v_admit["effective_schedule"]["class"], "batch");
    assert_eq!(v_admit["poll_url"], format!("/v1/videos/{v_tid}"));

    // 4. POST /v1/videos/generations with `"async": true` delegates cleanly to async video job
    let vg_async = http
        .post(format!("{base}/v1/videos/generations"))
        .json(&json!({
            "model": "magi-2",
            "prompt": "test async flag",
            "async": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(vg_async.status().as_u16(), 202);
    let vg_body: Value = vg_async.json().await.unwrap();
    assert_eq!(vg_body["object"], "video.job");
    assert!(vg_body["task_id"].as_str().is_some());

    // List endpoint returns created tasks
    let list_body: Value = http
        .get(format!("{base}/v1/oasp/tasks?modality=video"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(list_body["data"].as_array().unwrap().len() >= 2);

    srv.abort();
    worker.abort();
}

use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

use tokio::sync::{broadcast, mpsc, RwLock};

use crate::backend::{KdnRouter, ModelCatalog};
use crate::cluster::{ClusterScheduler, ClusterTopologyRegistry};
use crate::download;
use crate::engines::ascend::AscendConfig;
use crate::engines::ascend_cluster::AscendClusterRouter;
use crate::engines::sglang::SglangRouter;
use crate::engines::tts_trait::TextToSpeech;
use crate::handlers::oasp::OaspRuntime;
use crate::handlers::responses::ResponsesUpstream;
use crate::inference::InferenceRequest;
use crate::ops::OpsEngine;
use crate::server_config::ServerConfig;
use crate::training;
use crate::types::{DownloadProgressEvent, ResponseStore, TrainingProgressEvent};

/// Application state shared across HTTP handlers
#[derive(Clone)]
pub struct AppState {
    /// Channel to send ALL inference requests (LLM, ASR, TTS, image, VLM)
    pub inference_tx: mpsc::Sender<InferenceRequest>,
    /// Channel to send training requests
    pub training_tx: mpsc::Sender<training::TrainingRequest>,
    /// Broadcast channel for training progress events (Sender is Clone)
    pub progress_tx: broadcast::Sender<TrainingProgressEvent>,
    /// Shared cancel flag for the active training task
    pub cancel_flag: training::CancelFlag,
    /// Channel to send download requests
    pub download_tx: mpsc::Sender<download::DownloadRequest>,
    /// Broadcast channel for download progress events
    pub download_progress_tx: broadcast::Sender<DownloadProgressEvent>,
    /// Shared cancel flags for active downloads
    pub download_cancel_flags: download::DownloadCancelFlags,
    /// Server config (model gatekeeper)
    pub server_config: Arc<ServerConfig>,
    /// Optional exact model-id router for the authenticated OminiX-SGLang
    /// worker-v0 boundary. Unmapped models continue to use `inference_tx`.
    pub sglang_router: Option<Arc<SglangRouter>>,
    /// Optional Huawei Ascend 8x910B / 2x8x910B `vLLM-Ascend` cluster router
    /// with sticky prefix-cache affinity, live Prometheus/NPU telemetry, mode
    /// switching, and native `OASP/1.0-draft` streaming execution.
    pub ascend_cluster: Option<Arc<AscendClusterRouter>>,
    /// Optional Ascend NPU backend configuration
    pub ascend_config: Option<Arc<AscendConfig>>,
    /// Shared TTS backend for Ascend endpoints (selected at startup via
    /// `ASCEND_TTS_TRANSPORT`: `ffi`|`subprocess`, default `subprocess`).
    /// `None` when `ascend_config` is `None`.
    ///
    /// See `ASCEND_API_BRIDGE_CONTRACT.md` §5 B3.3.
    pub ascend_tts_backend: Option<Arc<dyn TextToSpeech>>,
    /// Cluster-scoped stateful Responses API anchor store (`POST /v1/responses`,
    /// `DELETE /v1/responses/{id}`, WS `/v1/responses`, and `/v1/ominix/ws`).
    pub response_store: Arc<RwLock<ResponseStore>>,
    /// Optional upstream Responses backend (e.g. an OminiX DS4F cluster at
    /// `OMINIX_RESPONSES_UPSTREAM_URL`).
    pub responses_upstream: Option<Arc<ResponsesUpstream>>,
    /// Number of currently in-flight Responses requests (for `engine/state` telemetry).
    pub active_responses: Arc<AtomicUsize>,
    /// Cluster-scoped OASP/1.0 runtime (Context trees, Tasks, Groups) shared across UDS & WS.
    pub oasp_runtime: Arc<OaspRuntime>,
    /// Optional ADR 0005 cluster placement & dynamic multi-model load/evict scheduler
    /// (enabled via `OMINIX_CLUSTER_CONFIG`).
    pub cluster: Option<Arc<ClusterScheduler>>,
    /// Unified v2 multi-model / multi-modal catalog (merges config, `/health`, `/v1/models`, and disk inventory).
    pub model_catalog: Arc<ModelCatalog>,
    /// Unified v2 health-aware KV-directory router (merges Ascend, MLX, and SGLang/CUDA backends).
    pub kdn_router: Arc<KdnRouter>,
    /// Dynamic global node & topology registry (Discovery, Join, Heartbeat, Cordon, Drain, Leave).
    pub topology_registry: Arc<ClusterTopologyRegistry>,
    /// Versioned v2 Ops Control Plane engine (telemetry, incidents, approvals, audit, `octos` OpsLoop).
    pub ops: Arc<OpsEngine>,
}

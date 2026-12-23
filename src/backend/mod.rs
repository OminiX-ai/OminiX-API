//! Unified Inference Backend abstraction, dynamic `/health` topology discovery,
//! and Multi-Model / Multi-Modal `ModelCatalog` (OminiX-API v2 Phase 1).

pub mod capabilities;
pub mod catalog;
pub mod kdn_prefill;
pub mod kdn_router;
pub mod traits;

#[allow(unused_imports)]
pub use capabilities::{
    ArchKind, BackendCapabilities, BackendRole, DiscoveredHealth, LatencyClass, ModelModality,
    ParallelTopology, extract_model_capabilities_from_models_json, probe_backend_health,
    probe_backend_models,
};
#[allow(unused_imports)]
pub use catalog::{
    CoLocationBudget, ModelCatalog, ModelCatalogEntry, ModelLifecycleState,
};
#[allow(unused_imports)]
pub use kdn_prefill::{
    KdnDataPlaneMetrics, KdnLinkTelemetry, KdnOrchestrationOutcome, KdnOrchestrationRequest,
    KdnPrefillOrchestrator, resolve_kv_profile, select_best_kdn_link,
};
#[allow(unused_imports)]
pub use kdn_router::{
    extract_prefix_key_from_chat, extract_prefix_key_from_oasp, extract_prefix_key_from_responses,
    fnv1a_64, select_replica, select_replica_with_pin, KdnReplicaSnapshot, KdnRouteLease,
    KdnRouteRequest, KdnRouter, KdnRouterMetrics, ReplicaRouteView, ReplicaSelection,
};
#[allow(unused_imports)]
pub use traits::{
    BackendChatResponse, BackendError, BackendHealth, BoxFuture, HttpOpenAiBackend,
    InferenceBackend, KvDirectoryEntry, KvDirectorySnapshot, LocalMlxBackend, SglangBackendAdapter,
};

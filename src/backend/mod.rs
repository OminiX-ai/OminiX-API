//! Unified Inference Backend abstraction, dynamic `/health` topology discovery,
//! and Multi-Model / Multi-Modal `ModelCatalog` (OminiX-API v2 Phase 1).

pub mod capabilities;
pub mod catalog;
pub mod kdn_router;
pub mod traits;

pub use capabilities::{
    ArchKind, BackendCapabilities, BackendRole, DiscoveredHealth, LatencyClass, ModelModality,
    ParallelTopology, extract_model_capabilities_from_models_json, probe_backend_health,
    probe_backend_models,
};
pub use catalog::{
    CoLocationBudget, ModelCatalog, ModelCatalogEntry, ModelLifecycleState,
};
pub use kdn_router::{
    KdnReplicaSnapshot, KdnRouteLease, KdnRouteRequest, KdnRouter, KdnRouterMetrics,
};
pub use traits::{
    BackendChatResponse, BackendError, BackendHealth, BoxFuture, HttpOpenAiBackend,
    InferenceBackend, KvDirectoryEntry, KvDirectorySnapshot, LocalMlxBackend, SglangBackendAdapter,
};

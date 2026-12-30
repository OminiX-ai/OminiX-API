//! Open Agentic Session Protocol (`OASP/1.0-draft`, ADR 0003) runtime and transport handlers.
//!
//! Modularized in OminiX-API v2 and aligned 100% with [`oasp_sdk`] wire types & §13 error codes:
//! - `types`     — `oasp_sdk` re-exports, `PrincipalContext`, `ContextRecord`, `GroupRecord`, `TaskRecord`
//! - `runtime`   — `OaspRuntime` state machine, bounded replay ring buffer, group evaluation, `engine/state`
//! - `ctx`       — `ctx.fork`, `ctx.inspect`, `ctx.pin`, `ctx.unpin`, `ctx.hint`, `ctx.drop`
//! - `group`     — `group.create`, `group.seal`, `group.status`, `group.cancel`
//! - `task`      — `task.submit`, `task.reprioritize`, `task.cancel`, `task.attach`
//! - `exec`      — upstream SSE (`crate::handlers::sse`), local LLM/VLM, ASR, and TTS task executors
//! - `dispatch`  — transport-agnostic `handle_oasp_frame` JSON-RPC 2.0 router
//! - `transport` — WebSocket (`/v1/oasp/ws`) + Unix Domain Socket (`unix://~/.ominix/oasp.sock`)

mod ctx;
mod dispatch;
mod exec;
mod group;
mod runtime;
mod task;
#[cfg(test)]
mod tests;
mod transport;
pub(crate) mod types;

pub use ctx::{oasp_anchor_drop_http, oasp_anchor_prefetch_http, oasp_anchors_http};
pub use dispatch::handle_oasp_frame;
#[allow(unused_imports)]
pub use oasp_sdk::{
    DEFAULT_PROFILES as OASP_SUPPORTED_PROFILES, GroupPolicy, OASP_PROTOCOL_VERSION,
};
#[allow(unused_imports)]
pub use runtime::{build_oasp_engine_state, OaspRuntime, OaspRuntimeStats, OaspTraceSummary};
pub use task::{
    oasp_task_cancel, oasp_task_get, oasp_tasks_create, oasp_tasks_list, submit_video_job_http,
    videos_cancel_job, videos_create_async, videos_get_job,
};
pub use transport::{oasp_ws, resolve_oasp_socket_path};
#[cfg(unix)]
pub use transport::spawn_oasp_uds_listener;
#[allow(unused_imports)]
pub use types::{ContextRecord, GroupRecord, PrincipalContext, TaskRecord};

//! Unified `InferenceBackend` trait and concrete adapters for HTTP OpenAI/Ascend/MLX
//! servers, OminiX-SGLang worker-v0 shims, and local in-process MLX engines.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, RwLock as StdRwLock};
use std::time::{Duration, Instant};

use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};

use crate::engines::sglang::SglangRouter;
use crate::inference::InferenceRequest;
use crate::types::ChatCompletionRequest;

use super::capabilities::{
    normalize_api_root, probe_backend_health, probe_backend_models, ArchKind, BackendCapabilities,
    BackendRole, ModelModality,
};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Single prefix-cache entry reported by `/v1/oasp/kv/directory` (aligned with `lmkdn::KvDirectoryEntry`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvDirectoryEntry {
    pub hash: String,
    pub tokens: usize,
    pub tier: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_id: Option<String>,
    #[serde(default)]
    pub wire_bytes: u64,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub last_hit_unix_ms: u64,
}

/// Snapshot of a backend replica's warm KV prefix directory (`/v1/oasp/kv/directory`),
/// interoperable with [`lmkdn::KvDirectorySnapshot`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvDirectorySnapshot {
    pub epoch: u64,
    pub count: usize,
    pub ram_entries: usize,
    pub disk_entries: usize,
    pub l3_entries: usize,
    pub max_tokens: usize,
    /// `kv_hash -> warm_score` (`tokens * 2 + tier_bonus`, where L1/L1.5 RAM > L2 NVMe > L3).
    #[serde(default)]
    pub entry_scores: HashMap<String, u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entries: Vec<KvDirectoryEntry>,
}

impl KvDirectorySnapshot {
    pub fn from_json(val: &Value) -> Self {
        // Fast path: if payload conforms to official `lmkdn::KvDirectorySnapshot`, parse directly.
        if let Ok(lmkdn_snap) = serde_json::from_value::<lmkdn::KvDirectorySnapshot>(val.clone()) {
            return Self::from_lmkdn(&lmkdn_snap);
        }

        let epoch = val.get("epoch").and_then(Value::as_u64).unwrap_or(0);
        let mut entry_scores = HashMap::new();
        let mut entries = Vec::new();
        let mut ram_entries = 0usize;
        let mut disk_entries = 0usize;
        let mut l3_entries = 0usize;
        let mut max_tokens = 0usize;

        if let Some(arr) = val.get("entries").and_then(Value::as_array) {
            for e in arr {
                let Some(h) = e
                    .get("hash")
                    .or_else(|| e.get("chunk_id"))
                    .and_then(Value::as_str)
                else {
                    continue;
                };
                let toks = e
                    .get("tokens")
                    .or_else(|| e.get("prefix_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let tier = e
                    .get("tier")
                    .and_then(Value::as_str)
                    .unwrap_or("l2")
                    .to_string();
                let tier_low = tier.to_ascii_lowercase();
                let tier_bonus = if tier_low.contains("l1") || tier_low.contains("ram") || tier_low.contains("hbm") {
                    ram_entries += 1;
                    1u64
                } else if tier_low.contains("l3") || tier_low.contains("s3") || tier_low.contains("object") {
                    l3_entries += 1;
                    0u64
                } else {
                    disk_entries += 1;
                    0u64
                };
                max_tokens = max_tokens.max(toks);
                entry_scores.insert(h.to_string(), (toks as u64).saturating_mul(2) + tier_bonus);
                entries.push(KvDirectoryEntry {
                    hash: h.to_string(),
                    tokens: toks,
                    tier,
                    model_id: e.get("model_id").and_then(Value::as_str).map(str::to_string),
                    profile_id: e.get("profile_id").and_then(Value::as_str).map(str::to_string),
                    wire_bytes: e.get("wire_bytes").and_then(Value::as_u64).unwrap_or(0),
                    pinned: e.get("pinned").and_then(Value::as_bool).unwrap_or(false),
                    last_hit_unix_ms: e.get("last_hit_unix_ms").and_then(Value::as_u64).unwrap_or(0),
                });
            }
        }
        let count = val
            .get("count")
            .and_then(Value::as_u64)
            .map(|c| c as usize)
            .unwrap_or(entry_scores.len());

        Self {
            epoch,
            count,
            ram_entries,
            disk_entries,
            l3_entries,
            max_tokens,
            entry_scores,
            entries,
        }
    }

    /// Convert an official [`lmkdn::KvDirectorySnapshot`] into the router's indexed directory view.
    pub fn from_lmkdn(snap: &lmkdn::KvDirectorySnapshot) -> Self {
        let mut entry_scores = HashMap::with_capacity(snap.entries.len());
        let mut entries = Vec::with_capacity(snap.entries.len());
        let mut ram_entries = 0usize;
        let mut disk_entries = 0usize;
        let mut l3_entries = 0usize;
        let mut max_tokens = 0usize;

        for e in &snap.entries {
            let hash = e.chunk_id.to_hex();
            let tier_low = e.tier.to_ascii_lowercase();
            let tier_bonus = if tier_low.contains("l1") || tier_low.contains("ram") || tier_low.contains("hbm") {
                ram_entries += 1;
                1u64
            } else if tier_low.contains("l3") || tier_low.contains("s3") || tier_low.contains("object") {
                l3_entries += 1;
                0u64
            } else {
                disk_entries += 1;
                0u64
            };
            max_tokens = max_tokens.max(e.prefix_tokens);
            entry_scores.insert(
                hash.clone(),
                (e.prefix_tokens as u64).saturating_mul(2) + tier_bonus,
            );
            entries.push(KvDirectoryEntry {
                hash,
                tokens: e.prefix_tokens,
                tier: e.tier.clone(),
                model_id: Some(e.model_id.clone()),
                profile_id: Some(e.profile_id.clone()),
                wire_bytes: e.wire_bytes,
                pinned: e.pinned,
                last_hit_unix_ms: e.last_hit_unix_ms,
            });
        }

        Self {
            epoch: snap.epoch,
            count: entries.len(),
            ram_entries,
            disk_entries,
            l3_entries,
            max_tokens,
            entry_scores,
            entries,
        }
    }

    /// Export this directory snapshot as a canonical [`lmkdn::KvDirectorySnapshot`].
    pub fn to_lmkdn(
        &self,
        node_id: impl Into<String>,
        replica_id: impl Into<String>,
        default_model: &str,
        default_profile: &str,
    ) -> lmkdn::KvDirectorySnapshot {
        let generated_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let entries = self
            .entries
            .iter()
            .map(|e| {
                let chunk_id = lmkdn::ChunkId::from_hex(&e.hash)
                    .unwrap_or_else(|_| lmkdn::ChunkId(lmkdn::sha256_bytes(e.hash.as_bytes())));
                lmkdn::KvDirectoryEntry {
                    chunk_id,
                    model_id: e
                        .model_id
                        .clone()
                        .unwrap_or_else(|| default_model.to_string()),
                    profile_id: e
                        .profile_id
                        .clone()
                        .unwrap_or_else(|| default_profile.to_string()),
                    prefix_tokens: e.tokens,
                    wire_bytes: e.wire_bytes,
                    tier: e.tier.clone(),
                    pinned: e.pinned,
                    last_hit_unix_ms: e.last_hit_unix_ms,
                }
            })
            .collect();
        lmkdn::KvDirectorySnapshot {
            node_id: node_id.into(),
            replica_id: replica_id.into(),
            epoch: self.epoch,
            generated_unix_ms,
            entries,
        }
    }
}

/// Live health & load probe outcome for an `InferenceBackend`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendHealth {
    pub healthy: bool,
    pub ready: bool,
    pub active_slots: usize,
    pub max_slots: usize,
    pub waiting_count: usize,
    pub latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub discovered_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<BackendCapabilities>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Response returned by `InferenceBackend::chat_completions`.
pub enum BackendChatResponse {
    Json {
        status: u16,
        body: Value,
        content_type: Option<String>,
    },
    Stream {
        response: reqwest::Response,
    },
}

/// Unified typed backend error.
#[derive(Debug, Clone)]
pub struct BackendError {
    pub status: u16,
    pub code: String,
    pub message: String,
}

impl BackendError {
    pub fn new(status: u16, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            code: code.into(),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "backend error ({} / {}): {}", self.status, self.code, self.message)
    }
}

impl std::error::Error for BackendError {}

/// Unified inference backend trait hiding Ascend 910B, Apple Silicon MLX,
/// NVIDIA CUDA/SGLang, and local in-process runtimes behind one contract.
pub trait InferenceBackend: Send + Sync {
    fn backend_id(&self) -> &str;
    fn node_id(&self) -> &str;
    fn base_url(&self) -> Option<&str>;
    fn capabilities(&self) -> BackendCapabilities;
    fn served_models(&self) -> Vec<String>;
    fn supports_model(&self, model_id: &str) -> bool;

    fn probe_health(&self) -> BoxFuture<'_, BackendHealth>;
    fn list_models(&self) -> BoxFuture<'_, Option<Value>>;
    fn fetch_kv_directory(&self) -> BoxFuture<'_, Option<KvDirectorySnapshot>>;

    fn chat_completions(
        &self,
        raw_body: Vec<u8>,
        accept: Option<String>,
    ) -> BoxFuture<'_, Result<BackendChatResponse, BackendError>>;

    fn responses_json(&self, body: Value) -> BoxFuture<'_, Result<(u16, Value), BackendError>>;

    fn responses_sse(
        &self,
        body: Value,
    ) -> BoxFuture<'_, Result<reqwest::Response, BackendError>>;

    fn cancel_task(&self, task_id: &str) -> BoxFuture<'_, bool>;

    fn reprioritize_task(
        &self,
        task_id: &str,
        priority: u8,
        class: Option<String>,
    ) -> BoxFuture<'_, bool>;

    fn delete_response(&self, id: &str) -> BoxFuture<'_, Result<(u16, Value), BackendError>>;

    fn pin_context(&self, ctx_id: &str, ttl_ms: u64) -> BoxFuture<'_, bool> {
        let _ = (ctx_id, ttl_ms);
        Box::pin(async { false })
    }

    fn unpin_context(&self, ctx_id: &str) -> BoxFuture<'_, bool> {
        let _ = ctx_id;
        Box::pin(async { false })
    }

    /// Export canonical `LMKDN001` KV chunks from this backend (`POST /v1/oasp/kv/export`).
    fn kv_export(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        let _ = body;
        Box::pin(async {
            Err(BackendError::new(
                501,
                "kdn_unsupported",
                "backend does not support /v1/oasp/kv/export",
            ))
        })
    }

    /// Import / hydrate canonical `LMKDN001` KV chunks into this backend (`POST /v1/oasp/kv/import`).
    fn kv_import(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        let _ = body;
        Box::pin(async {
            Err(BackendError::new(
                501,
                "kdn_unsupported",
                "backend does not support /v1/oasp/kv/import",
            ))
        })
    }

    /// Pre-warm prefix KV cache on this backend without decoding (`POST /v1/oasp/warm`).
    fn oasp_warm(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        let _ = body;
        Box::pin(async {
            Err(BackendError::new(
                501,
                "kdn_unsupported",
                "backend does not support /v1/oasp/warm",
            ))
        })
    }

    /// Render + tokenize a request body using this backend's exact template and probe its live KV cache (`POST /v1/oasp/tokenize`).
    fn oasp_tokenize(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        let _ = body;
        Box::pin(async {
            Err(BackendError::new(
                501,
                "kdn_unsupported",
                "backend does not support /v1/oasp/tokenize",
            ))
        })
    }
}

// ============================================================================
// 1. HttpOpenAiBackend (Ascend 910B / MLX dsv41 & qwen4 / Mistral / vLLM / H3 / OCR)
// ============================================================================

/// Unified HTTP adapter for any OpenAI + OASP-compatible upstream engine:
/// - Ascend 910B (`dsv41-ascend-serve`, `mistral5-ascend-serve`, arbitrary 1/2/4/8+ node Pods)
/// - Apple Silicon MLX (`dsv41-serve`, `qwen4-serve`, `ominix-h3-mlx`, `ppocrv6`)
/// - NVIDIA CUDA (OminiX-CUDA, vLLM, SGLang OpenAI server)
pub struct HttpOpenAiBackend {
    id: String,
    node_id: String,
    api_root: String,
    token: Option<String>,
    client: reqwest::Client,
    models: StdRwLock<Vec<String>>,
    /// When `models` is empty, matches any model (passthrough default upstream).
    wildcard_when_empty: bool,
    caps: StdRwLock<BackendCapabilities>,
}

impl HttpOpenAiBackend {
    pub fn new(
        id: impl Into<String>,
        node_id: impl Into<String>,
        base_url: impl Into<String>,
        token: Option<String>,
        models: Vec<String>,
        wildcard_when_empty: bool,
        initial_caps: BackendCapabilities,
        client: reqwest::Client,
    ) -> Self {
        let root = normalize_api_root(&base_url.into());
        Self {
            id: id.into(),
            node_id: node_id.into(),
            api_root: root,
            token,
            client,
            models: StdRwLock::new(models),
            wildcard_when_empty,
            caps: StdRwLock::new(initial_caps),
        }
    }

    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    /// Attach a known `LMKDN-TCP-V1` data-plane socket address (e.g. `127.0.0.1:19080`).
    pub fn with_kdn_tcp_addr(self, addr: impl Into<String>) -> Self {
        if let Ok(mut guard) = self.caps.write() {
            guard.kdn_tcp_addr = Some(addr.into());
        }
        self
    }

    fn update_discovered(&self, model_id: Option<String>, new_caps: BackendCapabilities) {
        if let Ok(mut guard) = self.caps.write() {
            let prev_ctx = guard.context_window;
            let prev_out = guard.max_output_tokens;
            let prev_vision = guard.vision;
            let prev_kdn_profile = guard.kdn_profile_id.clone();
            let prev_kdn_tcp = guard.kdn_tcp_addr.clone();
            let prev_role = guard.role;
            *guard = new_caps;
            if guard.context_window.is_none() {
                guard.context_window = prev_ctx;
            }
            if guard.max_output_tokens.is_none() {
                guard.max_output_tokens = prev_out;
            }
            if guard.kdn_profile_id.is_none() {
                guard.kdn_profile_id = prev_kdn_profile;
            }
            if guard.kdn_tcp_addr.is_none() {
                guard.kdn_tcp_addr = prev_kdn_tcp;
            }
            if guard.role == BackendRole::Colocated && prev_role != BackendRole::Colocated {
                guard.role = prev_role;
            }
            if prev_vision {
                guard.vision = true;
            }
        }
        if let Some(mid) = model_id {
            if let Ok(mut mguard) = self.models.write() {
                if !mguard.iter().any(|m| m == &mid) {
                    mguard.push(mid);
                }
            }
        }
    }
}

impl InferenceBackend for HttpOpenAiBackend {
    fn backend_id(&self) -> &str {
        &self.id
    }

    fn node_id(&self) -> &str {
        &self.node_id
    }

    fn base_url(&self) -> Option<&str> {
        Some(&self.api_root)
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.caps.read().map(|g| g.clone()).unwrap_or_default()
    }

    fn served_models(&self) -> Vec<String> {
        self.models.read().map(|g| g.clone()).unwrap_or_default()
    }

    fn supports_model(&self, model_id: &str) -> bool {
        if self.wildcard_when_empty {
            return true;
        }
        let models = self.served_models();
        if models.is_empty() {
            return false;
        }
        model_id.is_empty() || models.iter().any(|m| m == model_id)
    }

    fn probe_health(&self) -> BoxFuture<'_, BackendHealth> {
        Box::pin(async move {
            let fallback_arch = self.capabilities().arch;
            let t0 = Instant::now();
            let health =
                probe_backend_health(&self.client, &self.api_root, self.token.as_deref(), fallback_arch)
                    .await;
            let Some(mut disc) = health else {
                return BackendHealth {
                    healthy: false,
                    ready: false,
                    active_slots: 0,
                    max_slots: self.capabilities().max_slots,
                    waiting_count: 0,
                    latency_ms: t0.elapsed().as_millis() as u64,
                    discovered_model: None,
                    capabilities: None,
                    detail: Some(format!("GET {}/health unreachable", self.api_root)),
                };
            };

            // Also enrich capabilities from `/v1/models` when healthy (captures vision,
            // max_model_len, max_output_tokens even if `/health` omits them).
            if disc.healthy {
                if let Some(models_val) =
                    probe_backend_models(&self.client, &self.api_root, self.token.as_deref()).await
                {
                    if let Some(items) = models_val.get("data").and_then(Value::as_array) {
                        for item in items {
                            disc.capabilities.merge_from_model_entry(item);
                            if disc.model_id.is_none() {
                                disc.model_id = item
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string);
                            }
                        }
                    }
                }
                self.update_discovered(disc.model_id.clone(), disc.capabilities.clone());
            }

            // Optional `/v1/oasp/state` probe for active_slots / waiting_count.
            let (mut active_slots, mut waiting_count, mut max_slots) =
                (0usize, 0usize, disc.capabilities.max_slots);
            if disc.healthy {
                let state_url = format!("{}/v1/oasp/state", self.api_root);
                let mut req = self
                    .client
                    .get(&state_url)
                    .timeout(Duration::from_millis(500));
                if let Some(ref tok) = self.token {
                    req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
                }
                if let Ok(resp) = req.send().await {
                    if resp.status().is_success() {
                        if let Ok(val) = resp.json::<Value>().await {
                            if let Some(a) = val.get("active_slots").and_then(Value::as_u64) {
                                active_slots = a as usize;
                            }
                            if let Some(w) = val.get("waiting_count").and_then(Value::as_u64) {
                                waiting_count = w as usize;
                            }
                            if let Some(m) = val.get("max_slots").and_then(Value::as_u64) {
                                max_slots = (m as usize).max(1);
                            }
                        }
                    }
                }
            }

            BackendHealth {
                healthy: disc.healthy,
                ready: disc.healthy,
                active_slots,
                max_slots,
                waiting_count,
                latency_ms: disc.latency_ms,
                discovered_model: disc.model_id,
                capabilities: Some(self.capabilities()),
                detail: None,
            }
        })
    }

    fn list_models(&self) -> BoxFuture<'_, Option<Value>> {
        Box::pin(async move {
            let val =
                probe_backend_models(&self.client, &self.api_root, self.token.as_deref()).await?;
            if let Some(items) = val.get("data").and_then(Value::as_array) {
                if let Ok(mut guard) = self.caps.write() {
                    for item in items {
                        guard.merge_from_model_entry(item);
                    }
                }
            }
            Some(val)
        })
    }

    fn fetch_kv_directory(&self) -> BoxFuture<'_, Option<KvDirectorySnapshot>> {
        Box::pin(async move {
            let url = format!("{}/v1/oasp/kv/directory", self.api_root);
            let mut req = self.client.get(&url).timeout(Duration::from_millis(300));
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req.send().await.ok()?;
            if !resp.status().is_success() {
                return None;
            }
            let val: Value = resp.json().await.ok()?;
            Some(KvDirectorySnapshot::from_json(&val))
        })
    }

    fn chat_completions(
        &self,
        raw_body: Vec<u8>,
        accept: Option<String>,
    ) -> BoxFuture<'_, Result<BackendChatResponse, BackendError>> {
        Box::pin(async move {
            let url = format!("{}/v1/chat/completions", self.api_root);
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .body(raw_body);
            if let Some(acc) = accept {
                req = req.header(ACCEPT, acc);
            }
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req
                .send()
                .await
                .map_err(|e| BackendError::new(502, "upstream_error", format!("{url} failed: {e}")))?;
            Ok(BackendChatResponse::Stream { response: resp })
        })
    }

    fn responses_json(&self, body: Value) -> BoxFuture<'_, Result<(u16, Value), BackendError>> {
        Box::pin(async move {
            let url = format!("{}/v1/responses", self.api_root);
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .json(&body);
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req
                .send()
                .await
                .map_err(|e| BackendError::new(502, "upstream_error", format!("{url} failed: {e}")))?;
            let status = resp.status().as_u16();
            let val: Value = resp.json().await.map_err(|e| {
                BackendError::new(502, "upstream_error", format!("invalid JSON from {url}: {e}"))
            })?;
            Ok((status, val))
        })
    }

    fn responses_sse(
        &self,
        body: Value,
    ) -> BoxFuture<'_, Result<reqwest::Response, BackendError>> {
        Box::pin(async move {
            let url = format!("{}/v1/responses", self.api_root);
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .header(ACCEPT, "text/event-stream")
                .json(&body);
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req
                .send()
                .await
                .map_err(|e| BackendError::new(502, "upstream_error", format!("{url} failed: {e}")))?;
            if !resp.status().is_success() {
                let status = resp.status().as_u16();
                let text = resp.text().await.unwrap_or_default();
                return Err(BackendError::new(status, "upstream_error", text));
            }
            Ok(resp)
        })
    }

    fn cancel_task(&self, task_id: &str) -> BoxFuture<'_, bool> {
        let tid = task_id.to_string();
        Box::pin(async move {
            let url = format!("{}/v1/responses/{tid}/cancel", self.api_root);
            let mut req = self.client.post(&url).timeout(Duration::from_secs(3));
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            req.send().await.is_ok_and(|r| r.status().is_success())
        })
    }

    fn reprioritize_task(
        &self,
        task_id: &str,
        priority: u8,
        class: Option<String>,
    ) -> BoxFuture<'_, bool> {
        let tid = task_id.to_string();
        Box::pin(async move {
            let url = format!("{}/v1/oasp/reprioritize", self.api_root);
            let mut body = json!({"id": tid, "priority": priority});
            if let Some(c) = class {
                body["class"] = json!(c);
            }
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(3))
                .json(&body);
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            req.send().await.is_ok_and(|r| r.status().is_success())
        })
    }

    fn delete_response(&self, id: &str) -> BoxFuture<'_, Result<(u16, Value), BackendError>> {
        let rid = id.to_string();
        Box::pin(async move {
            let url = format!("{}/v1/responses/{rid}", self.api_root);
            let mut req = self.client.delete(&url);
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req
                .send()
                .await
                .map_err(|e| BackendError::new(502, "upstream_error", format!("{url} failed: {e}")))?;
            let status = resp.status().as_u16();
            let val = resp
                .json::<Value>()
                .await
                .unwrap_or_else(|_| json!({"id": rid, "deleted": status == 200}));
            Ok((status, val))
        })
    }

    fn pin_context(&self, ctx_id: &str, ttl_ms: u64) -> BoxFuture<'_, bool> {
        let cid = ctx_id.to_string();
        Box::pin(async move {
            let url = format!("{}/v1/oasp/pin", self.api_root);
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(3))
                .json(&json!({"ctx_id": cid, "ttl_ms": ttl_ms}));
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            req.send().await.is_ok_and(|r| r.status().is_success())
        })
    }

    fn unpin_context(&self, ctx_id: &str) -> BoxFuture<'_, bool> {
        let cid = ctx_id.to_string();
        Box::pin(async move {
            let url = format!("{}/v1/oasp/unpin", self.api_root);
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(3))
                .json(&json!({"ctx_id": cid}));
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            req.send().await.is_ok_and(|r| r.status().is_success())
        })
    }

    fn kv_export(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            let url = format!("{}/v1/oasp/kv/export", self.api_root);
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(180))
                .json(&body);
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req.send().await.map_err(|e| {
                BackendError::new(502, "kdn_export_error", format!("POST {url} failed: {e}"))
            })?;
            let status = resp.status().as_u16();
            if !resp.status().is_success() {
                let text = resp.text().await.unwrap_or_default();
                return Err(BackendError::new(
                    status,
                    "kdn_export_error",
                    format!("POST {url} returned HTTP {status}: {text}"),
                ));
            }
            resp.json::<Value>().await.map_err(|e| {
                BackendError::new(
                    502,
                    "kdn_export_error",
                    format!("invalid JSON from {url}: {e}"),
                )
            })
        })
    }

    fn kv_import(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            let url = format!("{}/v1/oasp/kv/import", self.api_root);
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(180))
                .json(&body);
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req.send().await.map_err(|e| {
                BackendError::new(502, "kdn_import_error", format!("POST {url} failed: {e}"))
            })?;
            let status = resp.status().as_u16();
            if !resp.status().is_success() {
                let text = resp.text().await.unwrap_or_default();
                return Err(BackendError::new(
                    status,
                    "kdn_import_error",
                    format!("POST {url} returned HTTP {status}: {text}"),
                ));
            }
            resp.json::<Value>().await.map_err(|e| {
                BackendError::new(
                    502,
                    "kdn_import_error",
                    format!("invalid JSON from {url}: {e}"),
                )
            })
        })
    }

    fn oasp_warm(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            let url = format!("{}/v1/oasp/warm", self.api_root);
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(180))
                .json(&body);
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req.send().await.map_err(|e| {
                BackendError::new(502, "kdn_warm_error", format!("POST {url} failed: {e}"))
            })?;
            let status = resp.status().as_u16();
            if !resp.status().is_success() {
                let text = resp.text().await.unwrap_or_default();
                return Err(BackendError::new(
                    status,
                    "kdn_warm_error",
                    format!("POST {url} returned HTTP {status}: {text}"),
                ));
            }
            resp.json::<Value>().await.map_err(|e| {
                BackendError::new(
                    502,
                    "kdn_warm_error",
                    format!("invalid JSON from {url}: {e}"),
                )
            })
        })
    }

    fn oasp_tokenize(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            let url = format!("{}/v1/oasp/tokenize", self.api_root);
            let mut req = self
                .client
                .post(&url)
                .header(CONTENT_TYPE, "application/json")
                .timeout(Duration::from_secs(30))
                .json(&body);
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req.send().await.map_err(|e| {
                BackendError::new(502, "kdn_tokenize_error", format!("POST {url} failed: {e}"))
            })?;
            let status = resp.status().as_u16();
            if !resp.status().is_success() {
                let text = resp.text().await.unwrap_or_default();
                return Err(BackendError::new(
                    status,
                    "kdn_tokenize_error",
                    format!("POST {url} returned HTTP {status}: {text}"),
                ));
            }
            resp.json::<Value>().await.map_err(|e| {
                BackendError::new(
                    502,
                    "kdn_tokenize_error",
                    format!("invalid JSON from {url}: {e}"),
                )
            })
        })
    }
}

// ============================================================================
// 2. SglangBackendAdapter (NVIDIA CUDA worker-v0 shim)
// ============================================================================

/// Wraps [`SglangRouter`] as a first-class [`InferenceBackend`] so CUDA SGLang
/// shims participate uniformly in the `KdnRouter` and `ModelCatalog`.
pub struct SglangBackendAdapter {
    id: String,
    node_id: String,
    router: Arc<SglangRouter>,
}

impl SglangBackendAdapter {
    pub fn new(id: impl Into<String>, node_id: impl Into<String>, router: Arc<SglangRouter>) -> Self {
        Self {
            id: id.into(),
            node_id: node_id.into(),
            router,
        }
    }

    pub fn inner(&self) -> &Arc<SglangRouter> {
        &self.router
    }
}

impl InferenceBackend for SglangBackendAdapter {
    fn backend_id(&self) -> &str {
        &self.id
    }

    fn node_id(&self) -> &str {
        &self.node_id
    }

    fn base_url(&self) -> Option<&str> {
        None
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            engine: "sglang-worker-v0".to_string(),
            arch: ArchKind::Cuda,
            role: BackendRole::Colocated,
            modalities: vec![ModelModality::Llm],
            vision: false,
            oasp_native: false,
            supports_streaming: true,
            supports_tools: false,
            supports_responses_api: false,
            supports_kv_directory: false,
            supports_kv_pin: false,
            context_window: None,
            max_output_tokens: None,
            kv_capacity_tokens: None,
            kdn_profile_id: None,
            kdn_tcp_addr: None,
            topology: Default::default(),
            max_slots: 16,
        }
    }

    fn served_models(&self) -> Vec<String> {
        self.router.model_ids()
    }

    fn supports_model(&self, model_id: &str) -> bool {
        self.router.routes_model(model_id)
    }

    fn probe_health(&self) -> BoxFuture<'_, BackendHealth> {
        Box::pin(async move {
            let t0 = Instant::now();
            let st = self.router.status().await;
            BackendHealth {
                healthy: st.shim_reachable,
                ready: st.model_ready,
                active_slots: 0,
                max_slots: 16,
                waiting_count: 0,
                latency_ms: t0.elapsed().as_millis() as u64,
                discovered_model: Some(st.served_model),
                capabilities: Some(self.capabilities()),
                detail: None,
            }
        })
    }

    fn list_models(&self) -> BoxFuture<'_, Option<Value>> {
        Box::pin(async move {
            let st = self.router.status().await;
            if !st.model_ready {
                return None;
            }
            let now = chrono::Utc::now().timestamp();
            let data: Vec<Value> = st
                .models
                .into_iter()
                .map(|id| {
                    json!({
                        "id": id,
                        "name": id,
                        "object": "model",
                        "created": now,
                        "owned_by": "ominix-sglang",
                        "type": "llm",
                        "backend": "cuda-worker-v0",
                        "input_modalities": ["text"],
                        "output_modalities": ["text"],
                        "endpoints": ["/v1/chat/completions"],
                    })
                })
                .collect();
            Some(json!({"object": "list", "data": data}))
        })
    }

    fn fetch_kv_directory(&self) -> BoxFuture<'_, Option<KvDirectorySnapshot>> {
        Box::pin(async { None })
    }

    fn chat_completions(
        &self,
        raw_body: Vec<u8>,
        _accept: Option<String>,
    ) -> BoxFuture<'_, Result<BackendChatResponse, BackendError>> {
        Box::pin(async move {
            let req: ChatCompletionRequest = serde_json::from_slice(&raw_body)
                .map_err(|e| BackendError::new(400, "invalid_request_error", e.to_string()))?;
            let resp = self.router.complete_chat(&req).await.map_err(|e| {
                let status = if e.is_client_error() {
                    400
                } else if e.is_timeout() {
                    504
                } else if e.is_unavailable() {
                    503
                } else {
                    502
                };
                BackendError::new(status, "upstream_error", e.public_message())
            })?;
            let body = serde_json::to_value(resp)
                .map_err(|e| BackendError::new(500, "server_error", e.to_string()))?;
            Ok(BackendChatResponse::Json {
                status: 200,
                body,
                content_type: Some("application/json".into()),
            })
        })
    }

    fn responses_json(&self, _body: Value) -> BoxFuture<'_, Result<(u16, Value), BackendError>> {
        Box::pin(async {
            Err(BackendError::new(
                400,
                "unsupported",
                "SGLang worker-v0 backend does not support native /v1/responses",
            ))
        })
    }

    fn responses_sse(
        &self,
        _body: Value,
    ) -> BoxFuture<'_, Result<reqwest::Response, BackendError>> {
        Box::pin(async {
            Err(BackendError::new(
                400,
                "unsupported",
                "SGLang worker-v0 backend does not support native /v1/responses SSE",
            ))
        })
    }

    fn cancel_task(&self, _task_id: &str) -> BoxFuture<'_, bool> {
        Box::pin(async { false })
    }

    fn reprioritize_task(
        &self,
        _task_id: &str,
        _priority: u8,
        _class: Option<String>,
    ) -> BoxFuture<'_, bool> {
        Box::pin(async { false })
    }

    fn delete_response(&self, _id: &str) -> BoxFuture<'_, Result<(u16, Value), BackendError>> {
        Box::pin(async {
            Err(BackendError::new(
                404,
                "not_found",
                "SGLang worker-v0 has no stateful response anchors",
            ))
        })
    }
}

// ============================================================================
// 3. LocalMlxBackend (In-process single-thread Apple Silicon MLX inference_tx)
// ============================================================================

/// Wraps the single-threaded local MLX inference channel (`inference_tx`)
/// as a unified [`InferenceBackend`].
pub struct LocalMlxBackend {
    id: String,
    node_id: String,
    inference_tx: mpsc::Sender<InferenceRequest>,
}

impl LocalMlxBackend {
    pub fn new(
        id: impl Into<String>,
        node_id: impl Into<String>,
        inference_tx: mpsc::Sender<InferenceRequest>,
    ) -> Self {
        Self {
            id: id.into(),
            node_id: node_id.into(),
            inference_tx,
        }
    }
}

impl InferenceBackend for LocalMlxBackend {
    fn backend_id(&self) -> &str {
        &self.id
    }

    fn node_id(&self) -> &str {
        &self.node_id
    }

    fn base_url(&self) -> Option<&str> {
        None
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            engine: "ominix-mlx-local".to_string(),
            arch: ArchKind::Mlx,
            role: BackendRole::EdgeDecode,
            modalities: vec![
                ModelModality::Llm,
                ModelModality::Vlm,
                ModelModality::Asr,
                ModelModality::Tts,
                ModelModality::ImageGen,
            ],
            vision: true,
            oasp_native: false,
            supports_streaming: true,
            supports_tools: true,
            supports_responses_api: false,
            supports_kv_directory: false,
            supports_kv_pin: false,
            context_window: None,
            max_output_tokens: None,
            kv_capacity_tokens: None,
            kdn_profile_id: None,
            kdn_tcp_addr: None,
            topology: Default::default(),
            max_slots: 1,
        }
    }

    fn served_models(&self) -> Vec<String> {
        Vec::new()
    }

    fn supports_model(&self, _model_id: &str) -> bool {
        true
    }

    fn probe_health(&self) -> BoxFuture<'_, BackendHealth> {
        Box::pin(async move {
            let t0 = Instant::now();
            let (tx, rx) = oneshot::channel();
            if self
                .inference_tx
                .send(InferenceRequest::GetModelStatus { response_tx: tx })
                .await
                .is_err()
            {
                return BackendHealth {
                    healthy: false,
                    ready: false,
                    active_slots: 0,
                    max_slots: 1,
                    waiting_count: 0,
                    latency_ms: t0.elapsed().as_millis() as u64,
                    discovered_model: None,
                    capabilities: None,
                    detail: Some("local inference channel closed".into()),
                };
            }
            match tokio::time::timeout(Duration::from_secs(2), rx).await {
                Ok(Ok(st)) => {
                    let mut caps = self.capabilities();
                    caps.vision = st.vlm.is_some();
                    caps.context_window = st.llm_context_length.or(st.vlm_context_length);
                    BackendHealth {
                        healthy: true,
                        ready: true,
                        active_slots: 0,
                        max_slots: 1,
                        waiting_count: 0,
                        latency_ms: t0.elapsed().as_millis() as u64,
                        discovered_model: st.llm.or(st.vlm),
                        capabilities: Some(caps),
                        detail: None,
                    }
                }
                _ => BackendHealth {
                    healthy: false,
                    ready: false,
                    active_slots: 0,
                    max_slots: 1,
                    waiting_count: 0,
                    latency_ms: t0.elapsed().as_millis() as u64,
                    discovered_model: None,
                    capabilities: None,
                    detail: Some("local inference health probe timed out".into()),
                },
            }
        })
    }

    fn list_models(&self) -> BoxFuture<'_, Option<Value>> {
        Box::pin(async move {
            let (tx, rx) = oneshot::channel();
            self.inference_tx
                .send(InferenceRequest::GetModelStatus { response_tx: tx })
                .await
                .ok()?;
            let st = tokio::time::timeout(Duration::from_secs(2), rx)
                .await
                .ok()?
                .ok()?;
            let now = chrono::Utc::now().timestamp();
            let mut data = Vec::new();
            if let Some(id) = st.llm {
                let mut e = json!({
                    "id": id,
                    "name": id,
                    "object": "model",
                    "created": now,
                    "owned_by": "local",
                    "type": "llm",
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                });
                if let Some(ctx) = st.llm_context_length {
                    e["context_window"] = json!(ctx);
                    e["max_model_len"] = json!(ctx);
                }
                data.push(e);
            }
            if let Some(id) = st.vlm {
                let mut e = json!({
                    "id": id,
                    "name": id,
                    "object": "model",
                    "created": now,
                    "owned_by": "local",
                    "type": "vlm",
                    "vision": true,
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text"],
                });
                if let Some(ctx) = st.vlm_context_length {
                    e["context_window"] = json!(ctx);
                    e["max_model_len"] = json!(ctx);
                }
                data.push(e);
            }
            Some(json!({"object": "list", "data": data}))
        })
    }

    fn fetch_kv_directory(&self) -> BoxFuture<'_, Option<KvDirectorySnapshot>> {
        Box::pin(async { None })
    }

    fn chat_completions(
        &self,
        raw_body: Vec<u8>,
        _accept: Option<String>,
    ) -> BoxFuture<'_, Result<BackendChatResponse, BackendError>> {
        Box::pin(async move {
            let request: ChatCompletionRequest = serde_json::from_slice(&raw_body)
                .map_err(|e| BackendError::new(400, "invalid_request_error", e.to_string()))?;
            let (tx, rx) = oneshot::channel();
            self.inference_tx
                .send(InferenceRequest::Chat {
                    request,
                    response_tx: tx,
                })
                .await
                .map_err(|_| BackendError::new(503, "unavailable", "inference thread closed"))?;
            let resp = tokio::time::timeout(Duration::from_secs(300), rx)
                .await
                .map_err(|_| BackendError::new(504, "timeout", "local MLX chat timed out"))?
                .map_err(|_| BackendError::new(500, "server_error", "inference dropped response"))?
                .map_err(|e| BackendError::new(500, "server_error", e.to_string()))?;
            let body = serde_json::to_value(resp)
                .map_err(|e| BackendError::new(500, "server_error", e.to_string()))?;
            Ok(BackendChatResponse::Json {
                status: 200,
                body,
                content_type: Some("application/json".into()),
            })
        })
    }

    fn responses_json(&self, _body: Value) -> BoxFuture<'_, Result<(u16, Value), BackendError>> {
        Box::pin(async {
            Err(BackendError::new(
                501,
                "not_implemented",
                "use local execute_responses_local for local Responses API",
            ))
        })
    }

    fn responses_sse(
        &self,
        _body: Value,
    ) -> BoxFuture<'_, Result<reqwest::Response, BackendError>> {
        Box::pin(async {
            Err(BackendError::new(
                501,
                "not_implemented",
                "use local execute_responses_local for local Responses SSE",
            ))
        })
    }

    fn cancel_task(&self, _task_id: &str) -> BoxFuture<'_, bool> {
        Box::pin(async { false })
    }

    fn reprioritize_task(
        &self,
        _task_id: &str,
        _priority: u8,
        _class: Option<String>,
    ) -> BoxFuture<'_, bool> {
        Box::pin(async { false })
    }

    fn delete_response(&self, _id: &str) -> BoxFuture<'_, Result<(u16, Value), BackendError>> {
        Box::pin(async {
            Err(BackendError::new(
                404,
                "not_found",
                "managed by AppState.response_store",
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use salvo::prelude::*;

    #[tokio::test]
    async fn http_backend_discovers_dynamic_4node_ascend_topology_vision_and_kv_directory() {
        #[handler]
        async fn mock_health(res: &mut Response) {
            res.render(Json(json!({
                "status": "ok",
                "engine": "ominix-ascend-rust",
                "oasp_native": true,
                "model": "DeepSeek-V4.1-Flash-1214",
                "mode": "dp4-tp8-ep32",
                "dp_size": 4,
                "tp_size": 8,
                "ep_size": 32,
                "nnodes": 4,
                "local_world_size": 8,
                "vision": true,
                "kv_tokens": 2351104
            })));
        }
        #[handler]
        async fn mock_models(res: &mut Response) {
            res.render(Json(json!({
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
        #[handler]
        async fn mock_kv_dir(res: &mut Response) {
            res.render(Json(json!({
                "epoch": 7,
                "count": 2,
                "entries": [
                    {"hash": "abc123", "tokens": 4096, "tier": "l15"},
                    {"hash": "def456", "tokens": 2048, "tier": "l2"}
                ]
            })));
        }
        #[handler]
        async fn mock_pin(res: &mut Response) {
            res.render(Json(json!({"ok": true})));
        }

        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let router = Router::new()
            .push(Router::with_path("health").get(mock_health))
            .push(Router::with_path("v1/models").get(mock_models))
            .push(Router::with_path("v1/oasp/kv/directory").get(mock_kv_dir))
            .push(Router::with_path("v1/oasp/pin").post(mock_pin))
            .push(Router::with_path("v1/oasp/unpin").post(mock_pin));
        let acceptor = TcpListener::new(format!("127.0.0.1:{port}")).bind().await;
        let server_task = tokio::spawn(async move {
            Server::new(acceptor).serve(router).await;
        });
        tokio::time::sleep(Duration::from_millis(25)).await;

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let backend = HttpOpenAiBackend::new(
            "ascend-pod-1",
            "bms-910b-01",
            format!("http://127.0.0.1:{port}"),
            None,
            vec![],
            true,
            BackendCapabilities::default(),
            client,
        );

        let h = backend.probe_health().await;
        assert!(h.healthy);
        assert!(h.ready);
        assert_eq!(h.discovered_model.as_deref(), Some("DeepSeek-V4.1-Flash-1214"));
        let caps = backend.capabilities();
        assert_eq!(caps.arch, ArchKind::Ascend);
        assert!(caps.vision);
        assert!(caps.oasp_native);
        assert_eq!(caps.context_window, Some(131_072));
        assert_eq!(caps.topology.nnodes, 4);
        assert_eq!(caps.topology.ep_size, 32);
        assert_eq!(caps.topology.world_size(), 32);

        let kv = backend.fetch_kv_directory().await.unwrap();
        assert_eq!(kv.epoch, 7);
        assert_eq!(kv.ram_entries, 1);
        assert_eq!(kv.disk_entries, 1);
        assert_eq!(kv.entry_scores.get("abc123"), Some(&(4096 * 2 + 1)));

        assert!(backend.pin_context("ctx_1", 60_000).await);
        assert!(backend.unpin_context("ctx_1").await);

        server_task.abort();
    }
}

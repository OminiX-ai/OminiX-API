//! Backend capability descriptors, modality taxonomy, and dynamic `/health`
//! topology discovery (zero hardcoded `Single8x910B`/`Dual2x8x910B` enums).

use std::time::{Duration, Instant};

use reqwest::header::AUTHORIZATION;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Accelerator / execution architecture class for a backend or node.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchKind {
    #[serde(rename = "ascend")]
    Ascend,
    #[serde(rename = "mlx")]
    Mlx,
    #[serde(rename = "cuda")]
    Cuda,
    #[serde(rename = "cpu")]
    Cpu,
    #[serde(untagged)]
    Other(String),
}

impl Default for ArchKind {
    fn default() -> Self {
        Self::Mlx
    }
}

impl ArchKind {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ascend" | "npu" | "910b" | "910b1" | "910b2" | "910b3" | "910b4" | "cann" => {
                Self::Ascend
            }
            "mlx" | "apple" | "metal" | "macos" => Self::Mlx,
            "cuda" | "nvidia" | "sglang" | "vllm" | "gpu" => Self::Cuda,
            "cpu" => Self::Cpu,
            other => Self::Other(other.to_string()),
        }
    }

    pub fn infer_from_engine(engine: &str) -> Self {
        let low = engine.to_ascii_lowercase();
        if low.contains("ascend") || low.contains("910b") || low.contains("cann") {
            Self::Ascend
        } else if low.contains("cuda") || low.contains("sglang") || low.contains("vllm") {
            Self::Cuda
        } else if low.contains("mlx") || low.contains("apple") || low.contains("metal") {
            Self::Mlx
        } else if low.contains("cpu") {
            Self::Cpu
        } else {
            Self::Other(engine.to_string())
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Ascend => "ascend",
            Self::Mlx => "mlx",
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
            Self::Other(s) => s.as_str(),
        }
    }
}

/// First-class modality taxonomy covering PRD §1.1 multi-model / multi-modal co-serving:
/// DeepSeek/Mistral/Qwen4/GLM + ASR/TTS/H3/OCR/VLM/Image/Embed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelModality {
    #[default]
    Llm,
    Vlm,
    Ocr,
    Asr,
    Tts,
    RealtimeH3,
    ImageGen,
    Embed,
}

impl ModelModality {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "vlm" | "vision" | "multimodal" => Self::Vlm,
            "ocr" | "ppocr" | "document_ocr" | "doc_ocr" => Self::Ocr,
            "asr" | "audio_asr" | "qwen3_asr" | "stt" | "transcription" => Self::Asr,
            "tts" | "audio_tts" | "qwen3_tts" | "speech" | "sovits" => Self::Tts,
            "realtime_h3" | "h3" | "realtime" | "duplex_voice" | "ominix_h3" => Self::RealtimeH3,
            "image_gen" | "image" | "diffusion" | "flux" | "zimage" => Self::ImageGen,
            "embed" | "embedding" | "embeddings" => Self::Embed,
            _ => Self::Llm,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Vlm => "vlm",
            Self::Ocr => "ocr",
            Self::Asr => "asr",
            Self::Tts => "tts",
            Self::RealtimeH3 => "realtime_h3",
            Self::ImageGen => "image_gen",
            Self::Embed => "embed",
        }
    }

    /// Map to strict OASP/1.0-draft wire enum (`oasp_sdk::Modality`).
    pub fn to_oasp_modality(self) -> oasp_sdk::Modality {
        match self {
            Self::Llm | Self::Ocr | Self::ImageGen => oasp_sdk::Modality::Llm,
            Self::Vlm => oasp_sdk::Modality::Vlm,
            Self::Asr | Self::RealtimeH3 => oasp_sdk::Modality::Asr,
            Self::Tts => oasp_sdk::Modality::Tts,
            Self::Embed => oasp_sdk::Modality::Embed,
        }
    }

    pub fn default_latency_class(self) -> LatencyClass {
        match self {
            Self::RealtimeH3 | Self::Asr | Self::Tts => LatencyClass::Realtime,
            Self::Llm | Self::Vlm | Self::Ocr => LatencyClass::Interactive,
            Self::ImageGen | Self::Embed => LatencyClass::Batch,
        }
    }

    pub fn is_realtime_sensitive(self) -> bool {
        matches!(self, Self::RealtimeH3 | Self::Asr | Self::Tts)
    }

    pub fn supports_vision_by_default(self) -> bool {
        matches!(self, Self::Vlm | Self::Ocr)
    }

    pub fn default_input_modalities(self, vision_enabled: bool) -> Vec<String> {
        match self {
            Self::Llm => {
                if vision_enabled {
                    vec!["text".into(), "image".into()]
                } else {
                    vec!["text".into()]
                }
            }
            Self::Vlm | Self::Ocr => vec!["text".into(), "image".into()],
            Self::Asr => vec!["audio".into()],
            Self::Tts => vec!["text".into()],
            Self::RealtimeH3 => vec!["audio".into(), "text".into()],
            Self::ImageGen => vec!["text".into(), "image".into()],
            Self::Embed => vec!["text".into()],
        }
    }

    pub fn default_output_modalities(self) -> Vec<String> {
        match self {
            Self::Llm | Self::Vlm | Self::Ocr | Self::Asr => vec!["text".into()],
            Self::Tts => vec!["audio".into()],
            Self::RealtimeH3 => vec!["audio".into(), "text".into()],
            Self::ImageGen => vec!["image".into()],
            Self::Embed => vec!["embedding".into()],
        }
    }

    pub fn default_endpoints(self) -> Vec<String> {
        let eps: &[&str] = match self {
            Self::Llm => &["/v1/chat/completions", "/v1/responses", "/v1/oasp/ws"],
            Self::Vlm => &[
                "/v1/chat/completions",
                "/v1/responses",
                "/v1/files",
                "/v1/vlm/completions",
                "/v1/oasp/ws",
            ],
            Self::Ocr => &[
                "/v1/chat/completions",
                "/v1/vlm/completions",
                "/v1/files",
                "/v1/oasp/ws",
            ],
            Self::Asr => &["/v1/audio/transcriptions", "/v1/audio/asr/qwen3", "/v1/oasp/ws"],
            Self::Tts => &[
                "/v1/audio/speech",
                "/v1/audio/tts/qwen3",
                "/ws/v1/tts",
                "/v1/oasp/ws",
            ],
            Self::RealtimeH3 => &["/v1/realtime", "/v1/oasp/ws"],
            Self::ImageGen => &["/v1/images/generations"],
            Self::Embed => &["/v1/embeddings"],
        };
        eps.iter().map(|s| (*s).to_string()).collect()
    }
}

/// Latency & QoS isolation class (PRD §1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LatencyClass {
    /// `< 50ms` jitter-sensitive audio/duplex streams (H3, streaming ASR/TTS).
    Realtime,
    /// Interactive chat, coding agents, VLM, OCR.
    #[default]
    Interactive,
    /// Bulk/offline batch generation, embeddings, image synthesis.
    Batch,
}

impl LatencyClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Realtime => "realtime",
            Self::Interactive => "interactive",
            Self::Batch => "batch",
        }
    }
}

/// Placement / KDN serving role for a backend replica (PRD §1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BackendRole {
    /// High-compute prefill origin (e.g., 910B RoCE Pod or CUDA cluster).
    OriginPrefill,
    /// Low-latency edge decode node (e.g., Mac Studio MLX).
    EdgeDecode,
    /// General-purpose colocated prefill + decode replica.
    #[default]
    Colocated,
}

impl BackendRole {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "origin_prefill" | "prefill" | "origin" => Self::OriginPrefill,
            "edge_decode" | "decode" | "edge" => Self::EdgeDecode,
            _ => Self::Colocated,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OriginPrefill => "origin_prefill",
            Self::EdgeDecode => "edge_decode",
            Self::Colocated => "colocated",
        }
    }
}

/// Fully dynamic parallelism & cluster topology discovered from `/health`.
///
/// Replaces any hardcoded `Single8x910B` / `Dual2x8x910B` enumeration with arbitrary
/// `nnodes × local_world_size` and `dp_size × tp_size` / `ep_size` plans.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelTopology {
    #[serde(default = "default_one")]
    pub dp_size: usize,
    #[serde(default = "default_one")]
    pub tp_size: usize,
    #[serde(default = "default_one")]
    pub ep_size: usize,
    #[serde(default = "default_one")]
    pub nnodes: usize,
    #[serde(default = "default_one")]
    pub local_world_size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roce_fabric_id: Option<String>,
}

fn default_one() -> usize {
    1
}

impl Default for ParallelTopology {
    fn default() -> Self {
        Self {
            dp_size: 1,
            tp_size: 1,
            ep_size: 1,
            nnodes: 1,
            local_world_size: 1,
            mode_name: None,
            roce_fabric_id: None,
        }
    }
}

impl ParallelTopology {
    pub fn world_size(&self) -> usize {
        let by_dp_tp = self.dp_size.max(1).saturating_mul(self.tp_size.max(1));
        let by_nodes = self
            .nnodes
            .max(1)
            .saturating_mul(self.local_world_size.max(1));
        by_dp_tp.max(self.ep_size.max(1)).max(by_nodes)
    }

    pub fn is_distributed(&self) -> bool {
        self.world_size() > 1 || self.nnodes > 1
    }

    /// Dynamically parse topology metadata from any `/health` JSON response.
    ///
    /// Supports both top-level keys (`dp_size`, `tp_size`, `ep_size`, `nnodes`,
    /// `local_world_size`, `mode`, `roce_fabric_id`) and nested `topology` /
    /// `parallel_plan` objects across Ascend 910B (1/2/4/8+ nodes), MLX, and CUDA.
    pub fn from_health_json(val: &Value) -> Self {
        let src = val
            .get("topology")
            .or_else(|| val.get("parallel_plan"))
            .unwrap_or(val);

        let read_usize = |keys: &[&str]| -> Option<usize> {
            for k in keys {
                if let Some(n) = src
                    .get(*k)
                    .or_else(|| val.get(*k))
                    .and_then(Value::as_u64)
                    .filter(|&v| v > 0)
                {
                    return Some(n as usize);
                }
            }
            None
        };

        let dp_size = read_usize(&["dp_size", "dp"]).unwrap_or(1);
        let tp_size = read_usize(&["tp_size", "tp"]).unwrap_or(1);
        let ep_size = read_usize(&["ep_size", "ep"]).unwrap_or_else(|| dp_size.saturating_mul(tp_size));
        let world_hint = read_usize(&["world_size"]).unwrap_or_else(|| ep_size.max(dp_size * tp_size));

        let local_world_size = read_usize(&["local_world_size", "devices_per_node", "npus_per_node"])
            .unwrap_or_else(|| {
                if let Some(nn) = read_usize(&["nnodes", "num_nodes", "nodes"]) {
                    (world_hint / nn.max(1)).max(1)
                } else {
                    // When nnodes isn't reported explicitly, derive from tp_size/world_hint cleanly.
                    tp_size.max(1).min(world_hint.max(1))
                }
            });

        let nnodes = read_usize(&["nnodes", "num_nodes", "nodes"]).unwrap_or_else(|| {
            if local_world_size > 0 && world_hint > local_world_size {
                world_hint.div_ceil(local_world_size)
            } else {
                1
            }
        });

        let mode_name = src
            .get("mode")
            .or_else(|| val.get("mode"))
            .or_else(|| src.get("parallel_mode"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let roce_fabric_id = src
            .get("roce_fabric_id")
            .or_else(|| val.get("roce_fabric_id"))
            .or_else(|| val.get("fabric_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        Self {
            dp_size,
            tp_size,
            ep_size,
            nnodes,
            local_world_size,
            mode_name,
            roce_fabric_id,
        }
    }
}

/// Complete capability advertisement of an inference backend instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub engine: String,
    pub arch: ArchKind,
    #[serde(default)]
    pub role: BackendRole,
    #[serde(default)]
    pub modalities: Vec<ModelModality>,
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub oasp_native: bool,
    #[serde(default = "default_true")]
    pub supports_streaming: bool,
    #[serde(default = "default_true")]
    pub supports_tools: bool,
    #[serde(default)]
    pub supports_responses_api: bool,
    #[serde(default)]
    pub supports_kv_directory: bool,
    #[serde(default)]
    pub supports_kv_pin: bool,
    /// Never hardcoded: derived strictly from backend `/health`, `/v1/models`,
    /// `<model_dir>/config.json`, or explicit operator override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_capacity_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kdn_profile_id: Option<String>,
    /// Optional `LMKDN-TCP-V1` data-plane socket address advertised by this replica (e.g. `10.0.0.2:19080`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kdn_tcp_addr: Option<String>,
    #[serde(default)]
    pub topology: ParallelTopology,
    #[serde(default = "default_max_slots")]
    pub max_slots: usize,
}

fn default_true() -> bool {
    true
}

fn default_max_slots() -> usize {
    8
}

impl Default for BackendCapabilities {
    fn default() -> Self {
        Self {
            engine: "unknown".to_string(),
            arch: ArchKind::Mlx,
            role: BackendRole::Colocated,
            modalities: vec![ModelModality::Llm],
            vision: false,
            oasp_native: false,
            supports_streaming: true,
            supports_tools: true,
            supports_responses_api: true,
            supports_kv_directory: false,
            supports_kv_pin: false,
            context_window: None,
            max_output_tokens: None,
            kv_capacity_tokens: None,
            kdn_profile_id: None,
            kdn_tcp_addr: None,
            topology: ParallelTopology::default(),
            max_slots: 8,
        }
    }
}

impl BackendCapabilities {
    /// Build `BackendCapabilities` dynamically from a live `/health` JSON response.
    pub fn from_health_json(val: &Value, fallback_arch: ArchKind) -> Self {
        let engine = val
            .get("engine")
            .or_else(|| val.get("service"))
            .or_else(|| val.get("backend"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("openai-compatible")
            .to_string();

        let arch = val
            .get("arch")
            .and_then(Value::as_str)
            .map(ArchKind::parse)
            .unwrap_or_else(|| {
                let inferred = ArchKind::infer_from_engine(&engine);
                match inferred {
                    ArchKind::Other(_) => fallback_arch,
                    known => known,
                }
            });

        let role = val
            .get("role")
            .or_else(|| val.get("kdn_role"))
            .and_then(Value::as_str)
            .map(BackendRole::parse)
            .unwrap_or_default();

        let vision = extract_vision_flag(val);

        let oasp_native = val
            .get("oasp_native")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let mut modalities: Vec<ModelModality> = val
            .get("modalities")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ModelModality::parse)
                    .collect()
            })
            .unwrap_or_default();
        if modalities.is_empty() {
            if let Some(m) = val.get("modality").and_then(Value::as_str) {
                modalities.push(ModelModality::parse(m));
            } else if vision {
                modalities.push(ModelModality::Vlm);
            } else {
                modalities.push(ModelModality::Llm);
            }
        } else if vision && !modalities.contains(&ModelModality::Vlm) && modalities.contains(&ModelModality::Llm) {
            modalities.push(ModelModality::Vlm);
        }

        let context_window = val
            .get("context_window")
            .or_else(|| val.get("max_model_len"))
            .or_else(|| val.get("context_length"))
            .and_then(Value::as_u64)
            .filter(|&n| n > 0);

        let max_output_tokens = val
            .get("max_output_tokens")
            .and_then(Value::as_u64)
            .filter(|&n| n > 0);

        let kv_capacity_tokens = val
            .get("kv_capacity_tokens")
            .or_else(|| val.get("cluster_kv_tokens"))
            .or_else(|| val.get("kv_tokens"))
            .and_then(Value::as_u64)
            .filter(|&n| n > 0);

        let kdn_profile_id = val
            .get("kdn_profile_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let kdn_tcp_addr = val
            .get("kdn_tcp_addr")
            .or_else(|| val.get("lmkdn_tcp_addr"))
            .or_else(|| val.get("kdn_addr"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let topology = ParallelTopology::from_health_json(val);

        let max_slots = val
            .get("max_slots")
            .or_else(|| val.get("max_seqs"))
            .and_then(Value::as_u64)
            .filter(|&n| n > 0)
            .map(|n| n as usize)
            .unwrap_or_else(|| (topology.dp_size.max(1) * 4).max(8));

        let supports_kv_directory = val
            .get("supports_kv_directory")
            .and_then(Value::as_bool)
            .unwrap_or(oasp_native);
        let supports_kv_pin = val
            .get("supports_kv_pin")
            .and_then(Value::as_bool)
            .unwrap_or(oasp_native);
        let supports_responses_api = val
            .get("supports_responses_api")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        Self {
            engine,
            arch,
            role,
            modalities,
            vision,
            oasp_native,
            supports_streaming: val
                .get("supports_streaming")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            supports_tools: val
                .get("supports_tools")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            supports_responses_api,
            supports_kv_directory,
            supports_kv_pin,
            context_window,
            max_output_tokens,
            kv_capacity_tokens,
            kdn_profile_id,
            kdn_tcp_addr,
            topology,
            max_slots,
        }
    }

    /// Merge live `/v1/models` capabilities (e.g., `vision`, `max_model_len`,
    /// `max_output_tokens`) into this capability record without erasing fields
    /// already discovered from `/health`.
    pub fn merge_from_model_entry(&mut self, entry: &Value) {
        if extract_vision_flag(entry) {
            self.vision = true;
            if !self.modalities.contains(&ModelModality::Vlm) {
                self.modalities.push(ModelModality::Vlm);
            }
        }
        if let Some(ctx) = entry
            .get("context_window")
            .or_else(|| entry.get("max_model_len"))
            .or_else(|| entry.get("context_length"))
            .and_then(Value::as_u64)
            .filter(|&n| n > 0)
        {
            self.context_window = Some(ctx);
        }
        if let Some(out) = entry
            .get("max_output_tokens")
            .and_then(Value::as_u64)
            .filter(|&n| n > 0)
        {
            self.max_output_tokens = Some(out);
        }
        if let Some(profile) = entry
            .get("kdn_profile_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.kdn_profile_id = Some(profile.to_string());
        }
    }
}

/// Extract whether a `/health` or `/v1/models` JSON object advertises vision support.
pub fn extract_vision_flag(val: &Value) -> bool {
    if val.get("vision").and_then(Value::as_bool) == Some(true)
        || val.get("supports_vision").and_then(Value::as_bool) == Some(true)
        || val.get("multimodal").and_then(Value::as_bool) == Some(true)
    {
        return true;
    }
    if val
        .get("input_modalities")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .any(|m| m.as_str().is_some_and(|s| s.eq_ignore_ascii_case("image")))
        })
    {
        return true;
    }
    if val
        .get("type")
        .or_else(|| val.get("modality"))
        .and_then(Value::as_str)
        .is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "vlm" | "ocr" | "multimodal"))
    {
        return true;
    }
    false
}

/// Result of a dynamic `/health` probe against an HTTP inference backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredHealth {
    pub healthy: bool,
    pub model_id: Option<String>,
    pub capabilities: BackendCapabilities,
    pub latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<Value>,
}

/// Extracted per-model metadata from a backend's `GET /v1/models` response.
#[derive(Debug, Clone, Default)]
pub struct DiscoveredModelMeta {
    pub id: String,
    pub vision: bool,
    pub context_window: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub input_modalities: Vec<String>,
    pub output_modalities: Vec<String>,
    pub kdn_profile_id: Option<String>,
}

pub fn extract_model_capabilities_from_models_json(val: &Value) -> Vec<DiscoveredModelMeta> {
    let Some(items) = val.get("data").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(id) = item.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
            continue;
        };
        let vision = extract_vision_flag(item);
        let context_window = item
            .get("context_window")
            .or_else(|| item.get("max_model_len"))
            .or_else(|| item.get("context_length"))
            .and_then(Value::as_u64)
            .filter(|&n| n > 0);
        let max_output_tokens = item
            .get("max_output_tokens")
            .and_then(Value::as_u64)
            .filter(|&n| n > 0);
        let mut input_modalities: Vec<String> = item
            .get("input_modalities")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        if vision && !input_modalities.iter().any(|m| m == "image") {
            if input_modalities.is_empty() {
                input_modalities.push("text".into());
            }
            input_modalities.push("image".into());
        }
        let output_modalities: Vec<String> = item
            .get("output_modalities")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let kdn_profile_id = item
            .get("kdn_profile_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        out.push(DiscoveredModelMeta {
            id: id.to_string(),
            vision,
            context_window,
            max_output_tokens,
            input_modalities,
            output_modalities,
            kdn_profile_id,
        });
    }
    out
}

pub fn normalize_api_root(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if let Some(root) = trimmed.strip_suffix("/v1/responses") {
        root.to_string()
    } else if let Some(root) = trimmed.strip_suffix("/v1") {
        root.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Probe `GET <api_root>/health` to dynamically discover liveness, model identity,
/// vision support, OASP nativeness, and arbitrary `ParallelTopology`.
pub async fn probe_backend_health(
    client: &reqwest::Client,
    base_url: &str,
    token: Option<&str>,
    fallback_arch: ArchKind,
) -> Option<DiscoveredHealth> {
    let t0 = Instant::now();
    let url = format!("{}/health", normalize_api_root(base_url));
    let mut req = client.get(&url).timeout(Duration::from_secs(2));
    if let Some(tok) = token {
        req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = req.send().await.ok()?;
    let latency_ms = t0.elapsed().as_millis() as u64;
    if !resp.status().is_success() {
        return Some(DiscoveredHealth {
            healthy: false,
            model_id: None,
            capabilities: BackendCapabilities {
                arch: fallback_arch,
                ..BackendCapabilities::default()
            },
            latency_ms,
            raw: None,
        });
    }
    let raw: Value = resp.json().await.ok()?;
    let status_ok = raw
        .get("status")
        .and_then(Value::as_str)
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "ok" | "healthy" | "ready"))
        .unwrap_or(true);
    let model_id = raw
        .get("model")
        .or_else(|| raw.get("model_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let capabilities = BackendCapabilities::from_health_json(&raw, fallback_arch);
    Some(DiscoveredHealth {
        healthy: status_ok,
        model_id,
        capabilities,
        latency_ms,
        raw: Some(raw),
    })
}

/// Probe `GET <api_root>/v1/models` on an HTTP backend.
pub async fn probe_backend_models(
    client: &reqwest::Client,
    base_url: &str,
    token: Option<&str>,
) -> Option<Value> {
    let url = format!("{}/v1/models", normalize_api_root(base_url));
    let mut req = client.get(&url).timeout(Duration::from_secs(3));
    if let Some(tok) = token {
        req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<Value>().await.ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dynamically_discovers_arbitrary_ascend_and_mlx_topologies_without_hardcoding() {
        // 2-node 16x 910B1 cluster-throughput (DP2/TP8/EP16) with native vision
        let h_2node = json!({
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
            "vision": true,
            "max_model_len": 131072,
            "kv_tokens": 1175552,
            "roce_fabric_id": "roce-pod-01"
        });
        let caps2 = BackendCapabilities::from_health_json(&h_2node, ArchKind::Mlx);
        assert_eq!(caps2.arch, ArchKind::Ascend);
        assert!(caps2.vision);
        assert!(caps2.oasp_native);
        assert_eq!(caps2.context_window, Some(131_072));
        assert_eq!(caps2.kv_capacity_tokens, Some(1_175_552));
        assert_eq!(caps2.topology.dp_size, 2);
        assert_eq!(caps2.topology.tp_size, 8);
        assert_eq!(caps2.topology.ep_size, 16);
        assert_eq!(caps2.topology.nnodes, 2);
        assert_eq!(caps2.topology.world_size(), 16);
        assert_eq!(caps2.topology.roce_fabric_id.as_deref(), Some("roce-pod-01"));

        // 4-node 32x 910B1 EP32 Pod (DP4/TP8/EP32) — works seamlessly with ZERO enum edits!
        let h_4node = json!({
            "status": "ok",
            "engine": "ominix-ascend-rust",
            "model": "NemoChonk-Flash-422B-A24B-Preview",
            "mode": "dp4-tp8-ep32",
            "dp_size": 4,
            "tp_size": 8,
            "ep_size": 32,
            "nnodes": 4,
            "local_world_size": 8,
            "vision": false
        });
        let caps4 = BackendCapabilities::from_health_json(&h_4node, ArchKind::Ascend);
        assert_eq!(caps4.topology.nnodes, 4);
        assert_eq!(caps4.topology.ep_size, 32);
        assert_eq!(caps4.topology.world_size(), 32);
        assert!(!caps4.vision);
        // Never fabricates hardcoded context_window when omitted
        assert_eq!(caps4.context_window, None);

        // 4-Mac MLX TP=4 + H3 realtime voice
        let h_h3 = json!({
            "status": "healthy",
            "engine": "ominix-h3-mlx",
            "modality": "realtime_h3",
            "role": "edge_decode",
            "tp_size": 1
        });
        let caps_h3 = BackendCapabilities::from_health_json(&h_h3, ArchKind::Mlx);
        assert_eq!(caps_h3.arch, ArchKind::Mlx);
        assert_eq!(caps_h3.role, BackendRole::EdgeDecode);
        assert_eq!(caps_h3.modalities, vec![ModelModality::RealtimeH3]);
        assert!(caps_h3.modalities[0].is_realtime_sensitive());
    }
}

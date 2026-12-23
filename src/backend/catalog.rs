//! Unified `ModelCatalog` and QoS Co-Location Budget (PRD §1.1 & §1.2).
//!
//! Tracks all configured, discovered, and on-disk models across heterogeneous
//! architectures (`ascend | mlx | cuda | cpu`) and modalities
//! (`llm | vlm | ocr | asr | tts | realtime_h3 | image_gen | embed`), while
//! preserving 100% official DeepSeek/OpenAI `/v1/models` parity and dynamic
//! vision/topology passthrough.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::cluster::policy::ModelPolicy;

use super::capabilities::{
    extract_model_capabilities_from_models_json, ArchKind, DiscoveredHealth, LatencyClass,
    ModelModality, ParallelTopology,
};

/// Three-stage elastic model lifecycle (PRD §1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelLifecycleState {
    #[default]
    Cold,
    Warming,
    Ready,
    Draining,
    Unloaded,
}

impl ModelLifecycleState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Warming => "loading",
            Self::Ready => "loaded",
            Self::Draining => "draining",
            Self::Unloaded => "unloaded",
        }
    }

    pub fn ops_state_str(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Warming => "warming",
            Self::Ready => "ready",
            Self::Draining => "draining",
            Self::Unloaded => "unloaded",
        }
    }
}

/// Complete capability & lifecycle descriptor for a model in the unified catalog.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCatalogEntry {
    pub model_id: String,
    pub display_name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub owned_by: String,
    pub modality: ModelModality,
    pub latency_class: LatencyClass,
    pub vision: bool,
    pub input_modalities: Vec<String>,
    pub output_modalities: Vec<String>,
    /// Never hardcoded — populated only from backend discovery, config.json, or explicit operator policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kdn_profile_id: Option<String>,
    pub memory_footprint_gb: f64,
    #[serde(default)]
    pub supported_arch: Vec<ArchKind>,
    pub min_devices: usize,
    /// True for jitter-sensitive realtime streams (H3, streaming ASR/TTS) that get
    /// dedicated QoS slot & memory headroom protection during co-location.
    pub qos_reserved: bool,
    pub endpoints: Vec<String>,
    pub state: ModelLifecycleState,
    pub replicas: usize,
    pub max_replicas: usize,
    pub pinned: bool,
    pub local_in_process: bool,
    /// Nodes where model weights are verified on local NVMe/disk.
    #[serde(default)]
    pub disk_nodes: BTreeSet<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology: Option<ParallelTopology>,
}

impl ModelCatalogEntry {
    /// Build a catalog entry from an ADR 0005 [`ModelPolicy`].
    pub fn from_cluster_policy(
        policy: &ModelPolicy,
        ready_replicas: usize,
        warming: bool,
    ) -> Self {
        let modality = ModelModality::parse(&policy.modality);
        let vision = policy.vision || modality.supports_vision_by_default();
        let state = if ready_replicas > 0 || policy.local_in_process {
            ModelLifecycleState::Ready
        } else if warming {
            ModelLifecycleState::Warming
        } else {
            ModelLifecycleState::Cold
        };
        let mut supported_arch = if policy.supported_arch.is_empty() {
            vec![ArchKind::Mlx]
        } else {
            policy
                .supported_arch
                .iter()
                .map(|a| ArchKind::parse(a))
                .collect()
        };
        supported_arch.dedup();
        let latency_class = policy
            .latency_class
            .as_deref()
            .map(|s| match s.trim().to_ascii_lowercase().as_str() {
                "realtime" => LatencyClass::Realtime,
                "batch" => LatencyClass::Batch,
                _ => LatencyClass::Interactive,
            })
            .unwrap_or_else(|| modality.default_latency_class());
        let qos_reserved = latency_class == LatencyClass::Realtime || modality.is_realtime_sensitive();
        Self {
            model_id: policy.model_id.clone(),
            display_name: policy.model_id.clone(),
            aliases: policy.aliases.clone(),
            owned_by: if policy.local_in_process {
                "local".to_string()
            } else {
                "ominix-cluster".to_string()
            },
            modality,
            latency_class,
            vision,
            input_modalities: modality.default_input_modalities(vision),
            output_modalities: modality.default_output_modalities(),
            context_window: policy.max_model_len,
            max_output_tokens: policy.max_output_tokens,
            kdn_profile_id: policy.kdn_profile_id.clone(),
            memory_footprint_gb: policy.est_wired_gb,
            supported_arch,
            min_devices: policy.tp_size.max(1),
            qos_reserved,
            endpoints: policy.endpoints_for_modality(),
            state,
            replicas: ready_replicas,
            max_replicas: policy.max_replicas.max(policy.static_upstreams.len()),
            pinned: policy.pinned,
            local_in_process: policy.local_in_process,
            disk_nodes: BTreeSet::new(),
            topology: Some(ParallelTopology {
                tp_size: policy.tp_size.max(1),
                ..ParallelTopology::default()
            }),
        }
    }

    /// Merge dynamically discovered `/health` + `/v1/models` capabilities into this entry.
    /// Guarantees `vision: true` passthrough and updates `input_modalities`, `context_window`,
    /// `max_output_tokens`, and live `ParallelTopology` without fabricating limits.
    pub fn apply_discovered_health(&mut self, disc: &DiscoveredHealth) {
        if disc.capabilities.vision {
            self.vision = true;
            if !self.input_modalities.iter().any(|m| m == "image") {
                if self.input_modalities.is_empty() {
                    self.input_modalities.push("text".into());
                }
                self.input_modalities.push("image".into());
            }
            if !self.endpoints.iter().any(|e| e == "/v1/files") {
                self.endpoints.push("/v1/files".into());
            }
        }
        if let Some(ctx) = disc.capabilities.context_window {
            self.context_window = Some(ctx);
        }
        if let Some(out) = disc.capabilities.max_output_tokens {
            self.max_output_tokens = Some(out);
        }
        if let Some(ref prof) = disc.capabilities.kdn_profile_id {
            self.kdn_profile_id = Some(prof.clone());
        }
        if !self.supported_arch.contains(&disc.capabilities.arch) {
            self.supported_arch.push(disc.capabilities.arch.clone());
        }
        self.topology = Some(disc.capabilities.topology.clone());
    }

    /// Render an official DeepSeek + OpenAI + Octos-compatible `/v1/models` entry.
    pub fn to_openai_model_json(
        &self,
        created: i64,
        env_max_model_len: Option<u64>,
        env_max_output_tokens: Option<u64>,
    ) -> Value {
        let mut obj = json!({
            "id": self.model_id,
            "name": self.display_name,
            "object": "model",
            "created": created,
            "owned_by": self.owned_by,
            "type": self.modality.as_str(),
            "state": self.state.as_str(),
            "vision": self.vision,
            "input_modalities": self.input_modalities,
            "output_modalities": self.output_modalities,
            "latency_class": self.latency_class.as_str(),
            "qos_reserved": self.qos_reserved,
            "replicas": self.replicas,
            "max_replicas": self.max_replicas,
            "pinned": self.pinned,
            "est_wired_gb": self.memory_footprint_gb,
            "tp_size": self.topology.as_ref().map(|t| t.tp_size).unwrap_or(self.min_devices),
            "supported_arch": self.supported_arch,
            "endpoints": self.endpoints,
        });

        let mlen = self.context_window.or(env_max_model_len);
        if matches!(
            self.modality,
            ModelModality::Llm | ModelModality::Vlm | ModelModality::Ocr
        ) {
            if let Some(ctx) = mlen {
                obj["context_window"] = json!(ctx);
                obj["max_model_len"] = json!(ctx);
                obj["context_length"] = json!(ctx);
            }
            if let Some(mout) = self.max_output_tokens.or(env_max_output_tokens).or(mlen) {
                obj["max_output_tokens"] = json!(mout);
            }
        }
        if let Some(ref profile) = self.kdn_profile_id {
            obj["kdn_profile_id"] = json!(profile);
        }
        if let Some(ref topo) = self.topology {
            obj["topology"] = json!(topo);
        }
        if !self.disk_nodes.is_empty() {
            let nodes: Vec<&String> = self.disk_nodes.iter().collect();
            obj["disk_nodes"] = json!(nodes);
        }
        obj
    }
}

/// Co-location resource & QoS headroom calculator (PRD §1.1):
/// Accounts for `wired_mem + kv_budget + headroom_safety_floor` plus reserved
/// capacity for jitter-sensitive realtime models (H3, streaming ASR/TTS).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoLocationBudget {
    pub total_mem_gb: f64,
    pub wired_mem_gb: f64,
    pub kv_budget_gb: f64,
    pub headroom_safety_floor_gb: f64,
    pub realtime_reserved_gb: f64,
}

impl CoLocationBudget {
    /// Available memory budget for admitting a new model of `latency_class`.
    /// Realtime workloads (H3/ASR/TTS) may consume `realtime_reserved_gb`, while
    /// interactive/batch models must leave `realtime_reserved_gb` untouched so
    /// long-context prefill cannot starve duplex audio or trigger macOS watchdog / HBM OOM.
    pub fn available_gb_for(&self, latency_class: LatencyClass) -> f64 {
        let reserved = match latency_class {
            LatencyClass::Realtime => 0.0,
            LatencyClass::Interactive | LatencyClass::Batch => self.realtime_reserved_gb,
        };
        (self.total_mem_gb
            - self.wired_mem_gb
            - self.kv_budget_gb
            - self.headroom_safety_floor_gb
            - reserved)
            .max(0.0)
    }

    pub fn can_admit(&self, footprint_gb: f64, latency_class: LatencyClass) -> bool {
        footprint_gb <= self.available_gb_for(latency_class)
    }
}

/// Thread-safe unified model catalog shared across HTTP, OASP, and Ops APIs.
#[derive(Default)]
pub struct ModelCatalog {
    entries: RwLock<BTreeMap<String, ModelCatalogEntry>>,
}

impl ModelCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn upsert(&self, entry: ModelCatalogEntry) {
        self.entries
            .write()
            .await
            .insert(entry.model_id.clone(), entry);
    }

    pub async fn get(&self, model_or_alias: &str) -> Option<ModelCatalogEntry> {
        let map = self.entries.read().await;
        if let Some(e) = map.get(model_or_alias) {
            return Some(e.clone());
        }
        map.values()
            .find(|e| e.aliases.iter().any(|a| a == model_or_alias))
            .cloned()
    }

    pub async fn list(&self) -> Vec<ModelCatalogEntry> {
        self.entries.read().await.values().cloned().collect()
    }

    /// Record that `node_id` has model weights cached on local NVMe/disk.
    pub async fn record_disk_model(
        &self,
        node_id: &str,
        model_id: &str,
        arch: ArchKind,
        footprint_gb: f64,
        context_window: Option<u64>,
        vision: bool,
        modality: ModelModality,
    ) {
        let mut map = self.entries.write().await;
        let entry = map
            .entry(model_id.to_string())
            .or_insert_with(|| ModelCatalogEntry {
                model_id: model_id.to_string(),
                display_name: model_id.to_string(),
                aliases: Vec::new(),
                owned_by: "ominix-cluster".to_string(),
                modality,
                latency_class: modality.default_latency_class(),
                vision,
                input_modalities: modality.default_input_modalities(vision),
                output_modalities: modality.default_output_modalities(),
                context_window,
                max_output_tokens: None,
                kdn_profile_id: None,
                memory_footprint_gb: footprint_gb,
                supported_arch: vec![arch.clone()],
                min_devices: 1,
                qos_reserved: modality.is_realtime_sensitive(),
                endpoints: modality.default_endpoints(),
                state: ModelLifecycleState::Cold,
                replicas: 0,
                max_replicas: 1,
                pinned: false,
                local_in_process: false,
                disk_nodes: BTreeSet::new(),
                topology: None,
            });
        entry.disk_nodes.insert(node_id.to_string());
        if !entry.supported_arch.contains(&arch) {
            entry.supported_arch.push(arch);
        }
        if vision && !entry.vision {
            entry.vision = true;
            if !entry.input_modalities.iter().any(|m| m == "image") {
                entry.input_modalities.push("image".into());
            }
        }
        if entry.context_window.is_none() {
            entry.context_window = context_window;
        }
    }

    /// Merge live `/health` and optional `/v1/models` probe results into the catalog.
    pub async fn merge_discovered(
        &self,
        disc: &DiscoveredHealth,
        models_json: Option<&Value>,
        owned_by: &str,
    ) {
        let mut map = self.entries.write().await;

        let discovered_models = models_json
            .map(extract_model_capabilities_from_models_json)
            .unwrap_or_default();

        if discovered_models.is_empty() {
            if let Some(ref mid) = disc.model_id {
                let target_key = map
                    .iter()
                    .find(|(k, e)| k.as_str() == mid || e.aliases.iter().any(|a| a == mid))
                    .map(|(k, _)| k.clone())
                    .unwrap_or_else(|| mid.clone());
                let entry = map.entry(target_key.clone()).or_insert_with(|| {
                    let modality = disc
                        .capabilities
                        .modalities
                        .first()
                        .copied()
                        .unwrap_or(if disc.capabilities.vision {
                            ModelModality::Vlm
                        } else {
                            ModelModality::Llm
                        });
                    ModelCatalogEntry {
                        model_id: target_key.clone(),
                        display_name: target_key.clone(),
                        aliases: Vec::new(),
                        owned_by: owned_by.to_string(),
                        modality,
                        latency_class: modality.default_latency_class(),
                        vision: disc.capabilities.vision,
                        input_modalities: modality
                            .default_input_modalities(disc.capabilities.vision),
                        output_modalities: modality.default_output_modalities(),
                        context_window: disc.capabilities.context_window,
                        max_output_tokens: disc.capabilities.max_output_tokens,
                        kdn_profile_id: disc.capabilities.kdn_profile_id.clone(),
                        memory_footprint_gb: 0.0,
                        supported_arch: vec![disc.capabilities.arch.clone()],
                        min_devices: disc.capabilities.topology.tp_size.max(1),
                        qos_reserved: modality.is_realtime_sensitive(),
                        endpoints: modality.default_endpoints(),
                        state: if disc.healthy {
                            ModelLifecycleState::Ready
                        } else {
                            ModelLifecycleState::Cold
                        },
                        replicas: usize::from(disc.healthy),
                        max_replicas: 1,
                        pinned: false,
                        local_in_process: false,
                        disk_nodes: BTreeSet::new(),
                        topology: Some(disc.capabilities.topology.clone()),
                    }
                });
                entry.apply_discovered_health(disc);
                if disc.healthy {
                    entry.state = ModelLifecycleState::Ready;
                    entry.replicas = entry.replicas.max(1);
                }
            }
            return;
        }

        for dm in discovered_models {
            let target_key = map
                .iter()
                .find(|(k, e)| k.as_str() == dm.id || e.aliases.iter().any(|a| a == &dm.id))
                .map(|(k, _)| k.clone())
                .unwrap_or_else(|| dm.id.clone());

            let vision = dm.vision || disc.capabilities.vision;
            let entry = map.entry(target_key.clone()).or_insert_with(|| {
                let modality = if vision {
                    ModelModality::Vlm
                } else {
                    disc.capabilities
                        .modalities
                        .first()
                        .copied()
                        .unwrap_or(ModelModality::Llm)
                };
                ModelCatalogEntry {
                    model_id: target_key.clone(),
                    display_name: target_key.clone(),
                    aliases: Vec::new(),
                    owned_by: owned_by.to_string(),
                    modality,
                    latency_class: modality.default_latency_class(),
                    vision,
                    input_modalities: if dm.input_modalities.is_empty() {
                        modality.default_input_modalities(vision)
                    } else {
                        dm.input_modalities.clone()
                    },
                    output_modalities: if dm.output_modalities.is_empty() {
                        modality.default_output_modalities()
                    } else {
                        dm.output_modalities.clone()
                    },
                    context_window: dm.context_window.or(disc.capabilities.context_window),
                    max_output_tokens: dm
                        .max_output_tokens
                        .or(disc.capabilities.max_output_tokens),
                    kdn_profile_id: dm
                        .kdn_profile_id
                        .clone()
                        .or_else(|| disc.capabilities.kdn_profile_id.clone()),
                    memory_footprint_gb: 0.0,
                    supported_arch: vec![disc.capabilities.arch.clone()],
                    min_devices: disc.capabilities.topology.tp_size.max(1),
                    qos_reserved: modality.is_realtime_sensitive(),
                    endpoints: modality.default_endpoints(),
                    state: if disc.healthy {
                        ModelLifecycleState::Ready
                    } else {
                        ModelLifecycleState::Cold
                    },
                    replicas: usize::from(disc.healthy),
                    max_replicas: 1,
                    pinned: false,
                    local_in_process: false,
                    disk_nodes: BTreeSet::new(),
                    topology: Some(disc.capabilities.topology.clone()),
                }
            });

            entry.apply_discovered_health(disc);
            if dm.vision {
                entry.vision = true;
                if !entry.input_modalities.iter().any(|m| m == "image") {
                    if entry.input_modalities.is_empty() {
                        entry.input_modalities.push("text".into());
                    }
                    entry.input_modalities.push("image".into());
                }
            }
            if let Some(ctx) = dm.context_window {
                entry.context_window = Some(ctx);
            }
            if let Some(out) = dm.max_output_tokens {
                entry.max_output_tokens = Some(out);
            }
            if let Some(prof) = dm.kdn_profile_id {
                entry.kdn_profile_id = Some(prof);
            }
            if disc.healthy {
                entry.state = ModelLifecycleState::Ready;
                entry.replicas = entry.replicas.max(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::capabilities::BackendCapabilities;

    #[tokio::test]
    async fn catalog_merges_vision_and_topology_from_health_and_enforces_qos_budget() {
        let catalog = ModelCatalog::new();

        // Register a cluster LLM policy that didn't statically set modality="vlm"
        let policy: ModelPolicy = serde_json::from_value(json!({
            "model_id": "DeepSeek-V4.1-Flash-1214",
            "modality": "llm",
            "est_wired_gb": 115.0,
            "tp_size": 8,
            "static_upstreams": []
        }))
        .unwrap();
        catalog
            .upsert(ModelCatalogEntry::from_cluster_policy(&policy, 1, false))
            .await;

        // Live Ascend `/health` discovers vision=true + DP2/TP8/EP16 + max_model_len=131072
        let health_json = json!({
            "status": "ok",
            "engine": "ominix-ascend-rust",
            "model": "DeepSeek-V4.1-Flash-1214",
            "mode": "cluster-throughput",
            "dp_size": 2,
            "tp_size": 8,
            "ep_size": 16,
            "nnodes": 2,
            "local_world_size": 8,
            "vision": true,
            "max_model_len": 131072
        });
        let disc = DiscoveredHealth {
            healthy: true,
            model_id: Some("DeepSeek-V4.1-Flash-1214".into()),
            capabilities: BackendCapabilities::from_health_json(&health_json, ArchKind::Ascend),
            latency_ms: 4,
            raw: Some(health_json),
        };
        catalog
            .merge_discovered(&disc, None, "ominix-ascend-rust")
            .await;

        let entry = catalog.get("DeepSeek-V4.1-Flash-1214").await.unwrap();
        assert!(entry.vision);
        assert_eq!(entry.input_modalities, vec!["text", "image"]);
        assert_eq!(entry.context_window, Some(131_072));
        assert_eq!(entry.topology.as_ref().unwrap().ep_size, 16);

        let rendered = entry.to_openai_model_json(1000, None, None);
        assert_eq!(rendered["vision"], true);
        assert_eq!(rendered["input_modalities"], json!(["text", "image"]));
        assert_eq!(rendered["context_window"], 131_072);
        assert_eq!(rendered["max_model_len"], 131_072);
        assert_eq!(rendered["topology"]["dp_size"], 2);

        // Co-location QoS budget protects Realtime H3/ASR/TTS reserve from Interactive/Batch loads
        let budget = CoLocationBudget {
            total_mem_gb: 256.0,
            wired_mem_gb: 150.0,
            kv_budget_gb: 30.0,
            headroom_safety_floor_gb: 56.0, // leaves 20 GiB total
            realtime_reserved_gb: 12.0,     // 8 GiB for interactive/batch, 20 GiB for realtime
        };
        assert!(budget.can_admit(10.0, LatencyClass::Realtime));
        assert!(!budget.can_admit(10.0, LatencyClass::Interactive));
        assert!(budget.can_admit(8.0, LatencyClass::Interactive));
    }
}

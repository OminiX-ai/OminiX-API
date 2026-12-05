//! Shared utility functions

use std::path::PathBuf;

use eyre::Result;

/// Expand `~` prefix to the user's home directory.
///
/// Returns the original string unchanged if it doesn't start with `~/`
/// or if the home directory cannot be determined.
pub fn expand_tilde(path: &str) -> String {
    if path.starts_with("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return format!("{}/{}", home.to_string_lossy(), &path[2..]);
        }
    }
    path.to_string()
}

/// Resolve a HuggingFace Hub cache directory to its snapshot path.
///
/// HuggingFace stores models in `<model_dir>/snapshots/<hash>/`. This function
/// checks for that structure and returns the snapshot path, or the original
/// path if no snapshots directory exists.
pub fn resolve_hf_snapshot(model_dir: &PathBuf) -> Result<PathBuf> {
    let snapshots_dir = model_dir.join("snapshots");
    if snapshots_dir.exists() {
        let snapshot = std::fs::read_dir(&snapshots_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_dir())
            .next()
            .ok_or_else(|| eyre::eyre!("No snapshot found in {:?}", snapshots_dir))?;
        Ok(snapshot.path())
    } else {
        Ok(model_dir.clone())
    }
}

/// Resolve a model ID (e.g. "mlx-community/Qwen3-4B-bf16") by searching
/// standard model hub cache directories.
///
/// Checks the following locations in order:
/// 1. HuggingFace Hub: `~/.cache/huggingface/hub/models--{org}--{model}/`
/// 2. ModelScope: `~/.cache/modelscope/hub/{org}/{model}/`
/// 3. Custom env overrides: `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `MODELSCOPE_CACHE`
///
/// Returns the resolved path with snapshots navigated, or None if not found.
pub fn resolve_from_hub_cache(model_id: &str) -> Option<PathBuf> {
    let home = dirs::home_dir()?;

    // HuggingFace cache: models--{org}--{model} (slashes become --)
    let hf_dir_name = format!("models--{}", model_id.replace('/', "--"));
    let hf_cache_roots = [
        std::env::var("HUGGINGFACE_HUB_CACHE")
            .map(PathBuf::from)
            .ok(),
        std::env::var("HF_HOME")
            .map(|h| PathBuf::from(h).join("hub"))
            .ok(),
        Some(home.join(".cache/huggingface/hub")),
    ];

    for root in hf_cache_roots.iter().flatten() {
        let model_dir = root.join(&hf_dir_name);
        if model_dir.exists() {
            if let Ok(resolved) = resolve_hf_snapshot(&model_dir) {
                tracing::info!("Found model in HuggingFace cache: {:?}", resolved);
                return Some(resolved);
            }
        }
    }

    // ModelScope cache: {org}/{model}
    let ms_cache_roots = [
        std::env::var("MODELSCOPE_CACHE")
            .map(|c| PathBuf::from(c).join("hub"))
            .ok(),
        Some(home.join(".cache/modelscope/hub")),
    ];

    for root in ms_cache_roots.iter().flatten() {
        let model_dir = root.join(model_id);
        if model_dir.exists() {
            tracing::info!("Found model in ModelScope cache: {:?}", model_dir);
            return Some(model_dir);
        }
    }

    None
}

/// Sanitize a voice name to prevent path traversal attacks.
///
/// Only allows alphanumeric characters, hyphens, and underscores.
/// Length must be between 1 and 64 characters.
pub fn sanitize_voice_name(name: &str) -> Result<String> {
    let name = name.trim();
    if name.is_empty() || name.len() > 64 {
        return Err(eyre::eyre!("voice_name must be 1-64 characters"));
    }
    if !name
        .chars()
        .all(|c| c.is_alphanumeric() || c == '-' || c == '_')
    {
        return Err(eyre::eyre!(
            "voice_name may only contain alphanumeric characters, hyphens, and underscores"
        ));
    }
    Ok(name.to_string())
}

/// Validate that a path does not contain traversal components (`..`)
/// and is not an absolute path (unless it starts with a known model directory).
pub fn is_safe_path(path: &str) -> bool {
    if path.contains("..") {
        return false;
    }
    // Allow absolute paths only under known model directories
    if path.starts_with('/') {
        let known_prefixes = [
            "/Users/",              // macOS home dirs
            "/home/",               // Linux home dirs
            "/tmp/",                // temp dirs
        ];
        // Also allow paths under ~/.cache and ~/.OminiX
        if let Some(home) = std::env::var_os("HOME") {
            let home = home.to_string_lossy();
            if path.starts_with(home.as_ref()) {
                return true;
            }
        }
        return known_prefixes.iter().any(|p| path.starts_with(p));
    }
    true
}

/// Extract context length (`max_position_embeddings`, `max_seq_len`, `n_positions`, or
/// `rope_scaling.original_max_position_embeddings * factor`) from a parsed HuggingFace `config.json`.
///
/// Checks top-level fields as well as nested `text_config`, `llm_config`, and `language_config`
/// blocks used by multimodal checkpoints. Returns `None` when not specified rather than inventing
/// a hardcoded fallback.
pub fn parse_context_length_from_config(cfg: &serde_json::Value) -> Option<u64> {
    let candidates = [
        cfg,
        &cfg["text_config"],
        &cfg["llm_config"],
        &cfg["language_config"],
    ];
    for c in candidates {
        for key in ["max_position_embeddings", "max_seq_len", "n_positions"] {
            if let Some(n) = c.get(key).and_then(|v| v.as_u64()).filter(|&n| n > 0) {
                return Some(n);
            }
        }
        if let Some(rs) = c.get("rope_scaling") {
            let orig = rs
                .get("original_max_position_embeddings")
                .and_then(|v| v.as_f64());
            let factor = rs.get("factor").and_then(|v| v.as_f64());
            if let (Some(o), Some(f)) = (orig, factor) {
                let scaled = (o * f).round();
                if scaled > 0.0 && scaled.is_finite() {
                    return Some(scaled as u64);
                }
            }
        }
    }
    None
}

/// Read the model's context length directly from `<model_dir>/config.json`.
pub fn read_context_length_from_dir(model_dir: &std::path::Path) -> Option<u64> {
    let raw = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let cfg: serde_json::Value = serde_json::from_str(&raw).ok()?;
    parse_context_length_from_config(&cfg)
}

/// Read optional `max_output_tokens` from `<model_dir>/generation_config.json` or `config.json`.
pub fn read_max_output_tokens_from_dir(model_dir: &std::path::Path) -> Option<u64> {
    if let Ok(raw) = std::fs::read_to_string(model_dir.join("generation_config.json")) {
        if let Ok(g) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(n) = g
                .get("max_new_tokens")
                .or_else(|| g.get("max_length"))
                .and_then(|v| v.as_u64())
                .filter(|&n| n > 0)
            {
                return Some(n);
            }
        }
    }
    if let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) {
        if let Ok(c) = serde_json::from_str::<serde_json::Value>(&raw) {
            for sub in [&c, &c["text_config"]] {
                if let Some(n) = sub
                    .get("max_output_tokens")
                    .and_then(|v| v.as_u64())
                    .filter(|&n| n > 0)
                {
                    return Some(n);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod context_len_tests {
    use super::*;

    #[test]
    fn parses_top_level_nested_and_rope_scaling_configs() {
        assert_eq!(
            parse_context_length_from_config(&serde_json::json!({
                "max_position_embeddings": 131072
            })),
            Some(131_072)
        );
        assert_eq!(
            parse_context_length_from_config(&serde_json::json!({
                "model_type": "deepseek_v41",
                "text_config": {
                    "max_position_embeddings": 1048576
                }
            })),
            Some(1_048_576)
        );
        assert_eq!(
            parse_context_length_from_config(&serde_json::json!({
                "text_config": {
                    "rope_scaling": {
                        "original_max_position_embeddings": 65536,
                        "factor": 16
                    }
                }
            })),
            Some(1_048_576)
        );
        assert_eq!(parse_context_length_from_config(&serde_json::json!({})), None);
    }
}

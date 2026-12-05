//! DeepSeek-compatible Files API (`/v1/files`, `/files`) and multimodal request
//! normalization / validation (`image_url`, `input_image`, `file_id`, `detail`,
//! HTTP(S) image fetching, role restrictions, and `usage` cache-hit parity).

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::Engine as _;
use image::imageops::FilterType;
use salvo::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio_stream::StreamExt;

use crate::error::render_error;

const MAX_IMAGE_FILE_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (DeepSeek Files API image limit)
const MAX_DOC_FILE_BYTES: usize = 100 * 1024 * 1024; // 100 MiB (DeepSeek Files API document limit)
const MAX_INLINE_OR_URL_IMAGE_BYTES: usize = 32 * 1024 * 1024; // 32 MiB (DeepSeek inline/URL limit)
const MAX_IMAGE_URL_CHARS: usize = 8_192;
const URL_FETCH_TIMEOUT_SECS: u64 = 60;
const LOW_DETAIL_MAX_SIDE: u32 = 512;
const MAX_SIDE_NORMAL: u32 = 8_192;
const MAX_SIDE_MANY_IMAGES: u32 = 4_096;
const MANY_IMAGES_THRESHOLD: usize = 15;
const MIN_EXPIRES_SECONDS: u64 = 3_600; // 1 hour
const MAX_EXPIRES_SECONDS: u64 = 2_592_000; // 30 days

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredFileMeta {
    pub id: String,
    pub object: String,
    pub bytes: u64,
    pub created_at: i64,
    pub filename: String,
    pub purpose: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<i64>,
    #[serde(skip_serializing)]
    #[serde(default)]
    pub content_type: String,
}

fn files_root_dir() -> PathBuf {
    if let Ok(p) = std::env::var("OMINIX_FILES_DIR") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(crate::utils::expand_tilde(trimmed));
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".ominix")
        .join("files")
}

fn ensure_files_dir(root: &Path) -> std::io::Result<()> {
    if !root.exists() {
        std::fs::create_dir_all(root)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(root, std::fs::Permissions::from_mode(0o700));
        }
    }
    Ok(())
}

pub fn is_valid_file_id(id: &str) -> bool {
    let Some(hex_part) = id.strip_prefix("file-api-") else {
        return false;
    };
    hex_part.len() == 32 && hex_part.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Detect image MIME type purely from file magic bytes (ignoring extension / declared MIME,
/// matching DeepSeek API specification).
pub fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return Some("image/jpeg");
    }
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        return Some("image/png");
    }
    if bytes.len() >= 6 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    if bytes.len() >= 2 && &bytes[0..2] == b"BM" {
        return Some("image/bmp");
    }
    if bytes.len() >= 4 && (&bytes[0..4] == b"II*\0" || &bytes[0..4] == b"MM\0*") {
        return Some("image/tiff");
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        let brand = &bytes[8..12];
        if matches!(brand, b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1" | b"msf1") {
            return Some("image/heic");
        }
    }
    None
}

fn save_file_to_dir(
    root: &Path,
    filename: String,
    purpose: String,
    data: &[u8],
    expires_seconds: Option<u64>,
) -> Result<StoredFileMeta, (u16, String)> {
    ensure_files_dir(root).map_err(|e| (500, format!("failed to create files store: {e}")))?;

    let mime = sniff_image_mime(data);
    if mime.is_some() && data.len() > MAX_IMAGE_FILE_BYTES {
        return Err((
            400,
            format!(
                "image file exceeds maximum size of {} bytes",
                MAX_IMAGE_FILE_BYTES
            ),
        ));
    }
    if data.len() > MAX_DOC_FILE_BYTES {
        return Err((
            400,
            format!("file exceeds maximum size of {} bytes", MAX_DOC_FILE_BYTES),
        ));
    }

    let id = format!("file-api-{}", uuid::Uuid::new_v4().simple());
    let now = chrono::Utc::now().timestamp();
    let expires_at = expires_seconds.map(|s| now + s as i64);
    let meta = StoredFileMeta {
        id: id.clone(),
        object: "file".to_string(),
        bytes: data.len() as u64,
        created_at: now,
        filename,
        purpose,
        expires_at,
        content_type: mime.unwrap_or("application/octet-stream").to_string(),
    };

    let data_path = root.join(format!("{id}.bin"));
    let meta_path = root.join(format!("{id}.meta.json"));
    std::fs::write(&data_path, data)
        .map_err(|e| (500, format!("failed to write uploaded file: {e}")))?;
    let meta_json = serde_json::to_vec(&meta)
        .map_err(|e| (500, format!("failed to serialize file metadata: {e}")))?;
    std::fs::write(&meta_path, meta_json)
        .map_err(|e| (500, format!("failed to write file metadata: {e}")))?;

    Ok(meta)
}

fn load_file_meta_from_dir(root: &Path, id: &str) -> Result<StoredFileMeta, (u16, String)> {
    if !is_valid_file_id(id) {
        return Err((400, format!("invalid file_id '{id}'")));
    }
    let meta_path = root.join(format!("{id}.meta.json"));
    let raw = std::fs::read(&meta_path)
        .map_err(|_| (404, format!("file '{id}' not found")))?;
    let meta: StoredFileMeta = serde_json::from_slice(&raw)
        .map_err(|e| (500, format!("corrupt file metadata for '{id}': {e}")))?;
    if let Some(exp) = meta.expires_at {
        if chrono::Utc::now().timestamp() >= exp {
            let _ = std::fs::remove_file(&meta_path);
            let _ = std::fs::remove_file(root.join(format!("{id}.bin")));
            return Err((404, format!("file '{id}' has expired")));
        }
    }
    Ok(meta)
}

fn load_file_bytes_from_dir(root: &Path, id: &str) -> Result<(StoredFileMeta, Vec<u8>), (u16, String)> {
    let meta = load_file_meta_from_dir(root, id)?;
    let data = std::fs::read(root.join(format!("{id}.bin")))
        .map_err(|_| (404, format!("file content for '{id}' not found")))?;
    Ok((meta, data))
}

fn delete_file_from_dir(root: &Path, id: &str) -> Result<(), (u16, String)> {
    if !is_valid_file_id(id) {
        return Err((400, format!("invalid file_id '{id}'")));
    }
    let meta_path = root.join(format!("{id}.meta.json"));
    let bin_path = root.join(format!("{id}.bin"));
    if !meta_path.exists() && !bin_path.exists() {
        return Err((404, format!("file '{id}' not found")));
    }
    let _ = std::fs::remove_file(meta_path);
    let _ = std::fs::remove_file(bin_path);
    Ok(())
}

fn list_files_in_dir(root: &Path) -> Vec<StoredFileMeta> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let now = chrono::Utc::now().timestamp();
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.ends_with(".meta.json") {
            continue;
        }
        let Ok(raw) = std::fs::read(&path) else {
            continue;
        };
        let Ok(meta) = serde_json::from_slice::<StoredFileMeta>(&raw) else {
            continue;
        };
        if meta.expires_at.is_some_and(|exp| now >= exp) {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(root.join(format!("{}.bin", meta.id)));
            continue;
        }
        out.push(meta);
    }
    out.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    out
}

/// POST /v1/files & POST /files — Upload a file (DeepSeek Files API)
#[handler]
pub async fn upload_file(req: &mut Request, res: &mut Response) {
    req.set_secure_max_size(MAX_DOC_FILE_BYTES + 4 * 1024 * 1024);
    let form = match req.form_data().await {
        Ok(f) => f,
        Err(e) => {
            render_error(
                res,
                StatusCode::BAD_REQUEST,
                &format!("failed to parse multipart form: {e}"),
                "invalid_request_error",
            );
            return;
        }
    };

    let purpose = match form.fields.get("purpose").map(|s| s.trim()) {
        Some(p) if !p.is_empty() => p.to_string(),
        _ => {
            render_error(
                res,
                StatusCode::BAD_REQUEST,
                "field 'purpose' is required",
                "invalid_request_error",
            );
            return;
        }
    };

    let anchor = form.fields.get("expires_after[anchor]").map(|s| s.trim());
    let secs_raw = form.fields.get("expires_after[seconds]").map(|s| s.trim());
    let expires_seconds = match (anchor, secs_raw) {
        (None, None) => None,
        (Some(a), Some(s)) => {
            if a != "created_at" {
                render_error(
                    res,
                    StatusCode::BAD_REQUEST,
                    "expires_after[anchor] must be 'created_at'",
                    "invalid_request_error",
                );
                return;
            }
            match s.parse::<u64>() {
                Ok(n) if (MIN_EXPIRES_SECONDS..=MAX_EXPIRES_SECONDS).contains(&n) => Some(n),
                _ => {
                    render_error(
                        res,
                        StatusCode::BAD_REQUEST,
                        "expires_after[seconds] must be between 3600 and 2592000",
                        "invalid_request_error",
                    );
                    return;
                }
            }
        }
        _ => {
            render_error(
                res,
                StatusCode::BAD_REQUEST,
                "both expires_after[anchor] and expires_after[seconds] must be provided together",
                "invalid_request_error",
            );
            return;
        }
    };

    let Some(uploaded) = form.files.get("file") else {
        render_error(
            res,
            StatusCode::BAD_REQUEST,
            "multipart field 'file' is required",
            "invalid_request_error",
        );
        return;
    };

    let filename = uploaded
        .name()
        .map(str::to_string)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "upload.bin".to_string());
    let data = match std::fs::read(uploaded.path()) {
        Ok(b) => b,
        Err(e) => {
            render_error(
                res,
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("failed to read uploaded file: {e}"),
                "server_error",
            );
            return;
        }
    };

    match save_file_to_dir(&files_root_dir(), filename, purpose, &data, expires_seconds) {
        Ok(meta) => {
            res.render(Json(meta));
        }
        Err((code, msg)) => {
            let sc = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST);
            render_error(res, sc, &msg, "invalid_request_error");
        }
    }
}

/// GET /v1/files & GET /files — List uploaded files
#[handler]
pub async fn list_files(res: &mut Response) {
    let files = list_files_in_dir(&files_root_dir());
    res.render(Json(json!({
        "object": "list",
        "data": files
    })));
}

/// GET /v1/files/{id} & GET /files/{id} — Retrieve file metadata
#[handler]
pub async fn get_file(req: &mut Request, res: &mut Response) {
    let id = req.param::<String>("id").unwrap_or_default();
    match load_file_meta_from_dir(&files_root_dir(), &id) {
        Ok(meta) => res.render(Json(meta)),
        Err((code, msg)) => {
            let sc = StatusCode::from_u16(code).unwrap_or(StatusCode::NOT_FOUND);
            render_error(res, sc, &msg, "invalid_request_error");
        }
    }
}

/// GET /v1/files/{id}/content & GET /files/{id}/content — Download raw file bytes
#[handler]
pub async fn get_file_content(req: &mut Request, res: &mut Response) {
    let id = req.param::<String>("id").unwrap_or_default();
    match load_file_bytes_from_dir(&files_root_dir(), &id) {
        Ok((meta, data)) => {
            let ct = if meta.content_type.is_empty() {
                sniff_image_mime(&data).unwrap_or("application/octet-stream")
            } else {
                meta.content_type.as_str()
            };
            if let Ok(hv) = ct.parse() {
                res.headers_mut().insert(salvo::http::header::CONTENT_TYPE, hv);
            }
            let _ = res.write_body(data);
        }
        Err((code, msg)) => {
            let sc = StatusCode::from_u16(code).unwrap_or(StatusCode::NOT_FOUND);
            render_error(res, sc, &msg, "invalid_request_error");
        }
    }
}

/// DELETE /v1/files/{id} & DELETE /files/{id} — Delete an uploaded file
#[handler]
pub async fn delete_file(req: &mut Request, res: &mut Response) {
    let id = req.param::<String>("id").unwrap_or_default();
    match delete_file_from_dir(&files_root_dir(), &id) {
        Ok(()) => {
            res.render(Json(json!({
                "id": id,
                "object": "file",
                "deleted": true
            })));
        }
        Err((code, msg)) => {
            let sc = StatusCode::from_u16(code).unwrap_or(StatusCode::NOT_FOUND);
            render_error(res, sc, &msg, "invalid_request_error");
        }
    }
}

// -----------------------------------------------------------------------------
// DeepSeek Multimodal Preprocessing, Role Validation & Alias Normalization
// -----------------------------------------------------------------------------

fn bytes_contain_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Fast-path check before parsing raw `/v1/chat/completions` JSON bytes.
pub fn needs_deepseek_body_processing(raw: &[u8]) -> bool {
    bytes_contain_subslice(raw, b"image_url")
        || bytes_contain_subslice(raw, b"input_image")
        || bytes_contain_subslice(raw, b"file_id")
        || bytes_contain_subslice(raw, b"deepseek-chat")
        || bytes_contain_subslice(raw, b"deepseek-reasoner")
}

/// Apply DeepSeek API rules using the default configured files directory (`OMINIX_FILES_DIR` or `~/.ominix/files`).
pub async fn prepare_deepseek_value(body: &mut Value) -> Result<(), (u16, String)> {
    prepare_deepseek_request_value(body, &files_root_dir()).await
}

/// Apply DeepSeek API rules to raw `/v1/chat/completions` JSON bytes.
/// Text-only standard requests skip JSON round-tripping entirely.
pub async fn prepare_deepseek_chat_bytes(raw: Vec<u8>) -> Result<Vec<u8>, (u16, String)> {
    if !needs_deepseek_body_processing(&raw) {
        return Ok(raw);
    }
    let mut val: Value = serde_json::from_slice(&raw)
        .map_err(|e| (400, format!("invalid JSON request body: {e}")))?;
    prepare_deepseek_request_value(&mut val, &files_root_dir()).await?;
    serde_json::to_vec(&val).map_err(|e| (500, format!("failed to re-encode request JSON: {e}")))
}

/// Apply DeepSeek API rules in-place on a parsed `/v1/chat/completions` or `/v1/responses` JSON value:
/// - Model alias thinking defaults (`deepseek-reasoner` -> thinking enabled, `deepseek-chat` -> disabled)
/// - Role restriction (reject images in `system`/`developer`/`assistant` messages with HTTP 400)
/// - `image_url` / `file_id` mutual exclusion (`400`)
/// - `detail` validation (`low` | `high` | `original` | `auto`)
/// - `file_id` resolution from local Files API store (ignoring `detail` per DeepSeek spec)
/// - `http(s)://` external image URL fetching (≤ 8192 chars, ≤ 32 MiB, 60s timeout)
/// - Dimension limit enforcement (≤ 8192 px/side, or ≤ 4096 px/side when ≥ 15 images)
/// - `detail: "low"` downscaling to fit `512×512` before forwarding
pub async fn prepare_deepseek_request_value(
    body: &mut Value,
    files_dir: &Path,
) -> Result<(), (u16, String)> {
    apply_model_alias_defaults(body);

    // 1. Validate roles and count total images across messages / input
    let mut total_images = 0usize;
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for msg in msgs {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
            let imgs = count_images_in_content(msg.get("content"));
            if imgs > 0 && matches!(role, "system" | "developer" | "assistant") {
                return Err((
                    400,
                    format!("images are not allowed in '{role}' messages (only 'user' and 'tool' roles are permitted)"),
                ));
            }
            total_images += imgs;
        }
    }
    if let Some(input) = body.get("input").and_then(Value::as_array) {
        for item in input {
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            if item_type == "input_image" || item_type == "image_url" {
                total_images += 1;
                continue;
            }
            let role = item.get("role").and_then(Value::as_str).unwrap_or("");
            let imgs = count_images_in_content(item.get("content"))
                + count_images_in_content(item.get("output"));
            if imgs > 0 && matches!(role, "system" | "developer" | "assistant") {
                return Err((
                    400,
                    format!("images are not allowed in '{role}' messages (only 'user' and tool outputs are permitted)"),
                ));
            }
            total_images += imgs;
        }
    }

    if total_images == 0 {
        return Ok(());
    }

    let max_side = if total_images >= MANY_IMAGES_THRESHOLD {
        MAX_SIDE_MANY_IMAGES
    } else {
        MAX_SIDE_NORMAL
    };

    // 2. Resolve and normalize image blocks in `messages` (Chat Completions)
    if let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) {
        for msg in msgs {
            if let Some(content) = msg.get_mut("content").and_then(Value::as_array_mut) {
                for part in content {
                    normalize_image_part(part, files_dir, max_side, false).await?;
                }
            }
        }
    }

    // 3. Resolve and normalize image blocks in `input` (Responses API)
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        for item in input {
            let is_top_img = matches!(
                item.get("type").and_then(Value::as_str),
                Some("input_image" | "image_url")
            );
            if is_top_img {
                normalize_image_part(item, files_dir, max_side, true).await?;
                continue;
            }
            if let Some(content) = item.get_mut("content").and_then(Value::as_array_mut) {
                for part in content {
                    normalize_image_part(part, files_dir, max_side, true).await?;
                }
            }
            if let Some(output) = item.get_mut("output").and_then(Value::as_array_mut) {
                for part in output {
                    normalize_image_part(part, files_dir, max_side, true).await?;
                }
            }
        }
    }

    Ok(())
}

fn apply_model_alias_defaults(body: &mut Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let has_explicit_thinking = obj.contains_key("thinking")
        || obj.contains_key("enable_thinking")
        || obj.contains_key("thinking_mode")
        || obj.contains_key("reasoning")
        || obj.contains_key("reasoning_effort")
        || obj
            .get("chat_template_kwargs")
            .and_then(Value::as_object)
            .is_some_and(|kw| {
                kw.contains_key("thinking")
                    || kw.contains_key("enable_thinking")
                    || kw.contains_key("thinking_mode")
                    || kw.contains_key("reasoning_effort")
            });
    if has_explicit_thinking {
        return;
    }
    match model.as_str() {
        "deepseek-reasoner" => {
            obj.insert("thinking".into(), json!({"type": "enabled"}));
        }
        "deepseek-chat" => {
            obj.insert("thinking".into(), json!({"type": "disabled"}));
        }
        _ => {}
    }
}

fn count_images_in_content(content: Option<&Value>) -> usize {
    let Some(arr) = content.and_then(Value::as_array) else {
        return 0;
    };
    arr.iter()
        .filter(|part| {
            matches!(
                part.get("type").and_then(Value::as_str),
                Some("image_url" | "input_image")
            )
        })
        .count()
}

async fn normalize_image_part(
    part: &mut Value,
    files_dir: &Path,
    max_side: u32,
    is_responses_api: bool,
) -> Result<(), (u16, String)> {
    let Some(part_type) = part.get("type").and_then(Value::as_str).map(str::to_string) else {
        return Ok(());
    };
    if part_type != "image_url" && part_type != "input_image" {
        return Ok(());
    }

    let Some(map) = part.as_object() else {
        return Err((400, "image content part must be a JSON object".into()));
    };

    let explicit_file_id = map
        .get("file_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (raw_url, detail_from_nested) = match map.get("image_url") {
        Some(Value::String(s)) => (Some(s.trim().to_string()), None),
        Some(Value::Object(inner)) => (
            inner
                .get("url")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string()),
            inner
                .get("detail")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string()),
        ),
        Some(Value::Null) | None => (None, None),
        _ => {
            return Err((
                400,
                "image_url must be a string or an object containing 'url'".into(),
            ))
        }
    };
    let raw_url = raw_url.filter(|s| !s.is_empty());

    if explicit_file_id.is_some() && raw_url.is_some() {
        return Err((
            400,
            "image_url and file_id are mutually exclusive in an image block".into(),
        ));
    }

    let detail = detail_from_nested.or_else(|| {
        map.get("detail")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_string())
    });
    if let Some(ref d) = detail {
        if !matches!(d.as_str(), "low" | "high" | "original" | "auto") {
            return Err((
                400,
                format!("unsupported image detail '{d}'; expected one of: low, high, original, auto"),
            ));
        }
    }

    // Determine source: Files API file_id (either `file_id` field or `url: "file-api-..."`),
    // external HTTP(S) URL, or inline data: URL / file:// URL.
    let (used_file_id, bytes, mime) = if let Some(fid) = explicit_file_id {
        let (_meta, data) = load_file_bytes_from_dir(files_dir, &fid)?;
        let mime = sniff_image_mime(&data).ok_or_else(|| {
            (
                400,
                format!("uploaded file '{fid}' is not a supported image format"),
            )
        })?;
        (true, data, mime)
    } else if let Some(url) = raw_url {
        if url.starts_with("file-api-") {
            let (_meta, data) = load_file_bytes_from_dir(files_dir, &url)?;
            let mime = sniff_image_mime(&data).ok_or_else(|| {
                (
                    400,
                    format!("uploaded file '{url}' is not a supported image format"),
                )
            })?;
            (true, data, mime)
        } else if url.starts_with("http://") || url.starts_with("https://") {
            let (data, mime) = fetch_remote_image(&url).await?;
            (false, data, mime)
        } else if let Some(rest) = url.strip_prefix("data:") {
            let (_header, b64) = rest
                .split_once(',')
                .ok_or_else(|| (400, "malformed data: image URL (missing ',')".into()))?;
            let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
            let data = base64::engine::general_purpose::STANDARD
                .decode(&cleaned)
                .map_err(|e| (400, format!("invalid base64 image data: {e}")))?;
            if data.len() > MAX_INLINE_OR_URL_IMAGE_BYTES {
                return Err((
                    400,
                    format!(
                        "inline image exceeds maximum size of {} bytes",
                        MAX_INLINE_OR_URL_IMAGE_BYTES
                    ),
                ));
            }
            let mime = sniff_image_mime(&data).ok_or_else(|| {
                (
                    400,
                    "inline image data is not a recognized image format (JPEG, PNG, GIF, WebP)".into(),
                )
            })?;
            (false, data, mime)
        } else if url.starts_with("file://") {
            // Pass through local file:// URL untouched if caller explicitly passed one
            return Ok(());
        } else {
            return Err((
                400,
                "image_url must be a data: URL, http(s):// URL, or file-api-... file_id".into(),
            ));
        }
    } else {
        return Err((400, "image block requires either 'image_url' or 'file_id'".into()));
    };

    // Enforce DeepSeek dimension limits & apply `detail: "low"` (512x512) downscaling
    // (per DeepSeek docs, `detail` is ignored when referencing a `file_id`).
    let apply_low_detail = !used_file_id && detail.as_deref() == Some("low");
    let (final_bytes, final_mime) = validate_and_maybe_downscale(bytes, mime, max_side, apply_low_detail)?;
    let data_url = format!(
        "data:{final_mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&final_bytes)
    );

    if let Some(obj) = part.as_object_mut() {
        obj.remove("file_id");
        if is_responses_api && part_type == "input_image" {
            obj.insert("image_url".into(), Value::String(data_url));
        } else {
            let mut img_obj = serde_json::Map::new();
            img_obj.insert("url".into(), Value::String(data_url));
            if let Some(d) = detail {
                img_obj.insert("detail".into(), Value::String(d));
            }
            obj.insert("image_url".into(), Value::Object(img_obj));
        }
    }
    Ok(())
}

async fn fetch_remote_image(url: &str) -> Result<(Vec<u8>, &'static str), (u16, String)> {
    if url.len() > MAX_IMAGE_URL_CHARS {
        return Err((
            400,
            format!("image URL exceeds maximum length of {MAX_IMAGE_URL_CHARS} characters"),
        ));
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(URL_FETCH_TIMEOUT_SECS))
        .build()
        .map_err(|e| (500, format!("failed to build HTTP client: {e}")))?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| (400, format!("failed to fetch image URL: {e}")))?;
    if !resp.status().is_success() {
        return Err((
            400,
            format!("image URL returned HTTP {}", resp.status().as_u16()),
        ));
    }
    if let Some(len) = resp.content_length() {
        if len as usize > MAX_INLINE_OR_URL_IMAGE_BYTES {
            return Err((
                400,
                format!(
                    "remote image exceeds maximum size of {} bytes",
                    MAX_INLINE_OR_URL_IMAGE_BYTES
                ),
            ));
        }
    }
    let mut buf = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| (400, format!("error reading image URL stream: {e}")))?;
        if buf.len() + chunk.len() > MAX_INLINE_OR_URL_IMAGE_BYTES {
            return Err((
                400,
                format!(
                    "remote image exceeds maximum size of {} bytes",
                    MAX_INLINE_OR_URL_IMAGE_BYTES
                ),
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    let mime = sniff_image_mime(&buf).ok_or_else(|| {
        (
            400,
            "remote image URL did not return a supported image format (JPEG, PNG, GIF, WebP)".into(),
        )
    })?;
    Ok((buf, mime))
}

fn validate_and_maybe_downscale(
    bytes: Vec<u8>,
    mime: &'static str,
    max_side: u32,
    low_detail: bool,
) -> Result<(Vec<u8>, &'static str), (u16, String)> {
    // Check header dimensions for formats supported by the `image` crate (JPEG/PNG/GIF/WebP/BMP/TIFF).
    // HEIC is passed directly to macOS ImageIO on `dsv41-serve` unless low-detail resize is needed.
    if let Ok(reader) = image::ImageReader::new(Cursor::new(&bytes)).with_guessed_format() {
        if let Ok((w, h)) = reader.into_dimensions() {
            if w > max_side || h > max_side {
                return Err((
                    400,
                    format!(
                        "image dimensions {w}x{h} exceed maximum allowed side of {max_side}px"
                    ),
                ));
            }
            if low_detail && (w > LOW_DETAIL_MAX_SIDE || h > LOW_DETAIL_MAX_SIDE) {
                let img = image::load_from_memory(&bytes)
                    .map_err(|e| (400, format!("failed to decode image for low detail resize: {e}")))?;
                let resized = img.resize(
                    LOW_DETAIL_MAX_SIDE,
                    LOW_DETAIL_MAX_SIDE,
                    FilterType::CatmullRom,
                );
                let mut out = Vec::new();
                resized
                    .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
                    .map_err(|e| (500, format!("failed to encode resized image: {e}")))?;
                return Ok((out, "image/png"));
            }
        }
    }
    Ok((bytes, mime))
}

// -----------------------------------------------------------------------------
// DeepSeek `usage` Cache-Hit Parity (`prompt_cache_hit_tokens` / `miss_tokens`)
// -----------------------------------------------------------------------------

/// Enrich a Chat Completions JSON object (full response or SSE chunk) with DeepSeek's
/// `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens` fields derived from
/// `prompt_tokens` and `prompt_tokens_details.cached_tokens`.
pub fn enrich_deepseek_usage(val: &mut Value) -> bool {
    let Some(usage) = val.get_mut("usage").and_then(Value::as_object_mut) else {
        return false;
    };
    if usage.contains_key("prompt_cache_hit_tokens")
        && usage.contains_key("prompt_cache_miss_tokens")
    {
        return false;
    }
    let Some(prompt_tokens) = usage.get("prompt_tokens").and_then(Value::as_u64) else {
        return false;
    };
    let cached = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    usage
        .entry("prompt_cache_hit_tokens")
        .or_insert_with(|| json!(cached));
    usage
        .entry("prompt_cache_miss_tokens")
        .or_insert_with(|| json!(prompt_tokens.saturating_sub(cached)));
    true
}

/// Enrich an SSE `data: {...}` line in-flight if it carries a non-null `usage` object.
pub fn enrich_deepseek_sse_line(line: &str) -> Option<String> {
    let payload = line.strip_prefix("data: ")?.trim();
    if payload == "[DONE]" || !payload.contains("\"prompt_tokens\"") {
        return None;
    }
    let mut val: Value = serde_json::from_str(payload).ok()?;
    if !enrich_deepseek_usage(&mut val) {
        return None;
    }
    let serialized = serde_json::to_string(&val).ok()?;
    Some(format!("data: {serialized}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let mut buf = Vec::new();
        img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    }

    #[test]
    fn files_store_roundtrip_expiry_and_magic_sniff() {
        let td = tempfile::tempdir().unwrap();
        let png = make_png(32, 24);
        assert_eq!(sniff_image_mime(&png), Some("image/png"));

        let meta = save_file_to_dir(
            td.path(),
            "slide.bin".into(),
            "user_data".into(),
            &png,
            Some(3600),
        )
        .unwrap();
        assert!(meta.id.starts_with("file-api-"));
        assert_eq!(meta.object, "file");
        assert_eq!(meta.bytes, png.len() as u64);
        assert_eq!(meta.content_type, "image/png");
        assert!(meta.expires_at.is_some());

        let (loaded_meta, loaded_bytes) = load_file_bytes_from_dir(td.path(), &meta.id).unwrap();
        assert_eq!(loaded_meta.id, meta.id);
        assert_eq!(loaded_bytes, png);
        assert_eq!(list_files_in_dir(td.path()).len(), 1);

        delete_file_from_dir(td.path(), &meta.id).unwrap();
        assert!(load_file_meta_from_dir(td.path(), &meta.id).is_err());
    }

    #[tokio::test]
    async fn multimodal_validation_file_id_and_low_detail_downscale() {
        let td = tempfile::tempdir().unwrap();
        let big_png = make_png(1024, 768);
        let big_b64 = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&big_png)
        );
        let meta = save_file_to_dir(td.path(), "chart.png".into(), "user_data".into(), &big_png, None)
            .unwrap();

        // 1. System-role images must be rejected with 400
        let mut sys_img = json!({
            "model": "deepseek-flash",
            "messages": [{
                "role": "system",
                "content": [{"type": "image_url", "image_url": {"url": big_b64}}]
            }]
        });
        let err = prepare_deepseek_request_value(&mut sys_img, td.path())
            .await
            .unwrap_err();
        assert_eq!(err.0, 400);

        // 2. Mutual exclusion between image_url and file_id
        let mut both = json!({
            "model": "deepseek-flash",
            "input": [{
                "role": "user",
                "content": [{
                    "type": "input_image",
                    "image_url": big_b64,
                    "file_id": meta.id
                }]
            }]
        });
        assert_eq!(
            prepare_deepseek_request_value(&mut both, td.path())
                .await
                .unwrap_err()
                .0,
            400
        );

        // 3. detail: "low" downscales 1024x768 -> 512x384
        let mut low_req = json!({
            "model": "deepseek-chat",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "check layout"},
                    {"type": "image_url", "image_url": {"url": big_b64, "detail": "low"}}
                ]
            }]
        });
        prepare_deepseek_request_value(&mut low_req, td.path())
            .await
            .unwrap();
        assert_eq!(low_req["thinking"]["type"], "disabled");
        let resized_url = low_req["messages"][0]["content"][1]["image_url"]["url"]
            .as_str()
            .unwrap();
        let resized_b64 = resized_url.split_once(',').unwrap().1;
        let resized_bytes = base64::engine::general_purpose::STANDARD
            .decode(resized_b64)
            .unwrap();
        let (rw, rh) = image::ImageReader::new(Cursor::new(&resized_bytes))
            .with_guessed_format()
            .unwrap()
            .into_dimensions()
            .unwrap();
        assert_eq!((rw, rh), (512, 384));

        // 4. file_id resolution in Responses API ignores detail="low" and keeps 1024x768
        let mut fid_req = json!({
            "model": "deepseek-reasoner",
            "input": [{
                "role": "user",
                "content": [{
                    "type": "input_image",
                    "file_id": meta.id,
                    "detail": "low"
                }]
            }]
        });
        prepare_deepseek_request_value(&mut fid_req, td.path())
            .await
            .unwrap();
        assert_eq!(fid_req["thinking"]["type"], "enabled");
        let resolved_url = fid_req["input"][0]["content"][0]["image_url"]
            .as_str()
            .unwrap();
        assert!(fid_req["input"][0]["content"][0].get("file_id").is_none());
        let resolved_bytes = base64::engine::general_purpose::STANDARD
            .decode(resolved_url.split_once(',').unwrap().1)
            .unwrap();
        assert_eq!(resolved_bytes, big_png);
    }

    #[test]
    fn usage_enrichment_adds_deepseek_cache_hit_and_miss_tokens() {
        let mut resp = json!({
            "usage": {
                "prompt_tokens": 290,
                "completion_tokens": 50,
                "total_tokens": 340,
                "prompt_tokens_details": {"cached_tokens": 288}
            }
        });
        assert!(enrich_deepseek_usage(&mut resp));
        assert_eq!(resp["usage"]["prompt_cache_hit_tokens"], 288);
        assert_eq!(resp["usage"]["prompt_cache_miss_tokens"], 2);

        let sse = r#"data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":64}}}"#;
        let enriched = enrich_deepseek_sse_line(sse).unwrap();
        assert!(enriched.contains("\"prompt_cache_hit_tokens\":64"));
        assert!(enriched.contains("\"prompt_cache_miss_tokens\":36"));
    }
}

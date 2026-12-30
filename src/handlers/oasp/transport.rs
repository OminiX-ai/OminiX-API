//! Dual OASP/1.0-draft transports:
//! - LAN / Cluster WebSocket (`GET /v1/oasp/ws`)
//! - Same-host Unix Domain Socket (`unix://~/.ominix/oasp.sock`, mode `0600`, `SO_PEERCRED`)

use std::path::{Path, PathBuf};
use std::time::Duration;

use salvo::prelude::*;
use salvo::websocket::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

use crate::handlers::helpers::get_state;
use crate::state::AppState;

use super::dispatch::handle_oasp_frame;
use super::types::PrincipalContext;

pub(crate) fn principal_from_request(req: &Request) -> PrincipalContext {
    if let Some(p) = req
        .headers()
        .get("x-ominix-principal")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let max_prio = req
            .headers()
            .get("x-ominix-max-priority")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(255);
        return PrincipalContext::for_principal(p, false, max_prio);
    }
    PrincipalContext::local_default()
}

/// GET /v1/oasp/ws — LAN / Cluster WebSocket transport for `OASP/1.0-draft`
#[handler]
pub async fn oasp_ws(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?.clone();
    let principal = principal_from_request(req);
    WebSocketUpgrade::new()
        .upgrade(req, res, |ws| handle_oasp_websocket(ws, state, principal))
        .await
}

/// Server-side WebSocket Ping keepalive interval (`OMINIX_OASP_WS_PING_SECS`, default `25s`, `0` disables).
/// Prevents Tailscale/NAT/proxy idle disconnects during long silent video/LLM tasks (e.g. native 720p MAGI-2)
/// even when the client negotiates `engine_state_interval_ms: 0`.
fn ws_ping_interval_secs() -> u64 {
    std::env::var("OMINIX_OASP_WS_PING_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(25)
}

async fn handle_oasp_websocket(mut ws: WebSocket, state: AppState, principal: PrincipalContext) {
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
    let mut state_push_task: Option<tokio::task::JoinHandle<()>> = None;

    let ping_secs = ws_ping_interval_secs();
    let mut ping_interval = (ping_secs > 0).then(|| {
        let mut iv = tokio::time::interval(Duration::from_secs(ping_secs));
        iv.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        iv
    });
    if let Some(iv) = ping_interval.as_mut() {
        // Consume immediate first tick so the first Ping fires after `ping_secs`.
        iv.tick().await;
    }

    loop {
        let msg = tokio::select! {
            maybe_out = out_rx.recv() => {
                if let Some(text) = maybe_out {
                    if ws.send(WsMessage::text(text)).await.is_err() {
                        break;
                    }
                }
                continue;
            }
            _ = async {
                match ping_interval.as_mut() {
                    Some(iv) => {
                        iv.tick().await;
                    }
                    None => std::future::pending::<()>().await,
                }
            } => {
                if ws.send(WsMessage::ping(Vec::new())).await.is_err() {
                    break;
                }
                continue;
            }
            maybe_in = ws.recv() => {
                match maybe_in {
                    Some(Ok(m)) => m,
                    _ => break,
                }
            }
        };
        if msg.is_close() {
            break;
        }
        if msg.is_ping() || msg.is_pong() {
            continue;
        }
        let Ok(text) = msg.as_str() else {
            continue;
        };
        handle_oasp_frame(text, &state, &principal, &out_tx, &mut state_push_task).await;
    }

    if let Some(h) = state_push_task {
        h.abort();
    }
}

/// Resolve the configured Unix Domain Socket path for same-host `OASP/1.0-draft` IPC.
/// Set `OMINIX_OASP_SOCKET=off` to disable the UDS listener.
pub fn resolve_oasp_socket_path() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("OMINIX_OASP_SOCKET") {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    std::env::var_os("HOME").map(|h| Path::new(&h).join(".ominix").join("oasp.sock"))
}

/// Spawn the same-host Unix Domain Socket NDJSON listener (mode `0600`, `SO_PEERCRED` identity).
#[cfg(unix)]
pub fn spawn_oasp_uds_listener(path: PathBuf, state: AppState) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if path.exists() {
        let _ = std::fs::remove_file(&path);
    }
    let listener = tokio::net::UnixListener::bind(&path)?;
    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    tracing::info!(
        "OASP/1.0-draft Unix Domain Socket listening on unix://{} (mode 0600)",
        path.display()
    );

    tokio::spawn(async move {
        loop {
            match listener.accept().await {
                Ok((stream, _addr)) => {
                    let principal = stream
                        .peer_cred()
                        .ok()
                        .map(|cred| {
                            PrincipalContext::for_principal(
                                format!("unix:uid:{}", cred.uid()),
                                true,
                                255,
                            )
                        })
                        .unwrap_or_else(PrincipalContext::local_default);
                    let st = state.clone();
                    tokio::spawn(async move {
                        handle_oasp_uds_conn(stream, st, principal).await;
                    });
                }
                Err(e) => {
                    tracing::warn!("OASP UDS accept error: {e}");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
    });
    Ok(())
}

#[cfg(unix)]
async fn handle_oasp_uds_conn(
    stream: tokio::net::UnixStream,
    state: AppState,
    principal: PrincipalContext,
) {
    let (read_half, mut write_half) = stream.into_split();
    let mut lines = BufReader::new(read_half).lines();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
    let mut state_push_task: Option<tokio::task::JoinHandle<()>> = None;

    loop {
        tokio::select! {
            maybe_out = out_rx.recv() => {
                let Some(mut text) = maybe_out else { break };
                text.push('\n');
                if write_half.write_all(text.as_bytes()).await.is_err() {
                    break;
                }
            }
            maybe_line = lines.next_line() => {
                match maybe_line {
                    Ok(Some(line)) => {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            handle_oasp_frame(trimmed, &state, &principal, &out_tx, &mut state_push_task).await;
                        }
                    }
                    _ => break,
                }
            }
        }
    }

    if let Some(h) = state_push_task {
        h.abort();
    }
}

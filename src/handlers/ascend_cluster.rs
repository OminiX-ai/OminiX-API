//! HTTP handlers for Huawei Ascend 8x910B / 2x8x910B cluster inspection and mode switching:
//! - `GET  /v1/ascend/cluster` — live topology, active mode, per-replica vLLM `/metrics`, and `npu-smi` HBM stats
//! - `POST /v1/ascend/mode`    — switch serving mode (`perf` | `throughput` | `throughput-max` | `2node-colocated` | `2node-pd`)

use salvo::prelude::*;
use serde::Deserialize;
use serde_json::json;

use crate::engines::ascend_cluster::AscendClusterMode;

use super::helpers::get_state;

#[derive(Debug, Deserialize)]
struct SwitchModeRequest {
    mode: String,
    /// When `true` (default), invoke `OMINIX_ASCEND_CTL_SCRIPT switch <mode>` if configured.
    /// When `false`, update the router's active mode metadata only.
    #[serde(default = "default_true")]
    apply: bool,
}

fn default_true() -> bool {
    true
}

/// GET /v1/ascend/cluster — Inspect Ascend 8x910B / 2x8x910B cluster topology, mode, replicas & NPU hardware.
#[handler]
pub async fn ascend_cluster_status(
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let Some(cluster) = state.ascend_cluster.as_ref() else {
        let hw = tokio::task::spawn_blocking(crate::chip::AscendHardware::detect)
            .await
            .ok()
            .flatten();
        res.render(Json(json!({
            "configured": false,
            "message": "Ascend vLLM cluster router not configured; set OMINIX_ASCEND_UPSTREAMS or OMINIX_ASCEND_UPSTREAM_URL",
            "ascend_hardware": hw,
        })));
        return Ok(());
    };
    let status = cluster.cluster_status(state).await;
    res.render(Json(status));
    Ok(())
}

/// POST /v1/ascend/mode — Switch Ascend serving mode (`perf`, `throughput`, `throughput-max`, `2node-colocated`, `2node-pd`).
#[handler]
pub async fn ascend_switch_mode(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let state = get_state(depot)?;
    let Some(cluster) = state.ascend_cluster.as_ref() else {
        crate::error::render_error(
            res,
            salvo::http::StatusCode::SERVICE_UNAVAILABLE,
            "Ascend vLLM cluster router not configured; set OMINIX_ASCEND_UPSTREAMS",
            "unavailable",
        );
        return Ok(());
    };

    let body: SwitchModeRequest = match req.parse_json().await {
        Ok(b) => b,
        Err(e) => {
            crate::error::render_error(
                res,
                salvo::http::StatusCode::BAD_REQUEST,
                &format!("invalid mode switch payload: {e}"),
                "invalid_request_error",
            );
            return Ok(());
        }
    };

    let Some(target) = AscendClusterMode::parse(&body.mode) else {
        crate::error::render_error(
            res,
            salvo::http::StatusCode::BAD_REQUEST,
            &format!(
                "unknown Ascend mode {:?}; supported modes: perf, throughput, throughput-max, 2node-colocated, 2node-pd",
                body.mode
            ),
            "invalid_request_error",
        );
        return Ok(());
    };

    match cluster.switch_mode(target, body.apply).await {
        Ok(val) => {
            res.render(Json(val));
        }
        Err((status, msg)) => {
            let sc = salvo::http::StatusCode::from_u16(status)
                .unwrap_or(salvo::http::StatusCode::BAD_GATEWAY);
            crate::error::render_error(res, sc, &msg, "ascend_mode_switch_error");
        }
    }
    Ok(())
}

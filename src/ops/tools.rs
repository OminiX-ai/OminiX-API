//! Guardrailed Typed Ops Tools (Tier 0 / Tier 1 / Tier 2) with dry-run preview,
//! human approval gating for Tier 2, rollback plans, and full audit trail (PRD §1.7.2).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::cluster::policy::ClusterMode;
use crate::cluster::RebalanceRequest;
use crate::state::AppState;

use super::telemetry::collect_telemetry_snapshot;

/// Three-tier AIOps execution guardrail (PRD §1.7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpsToolTier {
    /// Read-only diagnostics — always auto-allowed.
    Tier0ReadOnly,
    /// Low-risk self-healing — policy-gated auto-exec with rollback metadata.
    Tier1SelfHeal,
    /// High-risk cluster mutation — ALWAYS requires explicit human approval.
    Tier2ApprovalRequired,
}

impl OpsToolTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tier0ReadOnly => "tier0_read_only",
            Self::Tier1SelfHeal => "tier1_self_heal",
            Self::Tier2ApprovalRequired => "tier2_approval_required",
        }
    }
}

/// Machine-readable Ops Tool descriptor (compatible with OpenAI/MCP & `octos-agent` tool specs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsToolDescriptor {
    pub name: String,
    pub tier: OpsToolTier,
    pub description: String,
    pub parameters_schema: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpsToolCallRequest {
    pub tool: String,
    #[serde(default)]
    pub args: Value,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub actor: Option<String>,
    /// Internal bypass set ONLY when executing an already human-approved Tier 2 ticket.
    #[serde(skip)]
    pub approved_bypass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsToolCallResult {
    pub ok: bool,
    pub tool: String,
    pub tier: OpsToolTier,
    pub dry_run: bool,
    /// `"executed" | "dry_run" | "approval_required" | "error"`
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approval_id: Option<String>,
    pub result: Value,
    pub audit_id: String,
}

pub fn list_ops_tools() -> Vec<OpsToolDescriptor> {
    vec![
        OpsToolDescriptor {
            name: "cluster.topology".into(),
            tier: OpsToolTier::Tier0ReadOnly,
            description: "Inspect global cluster nodes, auto-assembled RoCE pods, links, and cluster_epoch.".into(),
            parameters_schema: json!({"type": "object", "properties": {}}),
        },
        OpsToolDescriptor {
            name: "metrics.query".into(),
            tier: OpsToolTier::Tier0ReadOnly,
            description: "Query live 4-layer cluster telemetry (L1 hardware, L2 inference, L3 KDN, L4 OASP agent).".into(),
            parameters_schema: json!({"type": "object", "properties": {}}),
        },
        OpsToolDescriptor {
            name: "node.inspect_hardware".into(),
            tier: OpsToolTier::Tier0ReadOnly,
            description: "Inspect hardware fingerprint, memory headroom, workers, and on-disk models for a node.".into(),
            parameters_schema: json!({"type": "object", "required": ["node_id"], "properties": {"node_id": {"type": "string"}}}),
        },
        OpsToolDescriptor {
            name: "kdn.directory".into(),
            tier: OpsToolTier::Tier0ReadOnly,
            description: "Inspect KdnRouter replicas, health, vision capabilities, and KV directory coverage.".into(),
            parameters_schema: json!({"type": "object", "properties": {}}),
        },
        OpsToolDescriptor {
            name: "incidents.list".into(),
            tier: OpsToolTier::Tier0ReadOnly,
            description: "List active and historical Ops incidents and diagnosis timelines.".into(),
            parameters_schema: json!({"type": "object", "properties": {}}),
        },
        OpsToolDescriptor {
            name: "audit.tail".into(),
            tier: OpsToolTier::Tier0ReadOnly,
            description: "Read the most recent AIOps tool audit log entries.".into(),
            parameters_schema: json!({"type": "object", "properties": {"limit": {"type": "integer"}}}),
        },
        OpsToolDescriptor {
            name: "model.load_on_node".into(),
            tier: OpsToolTier::Tier1SelfHeal,
            description: "Single-Flight on-demand load of a model onto the cluster (with optional preferred node_id).".into(),
            parameters_schema: json!({"type": "object", "required": ["model_id"], "properties": {"model_id": {"type": "string"}, "node_id": {"type": "string"}}}),
        },
        OpsToolDescriptor {
            name: "model.unload".into(),
            tier: OpsToolTier::Tier1SelfHeal,
            description: "Gracefully unload an idle dynamic model replica to reclaim GPU/unified memory.".into(),
            parameters_schema: json!({"type": "object", "required": ["model_id"], "properties": {"model_id": {"type": "string"}, "node_id": {"type": "string"}, "force": {"type": "boolean"}}}),
        },
        OpsToolDescriptor {
            name: "node.cordon".into(),
            tier: OpsToolTier::Tier1SelfHeal,
            description: "Cordon a node so no new inference or model placements are routed to it.".into(),
            parameters_schema: json!({"type": "object", "required": ["node_id"], "properties": {"node_id": {"type": "string"}}}),
        },
        OpsToolDescriptor {
            name: "node.uncordon".into(),
            tier: OpsToolTier::Tier1SelfHeal,
            description: "Uncordon a cordoned node so it resumes serving new traffic and placements.".into(),
            parameters_schema: json!({"type": "object", "required": ["node_id"], "properties": {"node_id": {"type": "string"}}}),
        },
        OpsToolDescriptor {
            name: "cluster.rebalance".into(),
            tier: OpsToolTier::Tier1SelfHeal,
            description: "Trigger an idle-eviction or maintenance sweep to relieve memory pressure.".into(),
            parameters_schema: json!({"type": "object", "properties": {"action": {"type": "string"}, "force": {"type": "boolean"}}}),
        },
        OpsToolDescriptor {
            name: "node.drain_and_leave".into(),
            tier: OpsToolTier::Tier2ApprovalRequired,
            description: "High-risk: drain all workloads from a node and remove it from the cluster (requires human approval).".into(),
            parameters_schema: json!({"type": "object", "required": ["node_id"], "properties": {"node_id": {"type": "string"}, "force": {"type": "boolean"}}}),
        },
        OpsToolDescriptor {
            name: "cluster.switch_mode".into(),
            tier: OpsToolTier::Tier2ApprovalRequired,
            description: "High-risk: switch cluster scheduling mode between mode_a and mode_b (requires human approval).".into(),
            parameters_schema: json!({"type": "object", "required": ["mode"], "properties": {"mode": {"type": "string"}}}),
        },
    ]
}

fn tool_tier(name: &str) -> Option<OpsToolTier> {
    list_ops_tools()
        .into_iter()
        .find(|t| t.name == name)
        .map(|t| t.tier)
}

/// Execute (or dry-run / queue approval for) a typed Ops tool with strict Tier 0/1/2 guardrails.
pub async fn execute_ops_tool(state: &AppState, req: OpsToolCallRequest) -> OpsToolCallResult {
    let actor = req
        .actor
        .clone()
        .unwrap_or_else(|| "ops-client".to_string());
    let Some(tier) = tool_tier(&req.tool) else {
        let audit = state
            .ops
            .record_audit(
                &actor,
                &req.tool,
                OpsToolTier::Tier0ReadOnly,
                req.dry_run,
                req.args.clone(),
                "error",
                json!({"error": "unknown ops tool"}),
            )
            .await;
        return OpsToolCallResult {
            ok: false,
            tool: req.tool,
            tier: OpsToolTier::Tier0ReadOnly,
            dry_run: req.dry_run,
            status: "error".into(),
            approval_id: None,
            result: json!({"error": "unknown ops tool"}),
            audit_id: audit.audit_id,
        };
    };

    // Dry-run preview never mutates state.
    if req.dry_run {
        let preview = json!({
            "would_execute": req.tool,
            "tier": tier.as_str(),
            "requires_human_approval": tier == OpsToolTier::Tier2ApprovalRequired,
            "args": req.args,
        });
        let audit = state
            .ops
            .record_audit(&actor, &req.tool, tier, true, req.args.clone(), "dry_run", preview.clone())
            .await;
        return OpsToolCallResult {
            ok: true,
            tool: req.tool,
            tier,
            dry_run: true,
            status: "dry_run".into(),
            approval_id: None,
            result: preview,
            audit_id: audit.audit_id,
        };
    }

    // Tier 2 high-risk mutation guardrail: ALWAYS require explicit human approval first!
    if tier == OpsToolTier::Tier2ApprovalRequired && !req.approved_bypass {
        let (impact, rollback) = match req.tool.as_str() {
            "node.drain_and_leave" => (
                format!(
                    "Drains managed workers and removes node '{}' from cluster routing.",
                    req.args.get("node_id").and_then(Value::as_str).unwrap_or("unknown")
                ),
                "Re-join node via POST /v1/cluster/nodes/join or restart ominix-node.".to_string(),
            ),
            "cluster.switch_mode" => (
                format!(
                    "Switches cluster scheduling topology mode to '{}'.",
                    req.args.get("mode").and_then(Value::as_str).unwrap_or("unknown")
                ),
                "Invoke cluster.switch_mode with previous mode (mode_a / mode_b).".to_string(),
            ),
            _ => (
                format!("Executes Tier 2 high-risk mutation '{}'", req.tool),
                "Restore prior cluster configuration snapshot.".to_string(),
            ),
        };
        let approval = state
            .ops
            .enqueue_approval(
                req.tool.clone(),
                tier,
                req.args.clone(),
                actor.clone(),
                impact,
                rollback,
            )
            .await;
        let audit = state
            .ops
            .record_audit(
                &actor,
                &req.tool,
                tier,
                false,
                req.args.clone(),
                "approval_required",
                json!({"approval_id": approval.approval_id}),
            )
            .await;
        return OpsToolCallResult {
            ok: true,
            tool: req.tool,
            tier,
            dry_run: false,
            status: "approval_required".into(),
            approval_id: Some(approval.approval_id.clone()),
            result: json!({
                "message": "Tier 2 action queued for human approval",
                "approval": approval,
            }),
            audit_id: audit.audit_id,
        };
    }

    // Execute approved/permitted tool
    let exec_res: Result<Value, String> = match req.tool.as_str() {
        "cluster.topology" => Ok(serde_json::to_value(state.topology_registry.snapshot().await)
            .unwrap_or_else(|_| json!({}))),
        "metrics.query" => Ok(serde_json::to_value(collect_telemetry_snapshot(state).await)
            .unwrap_or_else(|_| json!({}))),
        "node.inspect_hardware" => {
            let nid = req
                .args
                .get("node_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            match state.topology_registry.get_node(nid).await {
                Some(node) => Ok(serde_json::to_value(node).unwrap_or_else(|_| json!({}))),
                None => Err(format!("node '{nid}' not found")),
            }
        }
        "kdn.directory" => Ok(state.kdn_router.snapshot_json().await),
        "incidents.list" => Ok(json!({"incidents": state.ops.list_incidents().await})),
        "audit.tail" => {
            let limit = req
                .args
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(50) as usize;
            Ok(json!({"entries": state.ops.list_audit(limit).await}))
        }
        "model.load_on_node" => {
            let mid = req
                .args
                .get("model_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let nid = req.args.get("node_id").and_then(Value::as_str);
            match state.cluster.as_ref() {
                Some(cluster) => cluster
                    .load_model_single_flight(mid, nid)
                    .await
                    .map_err(|e| e.to_string()),
                None => Err("cluster scheduler is not enabled".into()),
            }
        }
        "model.unload" => {
            let mid = req
                .args
                .get("model_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let nid = req.args.get("node_id").and_then(Value::as_str);
            let force = req.args.get("force").and_then(Value::as_bool).unwrap_or(false);
            match state.cluster.as_ref() {
                Some(cluster) => cluster
                    .unload_model_on_demand(mid, nid, force)
                    .await
                    .map_err(|(_, m)| m),
                None => Err("cluster scheduler is not enabled".into()),
            }
        }
        "node.cordon" | "node.uncordon" => {
            let nid = req
                .args
                .get("node_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let cordoned = req.tool == "node.cordon";
            match state.topology_registry.set_cordoned(nid, cordoned).await {
                Ok((node, snap)) => {
                    if let Some(cluster) = state.cluster.as_ref() {
                        cluster.set_node_schedulable(nid, !cordoned).await;
                    }
                    state.kdn_router.set_node_draining(nid, cordoned).await;
                    Ok(json!({
                        "node_id": node.node_id,
                        "state": node.state,
                        "cluster_epoch": snap.cluster_epoch,
                    }))
                }
                Err((_, m)) => Err(m),
            }
        }
        "cluster.rebalance" => {
            let action = req
                .args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("evict_idle")
                .to_string();
            let force = req.args.get("force").and_then(Value::as_bool).unwrap_or(false);
            match state.cluster.as_ref() {
                Some(cluster) => cluster
                    .rebalance(RebalanceRequest {
                        action: Some(action),
                        force: Some(force),
                        ..Default::default()
                    })
                    .await
                    .map(|r| serde_json::to_value(r).unwrap_or_else(|_| json!({"ok": true})))
                    .map_err(|(_, m)| m),
                None => Err("cluster scheduler is not enabled".into()),
            }
        }
        "node.drain_and_leave" => {
            let nid = req
                .args
                .get("node_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let force = req.args.get("force").and_then(Value::as_bool).unwrap_or(false);
            let evicted = if let Some(cluster) = state.cluster.as_ref() {
                cluster.remove_dynamic_node(nid, force).await
            } else {
                Vec::new()
            };
            state.kdn_router.set_node_draining(nid, true).await;
            state
                .topology_registry
                .leave_node(nid)
                .await
                .map(|snap| {
                    json!({
                        "node_id": nid,
                        "evicted_replicas": evicted,
                        "cluster_epoch": snap.cluster_epoch,
                        "remaining_nodes": snap.nodes.len(),
                    })
                })
                .map_err(|(_, m)| m)
        }
        "cluster.switch_mode" => {
            let mode_str = req.args.get("mode").and_then(Value::as_str).unwrap_or("");
            let Some(mode) = ClusterMode::parse_str(mode_str) else {
                return OpsToolCallResult {
                    ok: false,
                    tool: req.tool,
                    tier,
                    dry_run: false,
                    status: "error".into(),
                    approval_id: None,
                    result: json!({"error": format!("invalid cluster mode '{mode_str}'")}),
                    audit_id: next_ops_id_fallback(state, &actor, tier, req.args).await,
                };
            };
            match state.cluster.as_ref() {
                Some(cluster) => cluster
                    .rebalance(RebalanceRequest {
                        mode: Some(mode),
                        action: Some("sweep".into()),
                        ..Default::default()
                    })
                    .await
                    .map(|r| serde_json::to_value(r).unwrap_or_else(|_| json!({"ok": true})))
                    .map_err(|(_, m)| m),
                None => Err("cluster scheduler is not enabled".into()),
            }
        }
        other => Err(format!("unhandled ops tool '{other}'")),
    };

    match exec_res {
        Ok(val) => {
            let audit = state
                .ops
                .record_audit(&actor, &req.tool, tier, false, req.args, "executed", val.clone())
                .await;
            OpsToolCallResult {
                ok: true,
                tool: req.tool,
                tier,
                dry_run: false,
                status: "executed".into(),
                approval_id: None,
                result: val,
                audit_id: audit.audit_id,
            }
        }
        Err(msg) => {
            let detail = json!({"error": msg});
            let audit = state
                .ops
                .record_audit(&actor, &req.tool, tier, false, req.args, "error", detail.clone())
                .await;
            OpsToolCallResult {
                ok: false,
                tool: req.tool,
                tier,
                dry_run: false,
                status: "error".into(),
                approval_id: None,
                result: detail,
                audit_id: audit.audit_id,
            }
        }
    }
}

async fn next_ops_id_fallback(
    state: &AppState,
    actor: &str,
    tier: OpsToolTier,
    args: Value,
) -> String {
    state
        .ops
        .record_audit(
            actor,
            "cluster.switch_mode",
            tier,
            false,
            args,
            "error",
            json!({"error": "invalid cluster mode"}),
        )
        .await
        .audit_id
}

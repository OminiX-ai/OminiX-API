//! OminiX-API v2 Telemetry Engine, Guardrailed AIOps Tooling, and `octos`-driven
//! Autonomous `OpsLoop` (PRD §1.5 & §1.7).

pub mod ops_loop;
pub mod telemetry;
pub mod tools;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{broadcast, RwLock};

#[allow(unused_imports)]
pub use ops_loop::{
    handle_natural_language_ops, run_ops_loop_cycle_once, OpsAgentRequest, OpsAgentResponse,
    OpsLoopConfig, OpsLoopCycleReport,
};
#[allow(unused_imports)]
pub use telemetry::{
    collect_telemetry_snapshot, detect_anomalies, render_prometheus, DetectedAnomaly,
    TelemetrySnapshot,
};
#[allow(unused_imports)]
pub use tools::{
    execute_ops_tool, list_ops_tools, OpsToolCallRequest, OpsToolCallResult, OpsToolDescriptor,
    OpsToolTier,
};

pub const OPS_API_VERSION: &str = "v1";
const MAX_AUDIT_ENTRIES: usize = 2_048;
const MAX_INCIDENTS: usize = 512;

static OPS_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn next_ops_id(prefix: &str) -> String {
    format!("{prefix}_{}", OPS_SEQ.fetch_add(1, Ordering::Relaxed))
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IncidentSeverity {
    Info,
    Warning,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IncidentStatus {
    Open,
    Mitigating,
    Resolved,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncidentTimelineEntry {
    pub ts_ms: u64,
    pub phase: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsIncident {
    pub incident_id: String,
    pub kind: String,
    pub severity: IncidentSeverity,
    pub status: IncidentStatus,
    pub target: String,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diagnosis: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_used: Option<String>,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub timeline: Vec<IncidentTimelineEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalStatus {
    Pending,
    Approved,
    Rejected,
    Executed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsApproval {
    pub approval_id: String,
    pub tool: String,
    pub tier: OpsToolTier,
    pub args: Value,
    pub requested_by: String,
    pub impact_summary: String,
    pub rollback_plan: String,
    pub status: ApprovalStatus,
    pub created_at_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decided_at_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decided_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_result: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub audit_id: String,
    pub ts_ms: u64,
    pub actor: String,
    pub tool: String,
    pub tier: OpsToolTier,
    pub dry_run: bool,
    pub args: Value,
    pub outcome: String,
    pub detail: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event_type", rename_all = "snake_case")]
pub enum OpsEvent {
    IncidentOpened { incident: OpsIncident },
    IncidentUpdated { incident: OpsIncident },
    ApprovalRequested { approval: OpsApproval },
    ApprovalDecided { approval: OpsApproval },
    AuditRecorded { entry: AuditEntry },
    OpsCycleCompleted { report: OpsLoopCycleReport },
}

/// Shared AIOps state engine backing `/v1/ops/*` APIs and the `octos` `OpsLoop`.
pub struct OpsEngine {
    pub config: OpsLoopConfig,
    incidents: RwLock<Vec<OpsIncident>>,
    approvals: RwLock<Vec<OpsApproval>>,
    audit_log: RwLock<VecDeque<AuditEntry>>,
    event_tx: broadcast::Sender<OpsEvent>,
}

impl Default for OpsEngine {
    fn default() -> Self {
        Self::new(OpsLoopConfig::from_env())
    }
}

impl OpsEngine {
    pub fn new(config: OpsLoopConfig) -> Self {
        let (event_tx, _) = broadcast::channel(256);
        Self {
            config,
            incidents: RwLock::new(Vec::new()),
            approvals: RwLock::new(Vec::new()),
            audit_log: RwLock::new(VecDeque::new()),
            event_tx,
        }
    }

    pub fn subscribe_events(&self) -> broadcast::Receiver<OpsEvent> {
        self.event_tx.subscribe()
    }

    pub async fn record_audit(
        &self,
        actor: impl Into<String>,
        tool: impl Into<String>,
        tier: OpsToolTier,
        dry_run: bool,
        args: Value,
        outcome: impl Into<String>,
        detail: Value,
    ) -> AuditEntry {
        let entry = AuditEntry {
            audit_id: next_ops_id("aud"),
            ts_ms: now_ms(),
            actor: actor.into(),
            tool: tool.into(),
            tier,
            dry_run,
            args,
            outcome: outcome.into(),
            detail,
        };
        {
            let mut log = self.audit_log.write().await;
            if log.len() >= MAX_AUDIT_ENTRIES {
                log.pop_front();
            }
            log.push_back(entry.clone());
        }
        let _ = self.event_tx.send(OpsEvent::AuditRecorded {
            entry: entry.clone(),
        });
        entry
    }

    pub async fn list_audit(&self, limit: usize) -> Vec<AuditEntry> {
        let log = self.audit_log.read().await;
        log.iter().rev().take(limit.clamp(1, 500)).cloned().collect()
    }

    /// Open a new incident (deduplicating against an already-open incident with identical `kind` + `target`).
    pub async fn open_or_update_incident(&self, anomaly: &DetectedAnomaly) -> (OpsIncident, bool) {
        let now = now_ms();
        let mut list = self.incidents.write().await;
        if let Some(existing) = list.iter_mut().find(|i| {
            i.status != IncidentStatus::Resolved
                && i.kind == anomaly.kind
                && i.target == anomaly.target
        }) {
            existing.updated_at_ms = now;
            existing.summary = anomaly.summary.clone();
            existing.severity = anomaly.severity;
            let cloned = existing.clone();
            drop(list);
            let _ = self.event_tx.send(OpsEvent::IncidentUpdated {
                incident: cloned.clone(),
            });
            return (cloned, false);
        }

        let inc = OpsIncident {
            incident_id: next_ops_id("inc"),
            kind: anomaly.kind.clone(),
            severity: anomaly.severity,
            status: IncidentStatus::Open,
            target: anomaly.target.clone(),
            summary: anomaly.summary.clone(),
            diagnosis: None,
            model_used: None,
            created_at_ms: now,
            updated_at_ms: now,
            timeline: vec![IncidentTimelineEntry {
                ts_ms: now,
                phase: "detect".into(),
                summary: anomaly.summary.clone(),
            }],
        };
        if list.len() >= MAX_INCIDENTS {
            list.remove(0);
        }
        list.push(inc.clone());
        drop(list);
        let _ = self.event_tx.send(OpsEvent::IncidentOpened {
            incident: inc.clone(),
        });
        (inc, true)
    }

    pub async fn append_incident_note(
        &self,
        incident_id: &str,
        phase: &str,
        summary: String,
        diagnosis: Option<String>,
        model_used: Option<String>,
        new_status: Option<IncidentStatus>,
    ) -> Option<OpsIncident> {
        let now = now_ms();
        let mut list = self.incidents.write().await;
        let inc = list.iter_mut().find(|i| i.incident_id == incident_id)?;
        inc.updated_at_ms = now;
        if let Some(d) = diagnosis {
            inc.diagnosis = Some(d);
        }
        if let Some(m) = model_used {
            inc.model_used = Some(m);
        }
        if let Some(st) = new_status {
            inc.status = st;
        }
        inc.timeline.push(IncidentTimelineEntry {
            ts_ms: now,
            phase: phase.to_string(),
            summary,
        });
        let cloned = inc.clone();
        drop(list);
        let _ = self.event_tx.send(OpsEvent::IncidentUpdated {
            incident: cloned.clone(),
        });
        Some(cloned)
    }

    pub async fn resolve_incident(&self, incident_id: &str, note: Option<String>) -> Option<OpsIncident> {
        self.append_incident_note(
            incident_id,
            "resolved",
            note.unwrap_or_else(|| "marked resolved".to_string()),
            None,
            None,
            Some(IncidentStatus::Resolved),
        )
        .await
    }

    pub async fn list_incidents(&self) -> Vec<OpsIncident> {
        self.incidents.read().await.iter().rev().cloned().collect()
    }

    pub async fn enqueue_approval(
        &self,
        tool: String,
        tier: OpsToolTier,
        args: Value,
        requested_by: String,
        impact_summary: String,
        rollback_plan: String,
    ) -> OpsApproval {
        let approval = OpsApproval {
            approval_id: next_ops_id("apr"),
            tool,
            tier,
            args,
            requested_by,
            impact_summary,
            rollback_plan,
            status: ApprovalStatus::Pending,
            created_at_ms: now_ms(),
            decided_at_ms: None,
            decided_by: None,
            execution_result: None,
        };
        self.approvals.write().await.push(approval.clone());
        let _ = self.event_tx.send(OpsEvent::ApprovalRequested {
            approval: approval.clone(),
        });
        approval
    }

    pub async fn list_approvals(&self) -> Vec<OpsApproval> {
        self.approvals.read().await.iter().rev().cloned().collect()
    }

    pub async fn get_approval(&self, approval_id: &str) -> Option<OpsApproval> {
        self.approvals
            .read()
            .await
            .iter()
            .find(|a| a.approval_id == approval_id)
            .cloned()
    }

    pub async fn update_approval(
        &self,
        approval_id: &str,
        status: ApprovalStatus,
        decided_by: String,
        execution_result: Option<Value>,
    ) -> Option<OpsApproval> {
        let mut list = self.approvals.write().await;
        let a = list.iter_mut().find(|a| a.approval_id == approval_id)?;
        a.status = status;
        a.decided_at_ms = Some(now_ms());
        a.decided_by = Some(decided_by);
        a.execution_result = execution_result;
        let cloned = a.clone();
        drop(list);
        let _ = self.event_tx.send(OpsEvent::ApprovalDecided {
            approval: cloned.clone(),
        });
        Some(cloned)
    }

    pub fn publish_cycle_report(&self, report: OpsLoopCycleReport) {
        let _ = self.event_tx.send(OpsEvent::OpsCycleCompleted { report });
    }
}

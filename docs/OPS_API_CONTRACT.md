# OminiX-API v2 — Ops, Cluster & Models HTTP / SSE / WebSocket Contract (`v1`)

> **Audience**: Standalone browser consoles (e.g., `OminiX-Console` / Vite SPA), Prometheus scrapers, `octos` AIOps agents, and `ominix-node` host daemons.  
> **Contract Version**: `v1` (negotiable via `GET /v1/ops/version`)

---

## 1. Base URL, Authentication, CORS & Streaming Conventions

### Authentication
- All `/v1/*` and root DeepSeek routes (`/models`, `/chat/completions`, `/responses`, `/files`) sit behind `Authorization: Bearer <OMINIX_API_KEY>` when `OMINIX_API_KEY` (or `OMINIX_API_KEY_FILE`) is configured.
- Loopback requests (`127.0.0.1` / `::1`) and `OPTIONS` CORS preflight requests are exempted from Bearer checks.
- `/health`, `/readyz`, `/version`, and `/metrics` are unauthenticated observability endpoints.

### CORS (`OMINIX_CORS_ALLOW_ORIGIN`)
- Configured via `OMINIX_CORS_ALLOW_ORIGIN`:
  - Unset (default in MLX/cluster mode): echoes the requesting `Origin` (e.g., `http://localhost:5173`) with `Vary: Origin`, or `*` when no `Origin` header is present.
  - `*`: allows all origins.
  - Comma-separated list (e.g., `http://localhost:5173,https://console.ominix.ai`): echoes matched origins only.
  - `none` / `disabled`: disables CORS headers.
- Allowed methods: `GET, POST, PUT, PATCH, DELETE, OPTIONS` (`OPTIONS` preflight returns `204 No Content`).
- Allowed headers: `Authorization, Content-Type, Accept, Cache-Control, Last-Event-ID, X-Requested-With`.
- Exposed headers:
  - `X-OminiX-Replica-Id`
  - `X-OminiX-Node-Id`
  - `X-OminiX-Kdn-Policy` (`FullLossless` | `ElideSwaTailLossless` | `AsymmetricWan`)
  - `X-OminiX-Kdn-Swa-Tail` (trailing SWA window tokens recomputed locally on Edge)
  - `X-OminiX-Kdn-Origin` (OriginPrefill replica ID when cross-hardware KDN offload succeeded)
  - `X-OminiX-Kdn-Ctx-Id` (Edge-hydrated KV context ID returned by `POST /v1/oasp/kv/import`)
  - `X-OminiX-Cluster-Epoch`

### Dual SSE + WebSocket Streaming
All three `/v1/ops/*/stream` endpoints support **both** standard browser `EventSource` (SSE) and WebSocket on the same URL:
- **SSE (default `GET`)**:
  - Headers: `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache, no-transform`, `Connection: keep-alive`, `X-Accel-Buffering: no`.
  - Immediately flushes an initial snapshot event on connect.
  - Emits periodic heartbeat comment frames `: heartbeat <unix_ms>\n\n` every `15000ms` (configurable via `?heartbeat_ms=100..60000`).
- **WebSocket (`Upgrade: websocket`)**:
  - Pushes JSON text frames with the same schema wrapped as `{"kind": "<event>", "payload": ...}` (or raw `TopologySnapshot` on `/v1/ops/topology/stream`).

---

## 2. Health & Prometheus Endpoints

### `GET /health`
Returns gateway liveness JSON (`{"status": "healthy", ...}`).

### `GET /readyz`
Returns readiness status (`200` when ready, `503` otherwise).

### `GET /metrics`
Content-Type: `text/plain; version=0.0.4; charset=utf-8` (Prometheus exposition format).

| Metric | Type | Labels | Layer |
|---|---|---|---|
| `ominix_cluster_epoch` | gauge | — | Control Plane |
| `ominix_node_ready` | gauge | `node`, `arch` | L1 Hardware |
| `ominix_node_wired_gib` | gauge | `node` | L1 Hardware |
| `ominix_node_free_reclaimable_gib` | gauge | `node` | L1 Hardware |
| `ominix_replica_healthy` | gauge | `replica`, `node`, `arch` | L2 Inference |
| `ominix_replica_active_slots` | gauge | `replica`, `node` | L2 Inference |
| `ominix_replica_kv_entries` | gauge | `replica`, `node` | L2/L3 KV |
| `ominix_kdn_routed_total` | counter | — | L3 LMKDN |
| `ominix_kdn_kv_hits_total` | counter | — | L3 LMKDN |
| `ominix_kdn_unhealthy_exclusions_total` | counter | — | L3 LMKDN |
| `ominix_kdn_tier_hits_total` | counter | `tier` (`l1`,`l15`,`l2`,`l3`) | L3 LMKDN |
| `ominix_kdn_kv_misses_total` | counter | — | L3 LMKDN |
| `ominix_kdn_chunks_transferred_total` | counter | — | L3 LMKDN |
| `ominix_kdn_chunks_deduplicated_total` | counter | — | L3 LMKDN |
| `ominix_kdn_wire_bytes_transferred_total` | counter | — | L3 LMKDN |
| `ominix_kdn_compression_bytes_saved_total` | counter | — | L3 LMKDN |
| `ominix_kdn_prefill_offloads_total` | counter | `outcome` (`decided`,`succeeded`,`fallback_colocated`,`local_edge`) | L3 LMKDN |
| `ominix_kdn_transfer_policy_total` | counter | `policy` (`full_lossless`,`elide_swa_tail_lossless`,`asymmetric_wan`) | L3 LMKDN |
| `ominix_kdn_swa_recompute_hints_total` | counter | — | L3 LMKDN |
| `ominix_kdn_swa_recompute_tokens_total` | counter | — | L3 LMKDN |
| `ominix_oasp_contexts_total` | gauge | — | L4 Agent |
| `ominix_oasp_tasks_active` | gauge | — | L4 Agent |
| `ominix_active_responses` | gauge | — | L4 Agent |

---

## 3. Versioned Ops Control Plane (`/v1/ops/*`)

### `GET /v1/ops/version`
Negotiates contract version, active `octos` runtime config, and endpoint manifest.
```json
{
  "api_version": "v1",
  "service": "ominix-api",
  "version": "1.2.0",
  "cluster_epoch": 4,
  "ops_loop": {
    "runtime": "octos",
    "octos_bin": "/Users/ms001/.local/bin/octos",
    "octos_api_type": "openai",
    "enabled": false,
    "primary_model": "Qwen4-35B-A3B-oQ4e-mtp",
    "escalation_model": "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
    "auto_heal_tier1": false,
    "oasp_socket": "/tmp/ominix-oasp.sock"
  },
  "streams": [
    "/v1/ops/topology/stream",
    "/v1/ops/telemetry/stream",
    "/v1/ops/incidents/stream"
  ],
  "endpoints": [
    "/metrics",
    "/v1/ops/version",
    "/v1/ops/topology",
    "/v1/ops/telemetry",
    "/v1/ops/models",
    "/v1/ops/models/load",
    "/v1/ops/models/unload",
    "/v1/ops/incidents",
    "/v1/ops/approvals",
    "/v1/ops/audit",
    "/v1/ops/tools",
    "/v1/ops/tools/execute",
    "/v1/ops/mcp",
    "/v1/ops/agent/diagnose",
    "/v1/ops/agent/chat"
  ]
}
```

### `GET /v1/ops/topology` & `GET /v1/ops/topology/stream`
Returns `TopologySnapshot` (also sets header `X-OminiX-Cluster-Epoch`).  
SSE event name: `topology`.
```json
{
  "api_version": "v1",
  "cluster_epoch": 4,
  "ts_ms": 1766450000000,
  "nodes": [
    {
      "node_id": "ms001",
      "agent_url": "http://127.0.0.1:18091",
      "worker_host": "127.0.0.1",
      "state": "ready",
      "roles": ["deepseek", "asr", "tts"],
      "dedicated_elastic": false,
      "preference_penalty_gb": 0.0,
      "port_range_start": 8010,
      "port_range_end": 8050,
      "soft_wired_gb": 185.0,
      "hard_wired_gb": 200.0,
      "hardware": {
        "arch": "mlx",
        "chip": "Apple M3 Ultra",
        "device_count": 1,
        "total_mem_gb": 256.0,
        "hbm_per_device_gb": 256.0,
        "nvme_free_gb": 1200.0,
        "roce_fabric_id": null,
        "link_bandwidth_gbps": 80.0,
        "supported_engines": ["dsv41-serve", "qwen4-serve"]
      },
      "memory": {
        "total_gb": 256.0,
        "wired_gb": 115.2,
        "active_gb": 24.5,
        "inactive_gb": 30.1,
        "free_gb": 86.2,
        "compressed_gb": 0.4,
        "free_reclaimable_gb": 116.3,
        "page_size_bytes": 16384
      },
      "gpu_util_pct": 12.5,
      "disk_models": [
        {
          "model_id": "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
          "path": "/Users/Shared/models/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
          "size_bytes": 120000000000,
          "format": "safetensors",
          "context_window": 131072,
          "has_vision": true
        }
      ],
      "workers": [],
      "joined_at_ms": 1766440000000,
      "last_heartbeat_ms": 1766450000000,
      "heartbeat_ttl_ms": 15000,
      "dynamic": true
    }
  ],
  "pods": [
    {
      "pod_id": "pod-roce-ascend-01",
      "fabric_id": "roce-ascend-01",
      "arch": "ascend",
      "member_nodes": ["bms-910b-01", "bms-910b-02"],
      "ready_nodes": 2,
      "total_devices": 16,
      "total_mem_gb": 1024.0,
      "state": "ready"
    }
  ],
  "links": [
    {
      "from_node": "bms-910b-01",
      "to_node": "ms001",
      "rtt_ms": 1.0,
      "bandwidth_gbps": 9.4,
      "packet_loss_pct": 0.0,
      "measured_at_ms": 1766450000000,
      "transport": "kdn",
      "label": "10 GbE KDN Origin→Edge"
    }
  ]
}
```
Node `state` enum: `"joining" | "ready" | "cordoned" | "draining" | "offline" | "left"`.

### `GET /v1/ops/telemetry` & `GET /v1/ops/telemetry/stream`
Returns 4-layer `TelemetrySnapshot` (L1 Hardware, L2 Inference, L3 LMKDN, L4 OASP Agent).  
Query params on stream: `?interval_ms=2000&heartbeat_ms=15000`.  
SSE event names: `telemetry`, `ops_event`.
```json
{
  "api_version": "v1",
  "ts_ms": 1766450000000,
  "cluster_epoch": 4,
  "l1_hardware": {
    "nodes": [
      {
        "node_id": "ms001",
        "state": "ready",
        "arch": "mlx",
        "chip": "Apple M3 Ultra",
        "device_count": 1,
        "total_mem_gb": 256.0,
        "wired_gb": 115.2,
        "free_reclaimable_gb": 116.3,
        "gpu_util_pct": 12.5,
        "workers_count": 1,
        "disk_models_count": 3
      }
    ],
    "pods": [],
    "links": []
  },
  "l2_inference": {
    "kdn_replicas": [
      {
        "replica_id": "origin-910b-1",
        "node_id": "bms-910b-01",
        "base_url": "http://10.0.0.10:8013",
        "models": ["DeepSeek-V4.1-Flash-1214"],
        "engine": "ominix-ascend-rust",
        "arch": "ascend",
        "role": "origin_prefill",
        "healthy": true,
        "draining": false,
        "vision": true,
        "oasp_native": true,
        "active_slots": 1,
        "max_slots": 8,
        "waiting_count": 0,
        "latency_ms": 2,
        "last_health_ms": 1766450000000,
        "consecutive_failures": 0,
        "prefix_hits": 42,
        "context_window": 131072,
        "max_output_tokens": 65536,
        "topology": {
          "dp_size": 2,
          "tp_size": 8,
          "ep_size": 16,
          "nnodes": 2,
          "local_world_size": 8
        },
        "kdn_tcp_addr": "10.0.0.10:19080",
        "kv_entries": 128,
        "kv_ram_entries": 96,
        "kv_disk_entries": 32,
        "kv_l3_entries": 0,
        "kv_epoch": 3
      }
    ],
    "cluster_total_loads": 2,
    "cluster_total_evictions": 0,
    "cluster_total_scale_outs": 0,
    "cluster_contention_deferrals": 0,
    "cluster_wired_cap_rejections": 0
  },
  "l3_kdn": {
    "total_kv_entries": 128,
    "total_ram_entries": 96,
    "total_disk_entries": 32,
    "total_l3_entries": 0,
    "router_metrics": {
      "total_routed": 500,
      "total_kv_directory_hits": 420,
      "total_hrw_affinity_hits": 60,
      "total_unhealthy_exclusions": 0,
      "total_origin_prefill_offloads": 14
    },
    "data_plane": {
      "prefill_offload_decisions_total": 14,
      "prefill_local_edge_decisions_total": 486,
      "prefill_offloads_succeeded_total": 14,
      "prefill_fallbacks_colocated_total": 0,
      "policy_full_lossless_total": 0,
      "policy_elide_swa_tail_total": 14,
      "policy_asymmetric_wan_total": 0,
      "swa_recompute_hints_total": 14,
      "swa_recompute_tokens_total": 1792,
      "kdn_chunks_transferred_total": 28,
      "kdn_chunks_deduplicated_total": 112,
      "kdn_wire_bytes_transferred_total": 58327040,
      "kdn_raw_bytes_before_compression_total": 209715200,
      "kdn_compression_bytes_saved_total": 151388160,
      "l1_hits_total": 0,
      "l15_hits_total": 400,
      "l2_hits_total": 20,
      "l3_hits_total": 0,
      "kv_misses_total": 80
    },
    "cluster_prefix_affinity_hits": 420,
    "cluster_requests_routed": 500
  },
  "l4_agent": {
    "active_responses": 1,
    "stored_responses": 12,
    "oasp": {
      "engine_epoch_id": "ep_1766450000_1234",
      "contexts_total": 8,
      "pinned_contexts": 2,
      "tasks_total": 24,
      "tasks_active": 1,
      "tasks_completed": 23,
      "tasks_failed": 0,
      "tasks_cancelled": 0,
      "groups_total": 1,
      "groups_open": 0
    },
    "traces": [
      {
        "task_id": "task_1",
        "session_id": "agent-session-01",
        "ctx_id": "ctx_1",
        "group_id": "grp_1",
        "model": "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
        "modality": "llm",
        "replica_id": "dsv41-ms001-static",
        "status": "completed",
        "ttft_ms": 42,
        "total_ms": 680,
        "prompt_tokens": 1024,
        "completion_tokens": 128,
        "cached_tokens": 768,
        "created_at_ms": 1766450000000,
        "updated_at_ms": 1766450000680
      }
    ]
  }
}
```

### `GET /v1/ops/models`, `POST /v1/ops/models/load`, `POST /v1/ops/models/unload`
- `GET /v1/ops/models` returns `{"api_version": "v1", "models": ModelCatalogEntry[], "kdn": {"replicas": [...], "metrics": {...}, "data_plane": {...}}}`.
- `POST /v1/ops/models/load`: Request `{"model_id": "Qwen4-35B-A3B-oQ4e-mtp", "node_id": "ms004"}` (`model` alias accepted; `node_id` optional) → Single-Flight on-demand load, returns `OpsToolCallResult`.
- `POST /v1/ops/models/unload`: Request `{"model_id": "Qwen4-35B-A3B-oQ4e-mtp", "node_id": "ms004", "force": false}` → Graceful unload, returns `OpsToolCallResult`.

### Incidents & Approvals
- `GET /v1/ops/incidents` → `{"api_version": "v1", "incidents": OpsIncident[]}`
- `GET /v1/ops/incidents/stream` → SSE (`incidents_snapshot` + live `ops_event` + `: heartbeat`) or WS.
- `POST /v1/ops/incidents/{id}/resolve` → Body `{"note": "optional"}` → `{"ok": true, "incident": OpsIncident}`.
- `GET /v1/ops/approvals` → `{"api_version": "v1", "approvals": OpsApproval[]}`
- `POST /v1/ops/approvals/{id}/approve` → Body `{"decided_by": "sre-alice"}` → executes queued Tier 2 tool and returns `{"ok": bool, "approval": OpsApproval, "execution": OpsToolCallResult}`.
- `POST /v1/ops/approvals/{id}/reject` → Body `{"decided_by": "sre-alice"}` → `{"ok": true, "approval": OpsApproval}`.
- `GET /v1/ops/audit?limit=100` → `{"api_version": "v1", "entries": AuditEntry[]}`.

### Typed Ops Tools, MCP Bridge & `octos` AIOps Agent
- `GET /v1/ops/tools` → lists all 13 typed tools with `tier` (`tier0_read_only` | `tier1_self_heal` | `tier2_approval_required`) and JSON Schema.
- `POST /v1/ops/tools/execute` → Body: `{"tool": "node.cordon", "args": {"node_id": "ms004"}, "dry_run": true, "actor": "console"}`.
  - Tier 0 executes immediately.
  - Tier 1 executes (or previews when `dry_run: true`).
  - Tier 2 ALWAYS returns `status: "approval_required"` + `approval_id` unless approved via `/v1/ops/approvals/{id}/approve`.
- `POST /v1/ops/mcp` → Standard MCP JSON-RPC 2.0 endpoint (`initialize`, `tools/list`, `tools/call`) wired through the exact same Tier 0/1/2 guardrails and audit log.
- `POST /v1/ops/agent/diagnose` → Executes one 6-phase `octos` `OpsLoop` cycle (`Detect -> Diagnose -> Plan -> Act/Propose -> Verify -> Postmortem`) calling local `Qwen4 -> DeepSeek -> fallback`. Returns `{"api_version": "v1", "report": OpsLoopCycleReport}`.
- `POST /v1/ops/agent/chat` → Body: `{"prompt": "...", "escalate": false, "dry_run": true, "execute_plan": false}`. Returns `OpsAgentResponse`.

---

## 4. Dynamic Cluster Control Plane (`/v1/cluster/*`)

| Method & Path | Purpose | Request Body | Key Response Fields |
|---|---|---|---|
| `GET /v1/cluster/state` | ADR 0005 scheduler state & wired memory | — | `mode`, `nodes`, `replicas`, `metrics` |
| `GET /v1/cluster/topology` | Global `TopologySnapshot` | — | `api_version`, `cluster_epoch`, `nodes`, `pods`, `links` |
| `GET /v1/cluster/nodes` | Registered nodes + auto-assembled pods | — | `api_version`, `cluster_epoch`, `nodes`, `pods` |
| `POST /v1/cluster/nodes/join` | Zero-downtime dynamic node join (`ominix-node`) | `NodeJoinPayload` | `ok`, `cluster_epoch`, `node`, `pods` |
| `POST /v1/cluster/nodes/{id}/heartbeat` | Push memory, workers, disk models | `NodeHeartbeatPayload` | `ok`, `node_id`, `state`, `cluster_epoch` |
| `POST /v1/cluster/nodes/{id}/cordon` | Cordon (`{"cordoned": true}`) or uncordon (`false`) | `{"cordoned": bool}` | `ok`, `node_id`, `state`, `cluster_epoch` |
| `POST /v1/cluster/nodes/{id}/drain` | Cordon + stop routing + unload managed workers | `{"force": bool}` | `ok`, `node_id`, `state`, `cluster_epoch`, `evicted_replicas`, `kdn_replicas_drained`, `remaining_active_slots` |
| `POST /v1/cluster/nodes/{id}/leave` | Graceful cluster departure | `{"reason": "...", "force": bool}` | `ok`, `node_id`, `cluster_epoch`, `evicted_replicas` |
| `POST /v1/cluster/rebalance` | Idle eviction or mode switch | `RebalanceRequest` | scheduler summary |
| `POST /v1/cluster/reload` | Hot-reload cluster config file | — | reload status |

---

## 5. Models Discovery & Lifecycle (`/v1/models/*` & `/models`)

### `GET /v1/models` & `GET /models`
100% Official DeepSeek API parity + vLLM/Octos local discovery + live vision & topology passthrough:
```json
{
  "object": "list",
  "data": [
    {
      "id": "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
      "object": "model",
      "owned_by": "ominix",
      "name": "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
      "context_window": 131072,
      "max_model_len": 131072,
      "max_output_tokens": 65536,
      "input_modalities": ["text", "image"],
      "output_modalities": ["text"],
      "vision": true,
      "state": "loaded",
      "topology": {
        "dp_size": 1,
        "tp_size": 4,
        "ep_size": 4,
        "nnodes": 4,
        "local_world_size": 1
      }
    }
  ]
}
```
> **Invariant**: `context_window`, `max_model_len`, and `max_output_tokens` are **never hardcoded** — always derived from live backend `/health` / `/v1/models`, `<model_dir>/config.json`, or explicit operator overrides.

### Other Model Endpoints
- `GET /v1/models/status` — Loaded local & cluster model runtime status.
- `GET /v1/models/report` — Startup scan & disk availability report.
- `POST /v1/models/load` — Load local or Single-Flight cluster model (`{"model": "<id>", "node_id": "<optional>"}`).
- `POST /v1/models/unload` — Unload local or cluster model (`{"model": "<id>", "node_id": "<optional>", "force": false}`).
- `GET /v1/models/catalog` — Downloadable model catalog.

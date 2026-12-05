# OminiX-API for Huawei Ascend 8x910B & 2x8x910B (`vLLM-Ascend` + `OASP/1.0-draft`)

Standalone Linux (`aarch64` / `x86_64`) build manifest for running `ominix-api` in front of single-node (`8x910b`) and dual-node (`2x8x910b`) Huawei Atlas 800T A2 `vLLM-Ascend` clusters serving `DeepSeek-V4.1-Flash` (W4A8 + CPU-offloaded Engram).

Modeled on [OminiX-ds4f-cluster](https://github.com/OminiX-ai/OminiX-ds4f-cluster):
- Sticky session affinity by `ctx_id` / `previous_response_id` / `prompt_cache_key` / `x-session-id`
- High-speed (`perf`: `DP1/TP8/EP8`) vs. high-throughput (`throughput`: `DP2/TP4/EP8`, `throughput-max`: `DP8/TP1/EP8`) and dual-node (`2node-colocated`: `DP2/TP8/EP16`, `2node-pd`: `1P1D`) mode switching via `POST /v1/ascend/mode`
- Full `OASP/1.0-draft` over WebSocket (`GET /v1/oasp/ws`) and Unix Domain Socket (`unix://~/.ominix/oasp.sock`), translating `ctx.fork(warm="eager")` into APC warmup and `task.submit` into real token-by-token streaming of reasoning, text, and tool calls
- Live telemetry via vLLM Prometheus `/metrics` + `npu-smi info` exposed at `GET /v1/oasp/state` and `GET /v1/ascend/cluster`

## Build & Test

```bash
cargo test  --manifest-path ascend-vllm/Cargo.toml
cargo build --release --manifest-path ascend-vllm/Cargo.toml
```

## Run (Single-Node `8x910b`)

```bash
PORT=8080 \
OMINIX_API_HOST=0.0.0.0 \
OMINIX_ASCEND_CLUSTER_TOPOLOGY=8x910b \
OMINIX_ASCEND_MODE=perf \
OMINIX_ASCEND_UPSTREAMS="http://127.0.0.1:8000" \
OMINIX_ASCEND_MODEL=dsv41 \
OMINIX_ASCEND_CTL_SCRIPT=/data/gaac/dsv41-ctl.sh \
./target/release/ominix-api
```

## Run (Dual-Node `2x8x910b`)

```bash
PORT=8080 \
OMINIX_API_HOST=0.0.0.0 \
OMINIX_ASCEND_CLUSTER_TOPOLOGY=2x8x910b \
OMINIX_ASCEND_MODE=2node-colocated \
OMINIX_ASCEND_UPSTREAMS="http://172.16.0.87:8000,http://172.16.0.88:8000" \
OMINIX_ASCEND_MODEL=dsv41 \
./target/release/ominix-api
```

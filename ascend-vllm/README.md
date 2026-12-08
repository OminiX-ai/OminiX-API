# OminiX-API for Huawei Ascend 8x910B & 2x8x910B (`OminiX-ds4f-ascend` + `OASP/1.0-draft`)

Standalone Linux (`aarch64` / `x86_64`) build manifest for running `ominix-api` in front of single-node (`8x910b`) and dual-node (`2x8x910b`) Huawei Atlas 800T A2 clusters serving `DeepSeek-V4.1-Flash` via Pure-Rust [OminiX-ds4f-ascend](https://github.com/OminiX-ai/OminiX-ds4f-ascend) (CANN 9.3, zero Python) or `vLLM-Ascend`, optionally alongside [OminiX-ds4f-cluster](https://github.com/OminiX-ai/OminiX-ds4f-cluster) (Apple Silicon MLX/Metal).

Key capabilities:
- Sticky session affinity by `ctx_id` / `previous_response_id` / `prompt_cache_key` / `x-session-id`
- High-speed (`perf`: `DP1/TP8/EP8`) vs. high-throughput (`throughput`: `DP2/TP4/EP8`) mode switching via `POST /v1/ascend/mode`
- Full `OASP/1.0-draft` over WebSocket (`GET /v1/oasp/ws`) and Unix Domain Socket (`unix://~/.ominix/oasp.sock`), translating `ctx.fork(warm="eager")` into APC warmup and `task.submit` into real token-by-token streaming of reasoning, text, and tool calls
- Live telemetry via Prometheus `/metrics` + `npu-smi info` exposed at `GET /v1/oasp/state`, `GET /v1/ascend/cluster`, and `GET /readyz`

## Build & Test

```bash
cargo test  --manifest-path ascend-vllm/Cargo.toml
cargo build --release --manifest-path ascend-vllm/Cargo.toml
```

## Run with `OminiX-ds4f-ascend` (Single-Node `8x910b`, Recommended)

```bash
source config/ominix-api-ds4f-ascend.env
# Override OMINIX_DS4F_ASCEND_CTL_SCRIPT if your OminiX-ds4f-ascend checkout is elsewhere:
# export OMINIX_DS4F_ASCEND_CTL_SCRIPT=/path/to/OminiX-ds4f-ascend/scripts/ominix-ascend-ctl.sh
./ascend-vllm/target/release/ominix-api
```

Verify readiness:
```bash
curl -sf http://127.0.0.1:8088/readyz
```

## Run Dual-Backend (`OminiX-ds4f-ascend` + `OminiX-ds4f-cluster`)

```bash
export OMINIX_RESPONSES_UPSTREAM_URL="http://<mac-coordinator-ip>:8013"
source config/ominix-api-dual.env
./ascend-vllm/target/release/ominix-api
```
Routes `"model": "dsv41-ascend"` to Ascend 8×910B1 and `"model": "dsv41-mlx"` to Apple Silicon MLX over the same `:8088` gateway and `~/.ominix/oasp.sock`.

## Run Dual-Node (`2x8x910b`)

```bash
PORT=8088 \
OMINIX_API_HOST=0.0.0.0 \
OMINIX_DS4F_ASCEND_TOPOLOGY=2x8x910b \
OMINIX_DS4F_ASCEND_MODE=2node-colocated \
OMINIX_DS4F_ASCEND_UPSTREAMS="http://<node0-ip>:8000,http://<node1-ip>:8000" \
OMINIX_DS4F_ASCEND_MODEL=dsv41 \
./ascend-vllm/target/release/ominix-api
```

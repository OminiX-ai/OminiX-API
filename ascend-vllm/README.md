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

## Coding Agent A/B Benchmarks: `ominix-api` OASP WebSocket vs. `ominix-api` OpenAI Chat Completions

End-to-end 8-task multi-turn coding agent suite (`taskflow`: 4 feature additions, 2 bugfix/test suites, 2 CLI/docs tasks; verified by hidden stdlib `unittest` acceptance tests; `octos 2.1.0`, `effort=low`) routed through `ominix-api :8088` on **8× Huawei Ascend 910B1** (`DeepSeek-V4.1-Flash-1017-w4a8`). Raw per-task JSON artifacts live in [benchmarks/](benchmarks/).

| Engine & Mode | `ominix-api` Endpoint (`:8088`) | Conc. | Pass | Suite Wall | Median Task | Tasks / min | Calls | Output Tok | Agg Out Tok/s | Engine APC | Client→GW Wire |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vLLM-Ascend` (`throughput`)** | OpenAI HTTP `POST /v1/chat/completions` | `C=8` | 8/8 | 240.17 s | 104.38 s | 2.00 | 74 | 36,234 | 150.9 | 84.6% | full history |
| **`vLLM-Ascend` (`throughput`)** | **OASP WS `/v1/oasp/ws`** | `C=8` | **8/8** | **125.08 s** | **65.52 s** | **3.84** | 72 | 30,838 | **246.5** | — | incremental |
| **`vLLM-Ascend` (`perf`)** | OpenAI HTTP `POST /v1/chat/completions` | `C=4` | 8/8 | 287.46 s | 74.90 s | 1.67 | 63 | 33,798 | 117.6 | — | full history |
| **`vLLM-Ascend` (`perf`)** | **OASP WS `/v1/oasp/ws`** | `C=4` | **8/8** | **144.59 s** | **62.59 s** | **3.32** | 77 | 31,696 | **219.2** | — | incremental |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `POST /v1/chat/completions` (default CLI¹) | `C=8` | 8/8 | 115.74 s | 60.59 s | 4.15 | 91 | 47,501 | 410.4 | 97.6% | 2,738 KB |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `POST /v1/chat/completions` (matched `low`²) | `C=8` | 8/8 | 62.84 s | 43.89 s | 7.64 | 70 | 28,085 | 446.9 | 97.3% | 1,960 KB |
| **OminiX Pure-Rust v6 (`throughput`)** | **OASP WS `/v1/oasp/ws` (`effort=low`)** | `C=8` | **8/8** | **71.04 s** | **51.84 s** | **6.76** | 86 | 31,429 | **442.4** | **97.5%** | **264 KB (`-89.3%`)** |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `POST /v1/chat/completions` (default CLI¹) | `C=4` | 8/8 | 133.73 s | 53.13 s | 3.59 | 101 | 50,782 | 379.7 | 97.8% | 3,208 KB |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `POST /v1/chat/completions` (matched `low`²) | `C=4` | 8/8 | 87.29 s | 34.64 s | 5.50 | 74 | 31,367 | 359.4 | 97.6% | 2,068 KB |
| **OminiX Pure-Rust v6 (`throughput`)** | **OASP WS `/v1/oasp/ws` (`effort=low`)** | `C=4` | **8/8** | **137.00 s**³ | **38.84 s** | **3.50** | 84 | 42,064 | **307.0** | **97.5%** | **269 KB (`-89.2%`)** |

**Key Takeaways:**
- **Combined Stack (`OminiX Pure-Rust v6 + OASP` vs. `vLLM-Ascend + OpenAI`, `C=8`):** **`3.38×` faster wall** (`71.04 s` vs. `240.17 s`), **`3.38×` higher tasks/min** (`6.76` vs. `2.00`), **`2.93×` higher aggregate output tok/s** (`442.4` vs. `150.9 tok/s`).
- **OASP Gain on `vLLM-Ascend`:** **`1.92×` (`C=8`) – `1.99×` (`C=4`) faster wall** and **`1.63×`–`1.86×` higher output tok/s**, because `ctx.fork(warm="eager")` and sticky session routing hide vLLM's slow `644–3,657 ms` prefill stalls and deliver portable `reasoning_effort`.
- **OASP vs. `ominix-api` OpenAI Chat Completions on `OminiX Pure-Rust v6` (single-node loopback):**
  - **Out-of-the-box `octos 2.1.0` CLI (`--effort low`)¹:** OASP is **`1.63×` faster wall (`71.04 s` vs. `115.74 s`, `6.76` vs. `4.15 tasks/min`)** and **`1.08×` higher tok/s (`442.4` vs. `410.4`)**, because OASP carries a first-class portable `generation.reasoning_effort` field whereas `octos-llm` strips non-standard `reasoning_effort` on custom OpenAI URLs (`!url.contains("api.deepseek.com")`), falling back to the model's `high` default (`+51%` extra output tokens).
  - **Matched-effort (`reasoning_effort="low"` explicitly emitted on `/v1/chat/completions`)²:** Both OASP WS (`442.4 tok/s`, `71.04 s` for `31.4K` tok) and OpenAI HTTP (`446.9 tok/s`, `62.84 s` for `28.1K` tok) saturate Pure-Rust v6 at **`~445 tok/s`** (`97.3–97.5%` engine APC) because Pure-Rust v6's ZeroSync prefill is already `65–208 ms` and `ominix-api` bridges OASP upstream via HTTP `/v1/chat/completions`. Even at matched loopback throughput, OASP cuts **client→gateway wire traffic by `89.3%` (`264 KB` vs. `1,960–2,738 KB`, `7.4×–10.4×` smaller)** via incremental `ctx.fork` deltas and enables `ctx.hint(tool_wait)` pinning + multi-replica sticky routing (`2x8x910b` / dual Ascend+MLX).
  - ³ Run-to-run sampling variance at non-zero default temperature: `t5_fix_cycles` generated `11.7K` tokens in that `C=4` OASP run (`42.1K` total; earlier `29.1K`-token `C=4` OASP run completed in `95.45 s` / `5.03 tasks/min`).

### Reproduce the A/B Benchmark

```bash
# OASP WebSocket arm (C=8)
python3 ascend-vllm/bench_octos.py \
  --label ominix-oasp-c8 --api-type oasp \
  --base-url ws://127.0.0.1:8088/v1/oasp/ws \
  --model DeepSeek-V4.1-Flash --effort low --concurrency 8

# OpenAI Chat Completions arm via ominix-api (C=8)
python3 ascend-vllm/bench_octos.py \
  --label ominix-openai-c8 --api-type openai \
  --base-url http://127.0.0.1:8088/v1 \
  --model DeepSeek-V4.1-Flash --effort low --concurrency 8
```

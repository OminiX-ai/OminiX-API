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

## Native Engine-Level OASP Benchmarks: `ominix-api` OASP WebSocket vs. `ominix-api` OpenAI Chat Completions

When running in front of Pure-Rust `OminiX-ds4f-ascend` (`dsv41-ascend-serve`), `ominix-api` speaks **native engine-level OASP** (`/v1/oasp/{warm,pin,unpin,chat,kv/stats}`):
- **Physical HBM KV-block pinning (`ctx.pin` / `ctx.hint(tool_wait)`):** pins 256-token APC chunks directly in `PrefixBlockManager` (capped at 75% of HBM with graceful oldest-pin fallback on active OOM) so idle agents waiting on shell/test tools survive competing KV churn.
- **Zero-decode speculative warmup (`ctx.fork(warm="eager")`):** prefill-only (`max_tokens=0`) with exact `thinking`/`reasoning_effort` (`1.39 ms` fast-path when already cached).
- **Delta continuation (`/v1/oasp/chat`):** sends only new delta messages across both hops (`client → ominix-api → dsv41-ascend-serve`), preserves DeepSeek-V4.1 interleaved `reasoning_content` across tool turns, auto-pins on `tool_calls`, and auto-unpins superseded parents / `EndTurn`.

Raw per-task and per-turn JSON artifacts live in [benchmarks/](benchmarks/).

### 1. Long-Context Multi-Tenant KV-Eviction Pressure (`tool_wait` + Background KV Churn)

Controlled deterministic A/B ([bench_oasp_kv_pressure.py](bench_oasp_kv_pressure.py), [oasp_kv_pressure_30k_ab.json](benchmarks/oasp_kv_pressure_30k_ab.json)): `2` coding agents (`~30.4K` tokens each across `DP2`) execute `4` turns (`temperature=0.0`, matched `reasoning_effort="low"`), separated by `tool_wait` waves of `8 × 22K`-token stateless background requests (`176K` churn > `79.7K`/DP physical KV capacity).

| Metric (Resumed Turns 2–4 after KV Churn) | `ominix-api` OpenAI HTTP (`POST /v1/chat/completions`) | **`ominix-api` Native OASP WS (`/v1/oasp/ws` + HBM Pin)** | **Native OASP Gain** |
| :--- | :---: | :---: | :---: |
| **Resumed TTFT (p50 / mean)** | `5,092.5 ms` / `5,101.6 ms` | **`118.5 ms` / `118.7 ms`** | **`42.98×` faster TTFT** |
| **Resumed Turn Latency (mean)** | `5,792.2 ms` | **`672.0 ms`** | **`8.62×` faster turn** |
| **KV Cache Retention** | `0.00%` (evicted by churn) | **`99.43%`** (`238` SWA blocks/DP pinned untouched) | **`+99.43 pp`** |
| **Resumed Client→GW Wire** | `412.9 KB` | **`2.6 KB`** | **`158.8×` smaller (`-99.4%`)** |
| **Post-`ctx.drop` Pin Leak Check** | — | **`0` pinned / `623/623` free on DP0 & DP1** | **Zero leaks** |

### 2. Light / Zero KV-Pressure Coding Agent Suite (`octos 2.1.0`, 8 Tasks, `C=8`)

8-task `taskflow` coding suite ([bench_octos.py](bench_octos.py), stdlib `unittest` acceptance, `effort=low`, `<80K` active KV total — zero KV eviction pressure on 8×910B1):

| Engine & Mode | `ominix-api` Endpoint (`:8088`) | Conc. | Pass | Suite Wall | Median Task | Tasks / min | Calls | Output Tok | Agg Out Tok/s | Client Hit / Engine APC | Client→GW Wire |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OminiX Pure-Rust v6 (`throughput`)** | **Native OASP WS `/v1/oasp/ws` (warm, `effort=low`)** | `C=8` | **8/8** | **68.50 s** | **41.38 s** | **7.01** | 79 | 30,465 | **444.7** | **90.6% / 97.74%** | **~264 KB (`-89%`)** |
| **OminiX Pure-Rust v6 (`throughput`)** | **Native OASP WS `/v1/oasp/ws` (cold, `effort=low`)** | `C=8` | **8/8** | **67.59 s** | **46.72 s** | **7.10** | **69** | 28,753 | **425.4** | **87.1% / 97.67%** | **~264 KB (`-89%`)** |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `/v1/chat/completions` (matched `low`¹) | `C=8` | 8/8 | 66.57 s | 40.86 s | 7.21 | 76 | 28,475 | 427.8 | 89.2% / 97.52% | 1,960 KB |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `/v1/chat/completions` (default CLI²) | `C=8` | 8/8 | 115.74 s | 60.59 s | 4.15 | 91 | 47,501 | 410.4 | 85.4% / 97.60% | 2,738 KB |
| `vLLM-Ascend` (`throughput`) | OASP WS `/v1/oasp/ws` (`effort=low`) | `C=8` | 8/8 | 125.08 s | 65.52 s | 3.84 | 72 | 30,838 | 246.5 | — / 85.4% | incremental |
| `vLLM-Ascend` (`throughput`) | OpenAI HTTP `/v1/chat/completions` (default CLI³) | `C=8` | 8/8 | 240.17 s | 104.38 s | 2.00 | 74 | 36,234 | 150.9 | — / 84.6% | full history |

**Honest Engineering Conclusion:**
- **Under real KV-eviction pressure** (long-context multi-turn agents pausing for tools while background work runs), native OASP HBM pinning delivers massive, reproducible speedups: **`42.98×` faster TTFT (`118.7 ms` vs. `5,101.6 ms`)**, **`8.62×` faster resumed turns**, **`99.43%` vs. `0.0%` KV cache retention**, and **`158.8×` smaller wire payload**.
- **Under light zero-eviction loopback workloads (`octos C=8`) with strictly matched `effort=low`¹:** native OASP (`444.7 tok/s`, `90.6%` client hit, `68.5 s`) and OpenAI HTTP (`427.8 tok/s`, `89.2%` client hit, `66.6 s`) run at near parity (`+4.0%` tok/s and `+1.4 pp` cache hit for native OASP via preserved interleaved `reasoning_content` + delta continuation, plus `-89%` wire payload on both hops).
- **Out-of-the-box `octos 2.1.0` CLI²:** stock `octos` strips `reasoning_effort` on custom OpenAI URLs (`!url.contains("api.deepseek.com")`), falling back to DeepSeek-V4.1's `high` default (`115.74 s` vs. OASP's `67.59 s` — **`1.71×` faster** via OASP's portable `generation.reasoning_effort`).
- **Note on `vLLM-Ascend` OpenAI³:** in the Dec 5 `vLLM-Ascend` OpenAI runs (`--model dsv41`), the same client-side `reasoning_effort` stripping caused `effort=high` and a `240 s` timeout on `t5_fix_cycles`; per-task decode speed on the other 7 tasks was equal (`50.8–55.4 tok/s` OpenAI vs. `50.0–55.4 tok/s` OASP). Comparing matched `effort=low` OASP across engines, **OminiX Pure-Rust v6 Native OASP is `1.85×` faster wall (`67.59 s` vs. `125.08 s`) and `1.80×` higher tok/s (`444.7` vs. `246.5`) than `vLLM-Ascend`**.

### Reproduce Both Benchmarks

```bash
# 1. Long-context KV-eviction-pressure A/B (~2 min, zero external Python deps)
python3 ascend-vllm/bench_oasp_kv_pressure.py \
  --agents 2 --agent-tokens 28000 --turns 4 --churn-jobs 8 --churn-tokens 22000 --effort low

# 2. Local 8-task octos coding agent A/B (~2 min)
python3 ascend-vllm/bench_octos.py \
  --label ominix-native-oasp-c8 --api-type oasp \
  --base-url ws://127.0.0.1:8088/v1/oasp/ws --model DeepSeek-V4.1-Flash --effort low --concurrency 8
python3 ascend-vllm/bench_octos.py \
  --label ominix-openai-c8 --api-type openai \
  --base-url http://127.0.0.1:8088/v1 --model DeepSeek-V4.1-Flash --effort low --concurrency 8
```

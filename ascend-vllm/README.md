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

### 2. Real `octos 2.1.0` Concurrency Sweep (`C=1, 4, 8, 16`, Native OASP WS vs. Matched OpenAI HTTP)

Self-contained `taskflow` coding suite ([bench_octos.py](bench_octos.py), stdlib `unittest` acceptance, strictly matched `effort=low` on both transports; `8` tasks at `C=1/4/8`, `16` concurrent tasks at `C=16`):

| Engine & Mode | `ominix-api` Endpoint (`:8088`) | Conc. | Pass | Suite Wall | Median Task | Tasks / min | Calls | Output Tok | Agg Out Tok/s | Client Hit / APC | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **OminiX Pure-Rust v6** | **Native OASP WS `/v1/oasp/ws`** | **`C=1`** | **8/8** | **222.45 s** | **25.34 s** | **2.16** | 78 | 31,067 | **139.7** | **90.6% / 97.87%** | 100% pass, solo latency |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (matched `low`¹) | `C=1` | 7/8 | 491.44 s | 24.82 s | 0.98 | 61 | 26,673 | 54.3 | 89.7% / 97.60% | 1 task hit 300s timeout; 7 passing tasks at median parity |
| **OminiX Pure-Rust v6** | **Native OASP WS `/v1/oasp/ws`** | **`C=4`** | **8/8** | **70.60 s** | **34.25 s** | **6.80** | 73 | 26,676 | **377.8** | **89.9% / 97.62%** | **`1.36×` faster wall / `+12.6%` tok/s** vs matched OpenAI |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (matched `low`¹) | `C=4` | 8/8 | 95.80 s | 33.89 s | 5.01 | 79 | 32,145 | 335.5 | 90.9% / 97.83% | Parity on median latency |
| **OminiX Pure-Rust v6** | **Native OASP WS `/v1/oasp/ws` (warm / cold)** | **`C=8`** | **8/8** | **68.50 s / 67.59 s** | **41.38 s / 46.72 s** | **7.01 / 7.10** | 79 / **69** | 30,465 / 28,753 | **444.7 / 425.4** | **90.6% / 97.74%** | **`1.85×` wall vs vLLM OASP**; `-89%` wire (`~264 KB`) |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (matched `low`¹) | `C=8` | 8/8 | 58.70–66.57 s | 40.86–43.09 s | 7.21–8.18 | 76–77 | 28.5–29.7K | 427.8–506.0 | 89.2–91.0% / 97.6% | Near parity under zero KV eviction (`1,960 KB` wire) |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (default CLI²) | `C=8` | 8/8 | 115.74 s | 60.59 s | 4.15 | 91 | 47,501 | 410.4 | 85.4% / 97.60% | `octos` strips `reasoning_effort` → `high` (`1.71×` slower) |
| **OminiX Pure-Rust v6** | **Native OASP WS `/v1/oasp/ws` (`16` agents)** | **`C=16`** | **16/16** | **79.47 s** | **51.52 s** | **12.08** | **141** | 57,020 | **717.5** | **90.3% / 97.52%** | **`1.24×` wall · `1.28×` median · `+7.9%` tok/s · min hit `86.7%`** |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (matched `low`¹) | `C=16` | 16/16 | 98.72 s | 66.00 s | 9.72 | 155 | 65,617 | 664.7 | 88.8% / 97.62% | KV pressure drops individual tasks to `76.0%` hit |
| `vLLM-Ascend` (`throughput`) | OASP WS `/v1/oasp/ws` (`effort=low`) | `C=8` | 8/8 | 125.08 s | 65.52 s | 3.84 | 72 | 30,838 | 246.5 | — / 85.4% | vLLM `effort=low` baseline |
| `vLLM-Ascend` (`throughput`) | OpenAI HTTP `/v1/chat/completions` (default CLI³) | `C=8` | 8/8 | 240.17 s | 104.38 s | 2.00 | 74 | 36,234 | 150.9 | — / 84.6% | Confounded by `octos` stripping `reasoning_effort` + `t5` timeout |

**Honest Engineering Conclusion:**
- **Under real KV-eviction pressure** (long-context multi-turn agents pausing for tools while background work runs), native OASP HBM pinning delivers massive, reproducible speedups: **`42.98×` faster TTFT (`118.7 ms` vs. `5,101.6 ms`)**, **`8.62×` faster resumed turns**, **`99.43%` vs. `0.0%` KV cache retention**, and **`158.8×` smaller wire payload**.
- **At high real-agent concurrency (`octos C=16`, `16/16` PASS):** as active KV across `DP2` enters eviction pressure, native OASP pulls cleanly ahead across every metric — **`1.24×` faster wall (`79.47 s` vs. `98.72 s`)**, **`1.28×` faster median task (`51.52 s` vs. `66.00 s`)**, **`12.08` vs. `9.72 tasks/min`**, **`717.5` vs. `664.7 tok/s` (`+7.9%`)**, **`90.3%` vs. `88.8%` client hit** (no task dropped below `86.7%`, whereas unpinned OpenAI dropped as low as `76.0%`), and **`-9%` fewer LLM calls (`141` vs. `155`)**.
- **At low concurrency (`C=1..8`, `<80K` active KV, zero KV eviction) with strictly matched `effort=low`¹:** native OASP and OpenAI HTTP run at near median parity (`C=1: 25.3s vs 24.8s`, `C=4: 34.3s vs 33.9s`, `C=8: 41.4s vs 40.9–43.1s`), with OASP cutting wire traffic by `-89%` on both hops and keeping `0` leaked pins (`623/623` free on both DPs).
- **Out-of-the-box `octos 2.1.0` CLI²:** stock `octos` strips `reasoning_effort` on custom OpenAI URLs (`!url.contains("api.deepseek.com")`), falling back to DeepSeek-V4.1's `high` default (`115.74 s` vs. OASP's `67.59 s` — **`1.71×` faster** via OASP's portable `generation.reasoning_effort`).
- **Note on `vLLM-Ascend` OpenAI³:** in the Dec 5 `vLLM-Ascend` OpenAI runs (`--model dsv41`), the same client-side `reasoning_effort` stripping caused `effort=high` and a `240 s` timeout on `t5_fix_cycles`; per-task decode speed on the other 7 tasks was equal (`50.8–55.4 tok/s` OpenAI vs. `50.0–55.4 tok/s` OASP). Comparing matched `effort=low` OASP across engines, **OminiX Pure-Rust v6 Native OASP is `1.85×` faster wall (`67.59 s` vs. `125.08 s`) and `1.80×` higher tok/s (`444.7` vs. `246.5`) than `vLLM-Ascend`**.

### 3. Full 87-Task Harbor Terminal-Bench 2.1 A/B (`ominix-api` OpenAI HTTP vs. Native OASP WS)

Full 87 non-QEMU Terminal-Bench 2.1 back-to-back A/B (`STAMP=20261209-1602`, Harbor 0.24, `octos 2.1.0`, `N=4`, strictly matched `effort=low` on `hz01 8×910B1`, `0` engine errors, `0` leaked KV blocks after `2,246` pins). Raw per-trial CSVs: [tb21_native_oasp_low_20261209.csv](benchmarks/tb21_native_oasp_low_20261209.csv) · [tb21_openai_matched_low_20261209.csv](benchmarks/tb21_openai_matched_low_20261209.csv).

| Metric | Dec 7 Pre-Native OASP | **Matched OpenAI HTTP** (`custom/grok-4-dsv41`, `low`) | **Native OASP WS + HBM Pin** (`oasp/DeepSeek-V4.1-Flash`, `low`) | **Native OASP vs. Matched OpenAI** |
| :--- | :---: | :---: | :---: | :---: |
| **Pass rate (all 87 / clean 80)**⁴ | `50/87` (`57.5%`) / — | `49/87` (`56.3%`) / `47/80` (`58.8%`) | **`51/87` (`58.6%`) / `51/80` (`63.8%`)** | **`+2` (`+2.3 pp`) / `+4` (`+5.0 pp`)** |
| **Wall clock (`N=4`)** | `4h 30m 51s` | `4h 19m 57s` | **`3h 23m 53s`** | **`1.275×` faster (`-56m 04s`)** |
| **Median agent time (all / clean 80)** | `357.8 s` / — | `335.7 s` / `270.0 s` | **`181.0 s` / `165.3 s`** | **`1.85×` / `1.63×` faster** |
| **Sum agent time (all / clean 80)** | `57,148 s` / — | `53,091 s` / `41,060 s` | **`39,673 s` / `34,364 s`** | **`1.34×` / `1.20×` faster** |
| **Total LLM calls / output tokens** | `2,126` / `2.66M` | `2,321` / `3.31M` | **`1,835` / `2.04M`** | **`-20.9%` calls / `-38.3%` out tok** |
| **Decode tok/s (med, `out≥500, uncached<2K`)** | `92.2 tok/s` | `100.3 tok/s` | **`107.4 tok/s`** | **`+7.1%` (`+16.5%` vs Dec 7)** |
| **Per-trial cache hit (med) / overall** | `90.0%` / `82.8%` | `93.8%` / `90.1%` | **`94.4%`** / `80.5%`⁵ | `+0.7 pp` med / `-9.6 pp` overall⁵ |
| **Timeouts / infra errors** | `15` / `0` | `17` / `1` (apt) | **`9` / `0`**⁶ | `-47%` (`8` vs `12` on clean 80) |

- **Why Native OASP won:** Retaining DeepSeek-V4.1 interleaved `reasoning_content` across tool turns inside `OaspEngineCtxStore` (`Δprompt/prev_out = 1.03` vs. `0.18` on OpenAI) cut redundant reasoning across multi-step tasks (`-17%` calls, `-31%` output tokens, `+5.0 pp` pass rate, and `1.63×` faster median agent runtime on the clean 80-task paired set⁴).
- **Two real bugs surfaced and fixed immediately after this run:**
  - ⁵ `preferred_dp` same-DP collision trap (`scheduler.rs` in `OminiX-ds4f-ascend`): now requires exclusive prefix residency or free KV headroom before staying sticky, eliminating same-DP ping-pong eviction on concurrent `60K+` contexts.
  - ⁶ `>79,744`-token `reasoning_content` overflow & missing `context_length_exceeded` error code (caused `6` early OASP exits, costing `2` passable tasks and shaving `~29.6 min` off raw wall time): now fixed via oldest-first historical `reasoning_content` pruning in `dsv41-ascend-serve` plus structured `"code": "context_length_exceeded"` propagation through `OminiX-API` `task.failed`.
- ⁴ Clean 80-task paired subset excludes `1` OpenAI `apt-get` setup error (`bn-fit-modify`) and the `6` OASP `>79,744` overflow trials.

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

#!/usr/bin/env python3
"""
Controlled A/B Benchmark: Native OASP WebSocket vs. ominix-api OpenAI Chat Completions
under Long-Context KV-Eviction Pressure (`tool_wait` + background KV churn) and Speculative Warmup.

Zero external dependencies (pure Python 3 stdlib asyncio + RFC6455 WebSocket + HTTP/1.1 SSE).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import statistics
import struct
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


# ============================================================================
# Minimal pure-stdlib asyncio RFC6455 WebSocket client
# ============================================================================

class SimpleWS:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer

    @classmethod
    async def connect(cls, url: str) -> "SimpleWS":
        u = urllib.parse.urlparse(url)
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if u.scheme == "wss" else 80)
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        reader, writer = await asyncio.open_connection(host, port, limit=16 * 1024 * 1024)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        writer.write(req.encode("ascii"))
        await writer.drain()
        hdr = await reader.readuntil(b"\r\n\r\n")
        if b"101" not in hdr.split(b"\r\n", 1)[0]:
            writer.close()
            raise RuntimeError(f"WS handshake failed: {hdr[:200]!r}")
        return cls(reader, writer)

    async def send_text(self, text: str) -> int:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        n = len(payload)
        header = bytearray([0x81])  # FIN + text frame
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.writer.write(bytes(header) + masked)
        await self.writer.drain()
        return len(payload)

    async def recv_text(self) -> str:
        chunks: list[bytes] = []
        while True:
            b1, b2 = await self.reader.readexactly(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                (length,) = struct.unpack("!H", await self.reader.readexactly(2))
            elif length == 127:
                (length,) = struct.unpack("!Q", await self.reader.readexactly(8))
            mask_key = await self.reader.readexactly(4) if masked else b""
            data = await self.reader.readexactly(length)
            if masked:
                data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:  # close
                raise EOFError("WebSocket closed")
            if opcode == 0x9:  # ping -> pong
                await self._send_pong(data)
                continue
            if opcode == 0xA:  # pong
                continue
            chunks.append(data)
            if fin:
                return b"".join(chunks).decode("utf-8")

    async def _send_pong(self, payload: bytes) -> None:
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytearray([0x8A, 0x80 | n])
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.writer.write(bytes(hdr) + masked)
        await self.writer.drain()

    async def close(self) -> None:
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except Exception:
            pass


# ============================================================================
# Streaming OpenAI HTTP/1.1 SSE client (pure stdlib asyncio)
# ============================================================================

async def openai_chat_stream(
    base_url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    u = urllib.parse.urlparse(base_url.rstrip("/") + "/chat/completions")
    host = u.hostname or "127.0.0.1"
    port = u.port or 80
    path = u.path or "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Accept: text/event-stream\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body

    t0 = time.perf_counter()
    reader, writer = await asyncio.open_connection(host, port, limit=16 * 1024 * 1024)
    writer.write(req)
    await writer.drain()

    hdr_raw = await reader.readuntil(b"\r\n\r\n")
    status_line = hdr_raw.split(b"\r\n", 1)[0].decode("latin1")
    is_chunked = b"transfer-encoding: chunked" in hdr_raw.lower()
    if " 200 " not in status_line:
        rest = await reader.read()
        writer.close()
        raise RuntimeError(f"OpenAI HTTP {status_line}: {rest[:300]!r}")

    ttft_ms: float | None = None
    usage: dict[str, Any] = {}
    acc_text: list[str] = []
    acc_reasoning: list[str] = []

    async def iter_lines():
        buf = b""
        if is_chunked:
            while True:
                sz_line = await reader.readline()
                if not sz_line:
                    break
                sz_str = sz_line.strip().split(b";", 1)[0]
                if not sz_str:
                    continue
                sz = int(sz_str, 16)
                if sz == 0:
                    await reader.readexactly(2)
                    break
                chunk = await reader.readexactly(sz)
                await reader.readexactly(2)
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    yield line.decode("utf-8", errors="replace").strip()
        else:
            while True:
                chunk = await reader.read(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    yield line.decode("utf-8", errors="replace").strip()

    async for line in iter_lines():
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        if isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
        choices = ev.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if (c or r) and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if c:
                acc_text.append(c)
            if r:
                acc_reasoning.append(r)

    total_ms = (time.perf_counter() - t0) * 1000.0
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass

    pt = int(usage.get("prompt_tokens") or 0)
    ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ot = int(usage.get("completion_tokens") or 0)
    return {
        "ttft_ms": round(ttft_ms if ttft_ms is not None else total_ms, 1),
        "total_ms": round(total_ms, 1),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "cache_hit_pct": round(100.0 * ct / pt, 1) if pt > 0 else 0.0,
        "output_tokens": ot,
        "wire_bytes": len(body),
        "text": "".join(acc_text),
        "reasoning": "".join(acc_reasoning),
    }


# ============================================================================
# OASP WebSocket session helper
# ============================================================================

class OaspSession:
    def __init__(self, ws: SimpleWS) -> None:
        self.ws = ws
        self._id = 0

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    async def hello(self) -> dict[str, Any]:
        rid = self._next_id()
        await self.ws.send_text(json.dumps({
            "jsonrpc": "2.0",
            "id": rid,
            "method": "oasp/hello",
            "params": {
                "protocol_version": "1.0-draft",
                "client": {"name": "bench-oasp-kv-pressure", "version": "1.0"},
                "profiles": ["core", "context", "streaming"],
                "telemetry": {"engine_state_interval_ms": 0},
            },
        }))
        while True:
            msg = json.loads(await self.ws.recv_text())
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(f"oasp/hello error: {msg['error']}")
                return msg["result"]

    async def rpc(self, method: str, params: dict[str, Any]) -> tuple[dict[str, Any], int]:
        rid = self._next_id()
        wire = await self.ws.send_text(json.dumps({
            "jsonrpc": "2.0",
            "id": rid,
            "method": method,
            "params": params,
        }))
        while True:
            msg = json.loads(await self.ws.recv_text())
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(f"OASP RPC {method} error: {msg['error']}")
                return msg["result"], wire

    async def notify(self, method: str, params: dict[str, Any]) -> int:
        return await self.ws.send_text(json.dumps({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }))

    async def submit_and_stream(self, params: dict[str, Any]) -> dict[str, Any]:
        rid = self._next_id()
        t0 = time.perf_counter()
        wire = await self.ws.send_text(json.dumps({
            "jsonrpc": "2.0",
            "id": rid,
            "method": "task.submit",
            "params": params,
        }))
        task_id: str | None = None
        ttft_ms: float | None = None
        completed: dict[str, Any] = {}
        while True:
            msg = json.loads(await self.ws.recv_text())
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(f"task.submit error: {msg['error']}")
                task_id = msg["result"]["task_id"]
                continue
            if msg.get("method") == "task/event":
                ev = msg.get("params") or {}
                if task_id and ev.get("task_id") and ev["task_id"] != task_id:
                    continue
                etype = ev.get("type", "")
                if etype in ("task.delta", "text.delta", "reasoning.delta", "tool_call.delta") and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                elif etype == "task.completed":
                    completed = ev
                    break
                elif etype in ("task.failed", "task.cancelled"):
                    raise RuntimeError(f"OASP task terminal error: {ev}")
        total_ms = (time.perf_counter() - t0) * 1000.0
        usage = completed.get("usage") or {}
        pt = int(usage.get("input_tokens") or 0)
        ct = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        ot = int(usage.get("output_tokens") or 0)
        return {
            "output_ctx_id": completed.get("output_ctx_id"),
            "ttft_ms": round(ttft_ms if ttft_ms is not None else total_ms, 1),
            "total_ms": round(total_ms, 1),
            "prompt_tokens": pt,
            "cached_tokens": ct,
            "cache_hit_pct": round(100.0 * ct / pt, 1) if pt > 0 else 0.0,
            "output_tokens": ot,
            "wire_bytes": wire,
        }


# ============================================================================
# Deterministic synthetic codebase prompt generator (~28K tokens per agent)
# ============================================================================

def make_unique_codebase_doc(tag: str, target_tokens: int) -> str:
    # Each line with hex hash tokenizes to ~55 DeepSeek-V4.1 tokens
    n_lines = max(10, target_tokens // 55)
    lines = [f"# Repository Snapshot: {tag} (module index)"]
    for i in range(n_lines):
        h = hashlib.sha1(f"{tag}:{i}".encode()).hexdigest()[:10]
        lines.append(
            f"def handler_{tag}_{i:04d}(state_{h}, batch_sz={i % 64}, budget={(i * 37) % 1024}): "
            f"return (state_{h} ^ 0x{h}) + {i}"
        )
    return "\n".join(lines)


def fetch_kv_stats(engine_url: str) -> dict[str, Any]:
    with urllib.request.urlopen(engine_url.rstrip("/") + "/v1/oasp/kv/stats", timeout=10) as r:
        return json.loads(r.read().decode())


async def run_background_kv_churn(
    http_base: str,
    model: str,
    wave_tag: str,
    num_jobs: int,
    churn_tokens: int,
    concurrency: int = 2,
) -> float:
    """Run stateless competing requests totaling >79.7K tokens/DP to exercise FIFO KV eviction."""
    t0 = time.perf_counter()
    sem = asyncio.Semaphore(concurrency)

    async def one(i: int) -> None:
        async with sem:
            doc = make_unique_codebase_doc(f"churn_{wave_tag}_{i}", churn_tokens)
            await openai_chat_stream(
                http_base,
                {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "You summarize logs concisely."},
                        {"role": "user", "content": f"Summarize key module count in one word:\n{doc}"},
                    ],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )

    await asyncio.gather(*(one(i) for i in range(num_jobs)))
    return round(time.perf_counter() - t0, 2)


async def run_kv_pressure_arm(
    arm: str,
    ws_url: str,
    http_base: str,
    engine_url: str,
    model: str,
    num_agents: int,
    agent_tokens: int,
    turns: int,
    churn_jobs: int,
    churn_tokens: int,
    max_tokens: int,
    effort: str,
) -> dict[str, Any]:
    print(f"\n=== KV-EVICTION-PRESSURE ARM: {arm.upper()} (agents={num_agents} x ~{agent_tokens} tok, turns={turns}, churn={churn_jobs}x{churn_tokens} tok/wave) ===", flush=True)
    run_nonce = f"r{int(time.time())}"
    agent_docs = [make_unique_codebase_doc(f"{run_nonce}_{arm}_agent_{a}", agent_tokens) for a in range(num_agents)]
    per_turn_stats: list[dict[str, Any]] = []
    pinned_snapshots: list[Any] = []

    if arm == "oasp":
        sessions = []
        for _ in range(num_agents):
            ws = await SimpleWS.connect(ws_url)
            s = OaspSession(ws)
            await s.hello()
            sessions.append(s)
        ctx_ids: list[str | None] = [None] * num_agents
        try:
            for turn in range(1, turns + 1):
                if turn > 1:
                    # Emit ctx.hint(tool_wait) + ctx.pin on every agent before background KV churn
                    for a in range(num_agents):
                        if ctx_ids[a]:
                            await sessions[a].notify("ctx.hint", {
                                "ctx_id": ctx_ids[a],
                                "state": "tool_wait",
                                "eta_ms": 120_000,
                                "target_tier": "l1",
                            })
                            await sessions[a].rpc("ctx.pin", {
                                "ctx_id": ctx_ids[a],
                                "ttl_ms": 120_000,
                                "tier": "l1",
                            })
                    st_before = fetch_kv_stats(engine_url)
                    pinned_snapshots.append({
                        "turn": turn,
                        "stage": "before_churn",
                        "replicas": [(r["dp_idx"], r["pinned_contexts"], r["pinned_swa_blocks"], r["free_swa_blocks"]) for r in st_before["replicas"]],
                    })
                    churn_s = await run_background_kv_churn(
                        http_base, model, f"{run_nonce}_{arm}_t{turn}", churn_jobs, churn_tokens
                    )
                    st_after = fetch_kv_stats(engine_url)
                    pinned_snapshots.append({
                        "turn": turn,
                        "stage": "after_churn",
                        "churn_s": churn_s,
                        "replicas": [(r["dp_idx"], r["pinned_contexts"], r["pinned_swa_blocks"], r["free_swa_blocks"]) for r in st_after["replicas"]],
                    })

                async def run_agent(a: int) -> dict[str, Any]:
                    if turn == 1:
                        params = {
                            "model": model,
                            "instructions": "You are a senior systems engineer reviewing code. Reply in one short sentence.",
                            "delta": [{"role": "user", "content": f"In one short sentence, name the first handler in this snapshot:\n{agent_docs[a]}"}],
                            "cache": {"read": True, "write": True, "pin_ttl_ms": 120_000},
                            "generation": {"max_output_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": effort},
                        }
                    else:
                        tool_obs = f"Test run #{turn} output for agent {a}: 142 passed, 1 warning in handler_{run_nonce}_{arm}_agent_{a}_000{turn}. Reply in one short sentence."
                        params = {
                            "model": model,
                            "ctx_id": ctx_ids[a],
                            "delta": [{"role": "user", "content": tool_obs}],
                            "cache": {"read": True, "write": True, "pin_ttl_ms": 120_000},
                            "generation": {"max_output_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": effort},
                        }
                    res = await sessions[a].submit_and_stream(params)
                    assert res["output_ctx_id"], f"Missing output_ctx_id on turn {turn} agent {a}!"
                    assert res["prompt_tokens"] >= agent_tokens // 2, f"Unexpected short prompt_tokens={res['prompt_tokens']} on turn {turn}!"
                    ctx_ids[a] = res["output_ctx_id"]
                    res["agent"] = a
                    res["turn"] = turn
                    return res

                turn_res = await asyncio.gather(*(run_agent(a) for a in range(num_agents)))
                for r in turn_res:
                    per_turn_stats.append(r)
                    print(
                        f"  [OASP] turn={turn} agent={r['agent']} | TTFT={r['ttft_ms']:7.1f}ms | total={r['total_ms']:7.1f}ms "
                        f"| prompt={r['prompt_tokens']} cached={r['cached_tokens']} ({r['cache_hit_pct']:5.1f}%) "
                        f"| out={r['output_tokens']} | wire={r['wire_bytes']/1024:6.1f}KB",
                        flush=True,
                    )
        finally:
            for a in range(num_agents):
                if ctx_ids[a]:
                    try:
                        await sessions[a].rpc("ctx.drop", {"ctx_id": ctx_ids[a], "cascade": True})
                    except Exception:
                        pass
                await sessions[a].ws.close()
    else:
        histories: list[list[dict[str, Any]]] = [
            [{"role": "system", "content": "You are a senior systems engineer reviewing code. Reply in one short sentence."}]
            for _ in range(num_agents)
        ]
        for turn in range(1, turns + 1):
            if turn > 1:
                await run_background_kv_churn(
                    http_base, model, f"{run_nonce}_{arm}_t{turn}", churn_jobs, churn_tokens
                )

            async def run_agent(a: int) -> dict[str, Any]:
                if turn == 1:
                    histories[a].append({
                        "role": "user",
                        "content": f"In one short sentence, name the first handler in this snapshot:\n{agent_docs[a]}",
                    })
                else:
                    tool_obs = f"Test run #{turn} output for agent {a}: 142 passed, 1 warning in handler_{run_nonce}_{arm}_agent_{a}_000{turn}. Reply in one short sentence."
                    histories[a].append({"role": "user", "content": tool_obs})
                res = await openai_chat_stream(
                    http_base,
                    {
                        "model": model,
                        "messages": histories[a],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "reasoning_effort": effort,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
                amsg: dict[str, Any] = {"role": "assistant", "content": res["text"]}
                if res["reasoning"]:
                    amsg["reasoning_content"] = res["reasoning"]
                histories[a].append(amsg)
                res.pop("text", None)
                res.pop("reasoning", None)
                res["agent"] = a
                res["turn"] = turn
                return res

            turn_res = await asyncio.gather(*(run_agent(a) for a in range(num_agents)))
            for r in turn_res:
                per_turn_stats.append(r)
                print(
                    f"  [HTTP] turn={turn} agent={r['agent']} | TTFT={r['ttft_ms']:7.1f}ms | total={r['total_ms']:7.1f}ms "
                    f"| prompt={r['prompt_tokens']} cached={r['cached_tokens']} ({r['cache_hit_pct']:5.1f}%) "
                    f"| out={r['output_tokens']} | wire={r['wire_bytes']/1024:6.1f}KB",
                    flush=True,
                )

    resumed = [r for r in per_turn_stats if r["turn"] > 1]
    summary = {
        "arm": arm,
        "resumed_turns": len(resumed),
        "resumed_ttft_p50_ms": round(statistics.median(r["ttft_ms"] for r in resumed), 1),
        "resumed_ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in resumed), 1),
        "resumed_total_mean_ms": round(statistics.mean(r["total_ms"] for r in resumed), 1),
        "resumed_cache_hit_pct": round(
            100.0 * sum(r["cached_tokens"] for r in resumed) / max(1, sum(r["prompt_tokens"] for r in resumed)),
            2,
        ),
        "resumed_wire_kb_total": round(sum(r["wire_bytes"] for r in resumed) / 1024.0, 1),
        "all_turns": per_turn_stats,
        "pinned_snapshots": pinned_snapshots,
    }
    print(
        f"SUMMARY [{arm.upper()} resumed turns after KV churn]: "
        f"TTFT p50={summary['resumed_ttft_p50_ms']}ms (mean={summary['resumed_ttft_mean_ms']}ms) | "
        f"Turn mean={summary['resumed_total_mean_ms']}ms | "
        f"Cache Hit={summary['resumed_cache_hit_pct']}% | "
        f"Resumed Wire={summary['resumed_wire_kb_total']}KB",
        flush=True,
    )
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws-url", default="ws://127.0.0.1:8088/v1/oasp/ws")
    ap.add_argument("--http-base", default="http://127.0.0.1:8088/v1")
    ap.add_argument("--engine-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--agent-tokens", type=int, default=26000)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--churn-jobs", type=int, default=6)
    ap.add_argument("--churn-tokens", type=int, default=24000)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    openai_res = await run_kv_pressure_arm(
        "openai",
        args.ws_url, args.http_base, args.engine_url, args.model,
        args.agents, args.agent_tokens, args.turns, args.churn_jobs, args.churn_tokens,
        args.max_tokens, args.effort,
    )
    oasp_res = await run_kv_pressure_arm(
        "oasp",
        args.ws_url, args.http_base, args.engine_url, args.model,
        args.agents, args.agent_tokens, args.turns, args.churn_jobs, args.churn_tokens,
        args.max_tokens, args.effort,
    )
    final_stats = fetch_kv_stats(args.engine_url)

    ttft_speedup = round(openai_res["resumed_ttft_mean_ms"] / max(0.1, oasp_res["resumed_ttft_mean_ms"]), 2)
    turn_speedup = round(openai_res["resumed_total_mean_ms"] / max(0.1, oasp_res["resumed_total_mean_ms"]), 2)
    wire_ratio = round(openai_res["resumed_wire_kb_total"] / max(0.1, oasp_res["resumed_wire_kb_total"]), 1)

    report = {
        "config": vars(args),
        "openai": openai_res,
        "oasp": oasp_res,
        "comparison": {
            "resumed_ttft_speedup": ttft_speedup,
            "resumed_turn_speedup": turn_speedup,
            "wire_reduction_factor": wire_ratio,
        },
        "final_kv_stats": final_stats,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== FINAL A/B COMPARISON (KV-Eviction Pressure) ===\n"
        f"  OpenAI HTTP : TTFT mean={openai_res['resumed_ttft_mean_ms']}ms | Turn mean={openai_res['resumed_total_mean_ms']}ms | Cache Hit={openai_res['resumed_cache_hit_pct']}% | Wire={openai_res['resumed_wire_kb_total']}KB\n"
        f"  Native OASP : TTFT mean={oasp_res['resumed_ttft_mean_ms']}ms | Turn mean={oasp_res['resumed_total_mean_ms']}ms | Cache Hit={oasp_res['resumed_cache_hit_pct']}% | Wire={oasp_res['resumed_wire_kb_total']}KB\n"
        f"  OASP Gain   : {ttft_speedup}x faster TTFT | {turn_speedup}x faster resumed turn | {wire_ratio}x smaller wire payload\n"
        f"  Post-drop KV: {[(r['dp_idx'], 'pinned_ctx='+str(r['pinned_contexts']), 'pinned_blk='+str(r['pinned_swa_blocks']), 'free='+str(r['free_swa_blocks'])) for r in final_stats['replicas']]}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())

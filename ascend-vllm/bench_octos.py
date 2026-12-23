#!/usr/bin/env python3
"""
Octos Coding Agent Benchmark Suite for Ascend 8x910B / OminiX-API / OASP/1.0-draft.

Modeled on OminiX-Agent-Report §9.1-9.3:
  - 8 real multi-turn coding tasks on a self-contained pure-Python library (`taskflow`):
      4 feature additions, 2 bug-fix/test suites, 2 CLI/documentation tasks.
  - Each task runs headless `octos chat --message ... --json` in an isolated repo copy,
    with web tools disabled (`tool_policy.deny`) and optional `OCTOS_OMIT_WORKSPACE_HINT=1`.
  - Independent hidden acceptance tests verify every task (Python stdlib `unittest`, zero pip deps).
  - Supports A/B comparisons across:
      * Transport: `oasp` (WS `/v1/oasp/ws` or UDS `unix://~/.ominix/oasp.sock`) vs `openai` (`/v1/chat/completions`)
      * Engine mode: `perf` (DP1/TP8/EP8) vs `throughput` (DP2/TP4/EP8)
      * Concurrency: C=1 (solo) vs C=4 / C=8 (parallel agent swarm)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

# ============================================================================
# Base pure-Python library template (`taskflow`)
# ============================================================================

TEMPLATE_FILES: dict[str, str] = {
    "taskflow/__init__.py": '''"""taskflow: Lightweight DAG scheduler, prefix-tree cache, and latency metrics."""

from .dag import DAG, CycleError, TaskNode
from .cache import PrefixCache, CacheEntry
from .metrics import LatencyTracker

__all__ = [
    "DAG",
    "CycleError",
    "TaskNode",
    "PrefixCache",
    "CacheEntry",
    "LatencyTracker",
]
''',
    "taskflow/dag.py": '''"""Directed Acyclic Graph (DAG) task scheduler."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set


class CycleError(ValueError):
    """Raised when a cycle is detected in a DAG."""


@dataclass
class TaskNode:
    task_id: str
    duration_ms: float = 1.0
    deps: List[str] = field(default_factory=list)


class DAG:
    def __init__(self) -> None:
        self._nodes: Dict[str, TaskNode] = {}

    def add_task(
        self, task_id: str, deps: Optional[Iterable[str]] = None, duration_ms: float = 1.0
    ) -> None:
        if task_id in self._nodes:
            raise ValueError(f"duplicate task_id: {task_id}")
        self._nodes[task_id] = TaskNode(
            task_id=task_id,
            duration_ms=float(duration_ms),
            deps=list(deps) if deps else [],
        )

    def tasks(self) -> List[str]:
        return list(self._nodes.keys())

    def get_task(self, task_id: str) -> TaskNode:
        return self._nodes[task_id]

    def validate(self) -> None:
        for tid, node in self._nodes.items():
            for dep in node.deps:
                if dep not in self._nodes:
                    raise KeyError(f"task {tid!r} depends on missing task {dep!r}")

    def topological_sort(self) -> List[str]:
        self.validate()
        in_degree: Dict[str, int] = {tid: 0 for tid in self._nodes}
        children: Dict[str, List[str]] = {tid: [] for tid in self._nodes}
        for tid, node in self._nodes.items():
            for dep in node.deps:
                children[dep].append(tid)
                in_degree[tid] += 1

        q = deque(sorted(tid for tid, deg in in_degree.items() if deg == 0))
        order: List[str] = []
        while q:
            cur = q.popleft()
            order.append(cur)
            for nxt in sorted(children[cur]):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    q.append(nxt)
        if len(order) != len(self._nodes):
            raise CycleError("cycle detected in DAG")
        return order

    def detect_cycles(self) -> List[List[str]]:
        """Return a list of cycles (each as a list of task_ids) present in the graph.

        NOTE: Intentional subtle bug in starter repo: only checks from the first node!
        """
        self.validate()
        if not self._nodes:
            return []
        first = next(iter(self._nodes))
        visited: Set[str] = set()
        stack: List[str] = []
        on_stack: Set[str] = set()
        cycles: List[List[str]] = []

        def dfs(u: str) -> None:
            visited.add(u)
            stack.append(u)
            on_stack.add(u)
            for dep in self._nodes[u].deps:
                if dep not in visited:
                    dfs(dep)
                elif dep in on_stack:
                    idx = stack.index(dep)
                    cycles.append(stack[idx:] + [dep])
            stack.pop()
            on_stack.remove(u)

        dfs(first)
        return cycles

    def critical_path_ms(self) -> float:
        order = self.topological_sort()
        finish: Dict[str, float] = {}
        for tid in order:
            node = self._nodes[tid]
            base = max((finish[d] for d in node.deps), default=0.0)
            finish[tid] = base + node.duration_ms
        return max(finish.values(), default=0.0)
''',
    "taskflow/cache.py": '''"""Hierarchical prefix-tree cache with pinning and TTL support."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CacheEntry:
    ctx_id: str
    tokens: int
    parent_id: Optional[str] = None
    created_at: float = 0.0
    last_used: float = 0.0
    pinned_until: Optional[float] = None
    children: List[str] = field(default_factory=list)


class PrefixCache:
    def __init__(self, max_tokens: int = 100_000) -> None:
        self.max_tokens = int(max_tokens)
        self._entries: Dict[str, CacheEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def total_tokens(self) -> int:
        return sum(e.tokens for e in self._entries.values())

    def fork(
        self,
        ctx_id: str,
        tokens: int,
        parent_id: Optional[str] = None,
        now: float = 0.0,
    ) -> CacheEntry:
        if ctx_id in self._entries:
            raise ValueError(f"duplicate ctx_id: {ctx_id}")
        if parent_id is not None:
            if parent_id not in self._entries:
                raise KeyError(f"parent_id not found: {parent_id}")
            self._entries[parent_id].children.append(ctx_id)
        entry = CacheEntry(
            ctx_id=ctx_id,
            tokens=int(tokens),
            parent_id=parent_id,
            created_at=now,
            last_used=now,
        )
        self._entries[ctx_id] = entry
        return entry

    def get(self, ctx_id: str, now: float = 0.0) -> Optional[CacheEntry]:
        entry = self._entries.get(ctx_id)
        if entry is not None:
            entry.last_used = now
        return entry

    def pin(self, ctx_id: str, ttl: float, now: float = 0.0) -> None:
        entry = self._entries[ctx_id]
        entry.pinned_until = now + ttl

    def unpin(self, ctx_id: str) -> None:
        self._entries[ctx_id].pinned_until = None

    def is_pinned(self, ctx_id: str, now: float = 0.0) -> bool:
        entry = self._entries[ctx_id]
        return entry.pinned_until is not None and entry.pinned_until > now

    def drop(self, ctx_id: str, cascade: bool = False) -> List[str]:
        if ctx_id not in self._entries:
            return []
        to_remove = [ctx_id]
        if cascade:
            idx = 0
            while idx < len(to_remove):
                cur = self._entries.get(to_remove[idx])
                if cur:
                    for ch in cur.children:
                        if ch not in to_remove:
                            to_remove.append(ch)
                idx += 1
        # Intentional subtle bug: parent.children list isn't pruned when child is dropped
        removed: List[str] = []
        for cid in to_remove:
            if cid in self._entries:
                del self._entries[cid]
                removed.append(cid)
        return removed
''',
    "taskflow/metrics.py": '''"""Streaming inference latency and throughput aggregator."""

from __future__ import annotations

from typing import Dict, List


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    frac = k - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


class LatencyTracker:
    def __init__(self) -> None:
        self._ttft_ms: List[float] = []
        self._itl_ms: List[float] = []
        self._tokens: int = 0

    def record(self, ttft_ms: float, itl_ms: float, output_tokens: int) -> None:
        self._ttft_ms.append(float(ttft_ms))
        self._itl_ms.append(float(itl_ms))
        self._tokens += int(output_tokens)

    def summary(self) -> Dict[str, float]:
        return {
            "count": float(len(self._ttft_ms)),
            "total_tokens": float(self._tokens),
            "ttft_p50_ms": percentile(self._ttft_ms, 50),
            "ttft_p90_ms": percentile(self._ttft_ms, 90),
            "ttft_p99_ms": percentile(self._ttft_ms, 99),
            "itl_p50_ms": percentile(self._itl_ms, 50),
            "itl_p90_ms": percentile(self._itl_ms, 90),
        }
''',
    "taskflow/cli.py": '''"""CLI utility for summarizing taskflow benchmark JSON files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict


def format_report(data: Dict[str, Any], fmt: str = "json") -> str:
    if fmt == "json":
        return json.dumps(data, indent=2, sort_keys=True)
    raise ValueError(f"unsupported format: {fmt}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="taskflow")
    ap.add_argument("input", type=Path, help="Path to JSON metrics file")
    ap.add_argument("--format", default="json", choices=["json"], help="Output format")
    args = ap.parse_args(argv)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    print(format_report(data, fmt=args.format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
''',
    "tests/__init__.py": "",
    "tests/test_existing.py": '''import unittest
from taskflow import DAG, CycleError, PrefixCache, LatencyTracker


class TestExisting(unittest.TestCase):
    def test_dag_topo_and_critical_path(self):
        d = DAG()
        d.add_task("a", duration_ms=10)
        d.add_task("b", deps=["a"], duration_ms=20)
        d.add_task("c", deps=["a"], duration_ms=5)
        d.add_task("d", deps=["b", "c"], duration_ms=7)
        self.assertEqual(d.topological_sort(), ["a", "b", "c", "d"])
        self.assertAlmostEqual(d.critical_path_ms(), 37.0)

    def test_dag_cycle_raises(self):
        d = DAG()
        d.add_task("a", deps=["b"])
        d.add_task("b", deps=["a"])
        with self.assertRaises(CycleError):
            d.topological_sort()

    def test_prefix_cache_basic(self):
        c = PrefixCache(max_tokens=1000)
        c.fork("root", 200, now=1.0)
        c.fork("child", 300, parent_id="root", now=2.0)
        self.assertEqual(c.total_tokens(), 500)
        dropped = c.drop("root", cascade=True)
        self.assertEqual(set(dropped), {"root", "child"})
        self.assertEqual(len(c), 0)

    def test_latency_tracker(self):
        t = LatencyTracker()
        t.record(100, 10, 50)
        t.record(200, 20, 100)
        s = t.summary()
        self.assertEqual(s["count"], 2.0)
        self.assertEqual(s["total_tokens"], 150.0)
        self.assertAlmostEqual(s["ttft_p50_ms"], 150.0)


if __name__ == "__main__":
    unittest.main()
''',
    "docs/overview.md": """# taskflow Overview

`taskflow` is a pure-Python library for DAG scheduling, hierarchical prefix-tree KV cache
simulation, and streaming inference latency metrics.
""",
}

# ============================================================================
# 8 Coding Agent Tasks + Hidden Acceptance Verifiers
# ============================================================================

TASKS: list[dict[str, str]] = [
    {
        "id": "t1_retry_backoff",
        "kind": "feature",
        "prompt": (
            "In this repository (`taskflow`), add a function `execute_with_retry(fn, max_attempts=3, "
            "base_delay_s=0.1, backoff_factor=2.0, retry_on=(Exception,), sleep_fn=None)` in "
            "`taskflow/dag.py` and re-export it from `taskflow/__init__.py`.\n"
            "Requirements:\n"
            "1. Call `fn()` up to `max_attempts` times (must raise `ValueError` if `max_attempts < 1`).\n"
            "2. If `fn()` raises an exception matching `retry_on` and attempts remain, wait "
            "`base_delay_s * (backoff_factor ** (attempt - 1))` using `sleep_fn` (default `time.sleep`).\n"
            "3. Exceptions NOT matching `retry_on` must propagate immediately without sleeping or retrying.\n"
            "4. If all attempts fail, re-raise the last exception.\n"
            "Add unit tests in `tests/test_retry.py` and run `python3 -m unittest discover -s tests` "
            "to verify all tests pass."
        ),
    },
    {
        "id": "t2_cache_eviction",
        "kind": "feature",
        "prompt": (
            "In `taskflow/cache.py`, implement memory-budget eviction on `PrefixCache`:\n"
            "1. Add `evict_to_budget(self, now: float = 0.0) -> List[str]`: while `self.total_tokens() > self.max_tokens`, "
            "evict the least-recently-used (`last_used` smallest, tie-break by `ctx_id`) UNPINNED leaf entry "
            "(an entry with no currently existing children and `not self.is_pinned(cid, now)`). If no unpinned "
            "leaf exists, stop evicting. Return the list of evicted `ctx_id`s in eviction order.\n"
            "2. Fix `drop()` so that dropping a child entry also removes its `ctx_id` from its parent's `children` list.\n"
            "3. Add unit tests in `tests/test_cache_eviction.py` and verify all tests pass with "
            "`python3 -m unittest discover -s tests`."
        ),
    },
    {
        "id": "t3_sliding_window",
        "kind": "feature",
        "prompt": (
            "In `taskflow/metrics.py`, add a `SlidingWindowMetrics(window_s: float = 60.0)` class and "
            "re-export it from `taskflow/__init__.py`.\n"
            "Requirements:\n"
            "1. `record(self, ts: float, ttft_ms: float, output_tokens: int) -> None` records an event at timestamp `ts`.\n"
            "2. `prune(self, now: float) -> int` removes events strictly older than `now - self.window_s` and returns the number removed.\n"
            "3. `snapshot(self, now: float) -> Dict[str, float]` prunes first, then returns keys: "
            "`count`, `ttft_p50_ms`, `ttft_p90_ms`, `tokens_per_s` (`sum(output_tokens) / window_s`), and "
            "`requests_per_s` (`count / window_s`).\n"
            "Add unit tests in `tests/test_sliding_window.py` and verify all tests pass with "
            "`python3 -m unittest discover -s tests`."
        ),
    },
    {
        "id": "t4_dag_waves",
        "kind": "feature",
        "prompt": (
            "In `taskflow/dag.py`, add two methods to `DAG`:\n"
            "1. `parallel_waves(self) -> List[List[str]]`: groups tasks into level-by-level parallel execution "
            "waves (wave 0 has tasks with no deps; wave k has tasks whose deps are all in waves < k; each wave "
            "sorted alphabetically). Raises `CycleError` if a cycle exists.\n"
            "2. `subgraph_for(self, targets: Iterable[str]) -> DAG`: returns a new `DAG` containing only the "
            "target tasks and all of their transitive dependencies (preserving `duration_ms` and `deps`). "
            "Raises `KeyError` if any target is missing.\n"
            "Add unit tests in `tests/test_dag_waves.py` and verify all tests pass with "
            "`python3 -m unittest discover -s tests`."
        ),
    },
    {
        "id": "t5_fix_cycles",
        "kind": "bugfix",
        "prompt": (
            "Inspect `DAG.detect_cycles()` in `taskflow/dag.py`. It currently misses cycles in disconnected "
            "components because it only starts DFS from the first inserted node.\n"
            "Fix `detect_cycles()` so it discovers cycles across ALL components of the graph (including "
            "self-loops `a -> a` and multiple disconnected cycles) and returns empty list `[]` for acyclic graphs "
            "without duplicating the same cycle.\n"
            "Write a thorough test suite in `tests/test_cycles.py` covering empty graphs, diamond DAGs, "
            "self-loops, single cycles, and multiple disconnected cycles, and verify all tests pass with "
            "`python3 -m unittest discover -s tests`."
        ),
    },
    {
        "id": "t6_cache_tests",
        "kind": "tests",
        "prompt": (
            "Inspect `taskflow/cache.py` and write a comprehensive test suite `tests/test_cache_tree.py` "
            "covering: multi-level fork trees, `get()` updating `last_used`, `pin()`/`unpin()`/`is_pinned()` "
            "boundary conditions (exact expiration time), non-cascade vs cascade `drop()`, and duplicate/missing "
            "parent errors. Also fix the bug in `PrefixCache.drop()` where a dropped child remains listed in its "
            "parent's `children` list. Run `python3 -m unittest discover -s tests` and make sure every test passes."
        ),
    },
    {
        "id": "t7_docs_api",
        "kind": "docs",
        "prompt": (
            "Read all source modules under `taskflow/` (`dag.py`, `cache.py`, `metrics.py`, `cli.py`) and "
            "write an accurate, concise API reference in `docs/api_reference.md`.\n"
            "It must include Markdown sections for `DAG`, `TaskNode`, `CycleError`, `PrefixCache`, `CacheEntry`, "
            "`LatencyTracker`, `percentile`, and `format_report`, documenting each public method signature and "
            "a short runnable Python code snippet. Run `python3 -m unittest discover -s tests` to confirm nothing broke."
        ),
    },
    {
        "id": "t8_cli_markdown",
        "kind": "docs_and_cli",
        "prompt": (
            "Extend `taskflow/cli.py` so `--format` accepts both `json` and `markdown`:\n"
            "1. In `format_report(data, fmt='json')`, when `fmt == 'markdown'`, return a valid Markdown table "
            "(`| Metric | Value |` header row, separator row `|---|---|`, and one row per sorted key in `data`).\n"
            "2. Write `docs/cli_guide.md` explaining how to run `python3 -m taskflow.cli` with `--format json` "
            "and `--format markdown`, including an example table.\n"
            "3. Add unit tests in `tests/test_cli.py` and run `python3 -m unittest discover -s tests` to verify all tests pass."
        ),
    },
]


def create_repo(workdir: Path) -> None:
    for rel, content in TEMPLATE_FILES.items():
        p = workdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def verify_task(task_id: str, workdir: Path) -> tuple[bool, str]:
    """Run independent hidden acceptance checks for `task_id` in `workdir`."""
    # First: existing + agent-added unit tests must pass.
    r = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode != 0:
        return False, f"unittest failed: {(r.stdout + r.stderr)[-500:]}"

    checks: dict[str, str] = {
        "t1_retry_backoff": r"""
import taskflow
from taskflow import execute_with_retry
sleeps = []
n = [0]
def flaky():
    n[0] += 1
    if n[0] < 3:
        raise RuntimeError("boom")
    return "ok"
assert execute_with_retry(flaky, max_attempts=3, base_delay_s=0.2, backoff_factor=2.0, retry_on=(RuntimeError,), sleep_fn=sleeps.append) == "ok"
assert len(sleeps) == 2 and abs(sleeps[0] - 0.2) < 1e-6 and abs(sleeps[1] - 0.4) < 1e-6
sleeps.clear()
try:
    execute_with_retry(lambda: (_ for _ in ()).throw(KeyError("no")), max_attempts=3, retry_on=(RuntimeError,), sleep_fn=sleeps.append)
    assert False
except KeyError:
    assert sleeps == []
try:
    execute_with_retry(lambda: 1, max_attempts=0)
    assert False
except ValueError:
    pass
print("ACCEPT_OK")
""",
        "t2_cache_eviction": r"""
from taskflow import PrefixCache
c = PrefixCache(max_tokens=500)
c.fork("root", 200, now=1.0)
c.fork("c1", 200, parent_id="root", now=2.0)
c.fork("c2", 200, parent_id="root", now=3.0)
c.pin("c1", ttl=10.0, now=3.0)
ev = c.evict_to_budget(now=5.0)
assert ev == ["c2"], f"expected ['c2'], got {ev}"
assert c.total_tokens() == 400
assert "c2" not in c.get("root", now=6.0).children
c.unpin("c1")
c.max_tokens = 200
ev2 = c.evict_to_budget(now=7.0)
assert ev2 == ["c1"], f"expected ['c1'], got {ev2}"
assert c.get("root", now=8.0).children == []
print("ACCEPT_OK")
""",
        "t3_sliding_window": r"""
from taskflow import SlidingWindowMetrics
m = SlidingWindowMetrics(window_s=10.0)
m.record(1.0, 100.0, 50)
m.record(8.0, 200.0, 100)
m.record(12.0, 300.0, 200)
snap = m.snapshot(now=15.0)
assert snap["count"] == 2.0, snap
assert abs(snap["ttft_p50_ms"] - 250.0) < 1e-6, snap
assert abs(snap["tokens_per_s"] - 30.0) < 1e-6, snap
assert abs(snap["requests_per_s"] - 0.2) < 1e-6, snap
print("ACCEPT_OK")
""",
        "t4_dag_waves": r"""
from taskflow import DAG, CycleError
d = DAG()
d.add_task("a", duration_ms=1)
d.add_task("b", deps=["a"], duration_ms=2)
d.add_task("c", deps=["a"], duration_ms=3)
d.add_task("d", deps=["b", "c"], duration_ms=4)
d.add_task("z", duration_ms=5)
assert d.parallel_waves() == [["a", "z"], ["b", "c"], ["d"]], d.parallel_waves()
sub = d.subgraph_for(["b"])
assert set(sub.tasks()) == {"a", "b"}, sub.tasks()
assert sub.get_task("b").duration_ms == 2.0
try:
    d.subgraph_for(["nonexistent"])
    assert False
except KeyError:
    pass
print("ACCEPT_OK")
""",
        "t5_fix_cycles": r"""
from taskflow import DAG
d = DAG()
d.add_task("ok1")
d.add_task("ok2", deps=["ok1"])
d.add_task("x", deps=["y"])
d.add_task("y", deps=["x"])
d.add_task("self", deps=["self"])
cycles = d.detect_cycles()
assert len(cycles) >= 2, f"expected >=2 cycles, got {cycles}"
flat = {n for cyc in cycles for n in cyc}
assert {"x", "y", "self"}.issubset(flat), flat
d2 = DAG()
d2.add_task("a")
d2.add_task("b", deps=["a"])
assert d2.detect_cycles() == []
print("ACCEPT_OK")
""",
        "t6_cache_tests": r"""
from pathlib import Path
from taskflow import PrefixCache
assert Path("tests/test_cache_tree.py").is_file()
c = PrefixCache()
c.fork("r", 100, now=0.0)
c.fork("a", 50, parent_id="r", now=1.0)
c.drop("a")
assert "a" not in c.get("r", now=2.0).children
print("ACCEPT_OK")
""",
        "t7_docs_api": r"""
from pathlib import Path
p = Path("docs/api_reference.md")
assert p.is_file(), "docs/api_reference.md missing"
txt = p.read_text(encoding="utf-8")
for sym in ["DAG", "TaskNode", "CycleError", "PrefixCache", "CacheEntry", "LatencyTracker", "percentile", "format_report"]:
    assert sym in txt, f"missing {sym} in docs/api_reference.md"
assert "```python" in txt or "```" in txt
print("ACCEPT_OK")
""",
        "t8_cli_markdown": r"""
import json, subprocess, sys
from pathlib import Path
from taskflow.cli import format_report
md = format_report({"b": 2, "a": 1}, fmt="markdown")
assert "| Metric | Value |" in md or "| metric | value |" in md.lower(), md
assert "| a | 1 |" in md or "| `a` | 1 |" in md, md
assert Path("docs/cli_guide.md").is_file()
tmp = Path("_sample.json")
tmp.write_text(json.dumps({"ttft_p50_ms": 42.5, "tok_s": 120.0}))
r = subprocess.run([sys.executable, "-m", "taskflow.cli", str(tmp), "--format", "markdown"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
assert "ttft_p50_ms" in r.stdout
print("ACCEPT_OK")
""",
    }
    res = subprocess.run(
        [sys.executable, "-c", checks[task_id]],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode == 0 and "ACCEPT_OK" in res.stdout:
        return True, "ok"
    return False, f"acceptance check failed: {(res.stdout + res.stderr)[-500:]}"


def fetch_json(url: str) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


USAGE_LINE = re.compile(r"LLM response received.*")
USAGE_FIELD = re.compile(r"\b(input_tokens|output_tokens|cache_read_tokens|cache_write_tokens)=(\d+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


async def run_one_task(
    task: dict[str, str],
    octos_bin: str,
    api_type: str,
    base_url: str,
    model: str,
    effort: str,
    omit_ws_hint: bool,
    timeout_s: int,
    run_root: Path,
) -> dict[str, Any]:
    task_dir = run_root / task.get("run_id", task["id"])
    repo_dir = task_dir / "repo"
    data_dir = task_dir / "octos-home"
    repo_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    create_repo(repo_dir)

    # Offline coding profile: disable web/research tools just like benchmark/harness/octos_harbor.py
    cfg = {
        "tool_policy": {
            "deny": ["group:web", "group:research", "deep_search", "site_crawl"]
        }
    }
    (data_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    cmd = [
        octos_bin,
        "chat",
        "--data-dir",
        str(data_dir),
        "--provider",
        "custom",
        "--api-type",
        api_type,
        "--base-url",
        base_url,
        "--model",
        model,
        "--effort",
        effort,
        "--max-iterations",
        "25",
        "--dangerously-bypass-approvals-and-sandbox",
        "--json",
        "--cwd",
        str(repo_dir),
        f"--message={task['prompt']}",
    ]

    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    env["RUST_LOG"] = "octos_agent=info,octos_llm=info"
    env["CUSTOM_API_KEY"] = env.get("CUSTOM_API_KEY", "ominix-local")
    env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY", "ominix-local")
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(k, None)
    if omit_ws_hint:
        env["OCTOS_OMIT_WORKSPACE_HINT"] = "1"

    t0 = time.perf_counter()
    timed_out = False
    stdout_text = ""
    stderr_text = ""
    rc = -1

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(repo_dir),
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        stdout_text = out_b.decode("utf-8", errors="replace")
        stderr_text = err_b.decode("utf-8", errors="replace")
        rc = proc.returncode if proc.returncode is not None else -1
    except asyncio.TimeoutError:
        timed_out = True
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass

    wall_s = time.perf_counter() - t0
    (task_dir / "octos.stdout.json").write_text(stdout_text, encoding="utf-8")
    (task_dir / "octos.stderr.log").write_text(stderr_text, encoding="utf-8")

    # Parse token usage from stderr log lines (mirrors benchmark/harness/octos_harbor.py)
    sums = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
    llm_calls = 0
    for raw in stderr_text.splitlines():
        clean = ANSI.sub("", raw)
        m = USAGE_LINE.search(clean)
        if not m:
            continue
        llm_calls += 1
        for field, val in USAGE_FIELD.findall(m.group(0)):
            sums[field] += int(val)

    octos_err = None
    if stdout_text.strip():
        try:
            last_line = stdout_text.strip().splitlines()[-1]
            j = json.loads(last_line)
            if "error" in j:
                octos_err = str(j["error"])[:300]
            if llm_calls == 0:
                u = j.get("usage") or j
                sums["input_tokens"] = int(u.get("input_tokens") or 0)
                sums["output_tokens"] = int(u.get("output_tokens") or 0)
        except Exception:
            pass

    passed, verify_detail = verify_task(task["id"], repo_dir)
    uncached = sums["input_tokens"] + sums["cache_write_tokens"]
    cached = sums["cache_read_tokens"]
    total_in = uncached + cached
    hit_rate = (cached / total_in) if total_in > 0 else 0.0

    return {
        "task_id": task["id"],
        "kind": task["kind"],
        "passed": passed,
        "verify_detail": verify_detail,
        "wall_s": round(wall_s, 2),
        "timed_out": timed_out,
        "exit_code": rc,
        "llm_calls": llm_calls,
        "uncached_input_tokens": uncached,
        "cached_input_tokens": cached,
        "total_input_tokens": total_in,
        "output_tokens": sums["output_tokens"],
        "cache_hit_rate": round(hit_rate, 4),
        "octos_error": octos_err,
    }


async def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    run_root = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="octos_bench_"))
    run_root.mkdir(parents=True, exist_ok=True)

    selected = []
    for idx in range(args.num_tasks):
        t = dict(TASKS[idx % len(TASKS)])
        t["run_id"] = f"{t['id']}__r{idx // len(TASKS) + 1}" if args.num_tasks > len(TASKS) else t["id"]
        selected.append(t)
    state_before = fetch_json(args.state_url) if args.state_url else None

    sem = asyncio.Semaphore(args.concurrency)

    async def bounded(t: dict[str, str]) -> dict[str, Any]:
        async with sem:
            res = await run_one_task(
                task=t,
                octos_bin=args.octos_bin,
                api_type=args.api_type,
                base_url=args.base_url,
                model=args.model,
                effort=args.effort,
                omit_ws_hint=args.omit_workspace_hint,
                timeout_s=args.timeout_s,
                run_root=run_root,
            )
            mark = "PASS" if res["passed"] else "FAIL"
            print(
                f"  [{mark}] {res['task_id']:18s} | wall={res['wall_s']:6.1f}s | calls={res['llm_calls']:2d} "
                f"| in={res['total_input_tokens']:6d} (hit={res['cache_hit_rate']*100:4.1f}%) "
                f"| out={res['output_tokens']:5d} | {res['verify_detail'][:60]}",
                flush=True,
            )
            return res

    print(
        f"=== Octos Agent Benchmark [{args.label}] api_type={args.api_type} "
        f"C={args.concurrency} tasks={len(selected)} effort={args.effort} ===",
        flush=True,
    )
    t_suite0 = time.perf_counter()
    results = await asyncio.gather(*(bounded(t) for t in selected))
    suite_wall_s = time.perf_counter() - t_suite0
    state_after = fetch_json(args.state_url) if args.state_url else None

    passed_n = sum(1 for r in results if r["passed"])
    walls = [r["wall_s"] for r in results]
    tot_in = sum(r["total_input_tokens"] for r in results)
    tot_cached = sum(r["cached_input_tokens"] for r in results)
    tot_out = sum(r["output_tokens"] for r in results)
    tot_calls = sum(r["llm_calls"] for r in results)

    # Also compute engine-side APC cache hit delta if `/v1/oasp/state` reported Prometheus counters
    engine_apc_hit_rate = None
    try:
        c0 = state_before["replicas"][0]["counters"]
        c1 = state_after["replicas"][0]["counters"]
        dh = float(c1["prefix_cache_hits_total"]) - float(c0["prefix_cache_hits_total"])
        dq = float(c1["prefix_cache_queries_total"]) - float(c0["prefix_cache_queries_total"])
        if dq > 0:
            engine_apc_hit_rate = round(dh / dq, 4)
    except Exception:
        pass

    summary = {
        "label": args.label,
        "api_type": args.api_type,
        "base_url": args.base_url,
        "model": args.model,
        "effort": args.effort,
        "concurrency": args.concurrency,
        "omit_workspace_hint": args.omit_workspace_hint,
        "num_tasks": len(results),
        "passed": passed_n,
        "pass_rate": round(passed_n / max(1, len(results)), 4),
        "suite_wall_s": round(suite_wall_s, 2),
        "median_task_s": round(statistics.median(walls), 2) if walls else 0.0,
        "tasks_per_min": round(len(results) / (suite_wall_s / 60.0), 2) if suite_wall_s > 0 else 0.0,
        "total_llm_calls": tot_calls,
        "total_input_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "total_uncached_tokens": tot_in - tot_cached,
        "total_output_tokens": tot_out,
        "client_cache_hit_rate": round(tot_cached / tot_in, 4) if tot_in > 0 else 0.0,
        "engine_apc_hit_rate": engine_apc_hit_rate,
        "agg_output_tok_per_s": round(tot_out / suite_wall_s, 1) if suite_wall_s > 0 else 0.0,
        "work_dir": str(run_root),
        "tasks": results,
    }

    print(
        f"SUMMARY [{args.label}]: {passed_n}/{len(results)} passed ({summary['pass_rate']*100:.1f}%) | "
        f"wall={summary['suite_wall_s']}s | median={summary['median_task_s']}s | "
        f"tasks/min={summary['tasks_per_min']} | calls={tot_calls} | "
        f"out_tok={tot_out} ({summary['agg_output_tok_per_s']} tok/s) | "
        f"cache_hit={summary['client_cache_hit_rate']*100:.1f}% (engine_apc={engine_apc_hit_rate})",
        flush=True,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="ascend-oasp")
    ap.add_argument("--octos-bin", default=shutil.which("octos") or "octos")
    ap.add_argument("--api-type", default="oasp", choices=["oasp", "openai", "responses"])
    ap.add_argument("--base-url", default="ws://127.0.0.1:8088/v1/oasp/ws")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--effort", default="low", choices=["none", "low", "medium", "high"])
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--num-tasks", type=int, default=8)
    ap.add_argument("--timeout-s", type=int, default=240)
    ap.add_argument("--omit-workspace-hint", action="store_true", default=True)
    ap.add_argument("--state-url", default="http://127.0.0.1:8088/v1/oasp/state")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    asyncio.run(run_suite(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

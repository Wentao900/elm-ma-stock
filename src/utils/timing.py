"""
Module: src/utils/timing.py  (V3, spec §16.3)

Tiny in-process latency recorder. Used by `LLMClient`, the multi-agent
runner, and the backtest script to attribute end-to-end SLA per stage.

Design:
- Stage names are arbitrary strings (e.g. "llm_call", "embedding",
  "memory_retrieval", "coordinator", "backtest").
- All times are wall-clock via `time.perf_counter()` (PSF License, stdlib).
- Records are accumulated in a process-local registry; flush to JSON at the
  end of the run via `dump_latency_records()`.

NOT designed for thread-safety. V3 pipeline is single-process.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class LatencyRecord:
    stage: str
    elapsed_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class LatencyRegistry:
    """Process-local registry. Default-instance is exposed at module level."""

    def __init__(self) -> None:
        self._records: List[LatencyRecord] = []
        self._enabled: bool = True

    def reset(self) -> None:
        self._records.clear()

    def enable(self, on: bool = True) -> None:
        self._enabled = bool(on)

    def add(self, stage: str, elapsed_ms: float,
            metadata: Optional[Dict[str, Any]] = None) -> None:
        if not self._enabled:
            return
        self._records.append(LatencyRecord(
            stage=stage,
            elapsed_ms=float(elapsed_ms),
            metadata=dict(metadata or {}),
        ))

    @property
    def records(self) -> List[LatencyRecord]:
        return list(self._records)

    def summary(self) -> Dict[str, Dict[str, float]]:
        """Per-stage aggregate (count / mean / p50 / p95 / sum) in milliseconds."""
        from collections import defaultdict
        buckets: Dict[str, List[float]] = defaultdict(list)
        for r in self._records:
            buckets[r.stage].append(r.elapsed_ms)
        out: Dict[str, Dict[str, float]] = {}
        for stage, vals in buckets.items():
            vals_sorted = sorted(vals)
            n = len(vals_sorted)
            out[stage] = {
                "count": int(n),
                "sum_ms": float(sum(vals_sorted)),
                "mean_ms": float(sum(vals_sorted) / n) if n else 0.0,
                "p50_ms": float(vals_sorted[n // 2]) if n else 0.0,
                "p95_ms": float(vals_sorted[min(int(0.95 * n), n - 1)]) if n else 0.0,
                "max_ms": float(vals_sorted[-1]) if n else 0.0,
            }
        return out


# default process-local registry
REGISTRY = LatencyRegistry()


@contextmanager
def timed(stage: str, metadata: Optional[Dict[str, Any]] = None,
          registry: Optional[LatencyRegistry] = None):
    """Usage:
        with timed("llm_call", {"model": "qwen-plus"}):
            response = client.chat(...)
    """
    reg = registry or REGISTRY
    t0 = time.perf_counter()
    try:
        yield
    finally:
        reg.add(stage, (time.perf_counter() - t0) * 1000.0, metadata)


def dump_latency_records(path: str,
                         registry: Optional[LatencyRegistry] = None) -> None:
    reg = registry or REGISTRY
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "records":  [r.__dict__ for r in reg.records],
        "summary":  reg.summary(),
        "n_total":  len(reg.records),
    }
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_latency_records(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

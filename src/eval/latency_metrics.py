"""
Module: src/eval/latency_metrics.py  (V3, spec §16.3)

Read a latency dump produced by `src/utils/timing.py` and compute SLA-style
aggregates:

    - per_stage:   count / sum / mean / p50 / p95 / max  (ms)
    - per_decision: end-to-end milliseconds spent inside the multi-agent loop
      for ONE (date, instrument) sample (sum of `multi_agent_decision` records).
    - llm_token_throughput: tokens / second across non-cached LLM calls.
    - cost-per-decision (optional, with a price table).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..utils.timing import load_latency_records


def _percentile(values, q: float) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, q))


def _summarise(values) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"count": 0, "sum_ms": 0.0, "mean_ms": 0.0,
                "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "count":   int(arr.size),
        "sum_ms":  float(arr.sum()),
        "mean_ms": float(arr.mean()),
        "p50_ms":  _percentile(arr, 50),
        "p95_ms":  _percentile(arr, 95),
        "max_ms":  float(arr.max()),
    }


def latency_report(latency_path: str,
                   price_per_1k_prompt_tokens_usd: float = 0.0,
                   price_per_1k_completion_tokens_usd: float = 0.0) -> Dict:
    payload = load_latency_records(latency_path)
    records = payload.get("records", [])
    if not records:
        return {"per_stage": {}, "per_decision": {}, "llm_throughput": {}, "cost_usd": {}}

    from collections import defaultdict
    buckets = defaultdict(list)
    for r in records:
        buckets[r["stage"]].append(float(r["elapsed_ms"]))

    per_stage = {stage: _summarise(vals) for stage, vals in buckets.items()}

    # ---- per-decision end-to-end (sum of `multi_agent_decision` calls) ----
    dec = buckets.get("multi_agent_decision", [])
    per_decision = _summarise(dec)

    # ---- LLM token throughput ----
    prompt_tokens = 0
    completion_tokens = 0
    llm_elapsed_ms = 0.0
    for r in records:
        if r["stage"] != "llm_call":
            continue
        m = r.get("metadata", {}) or {}
        prompt_tokens     += int(m.get("prompt_tokens") or 0)
        completion_tokens += int(m.get("completion_tokens") or 0)
        llm_elapsed_ms    += float(r["elapsed_ms"])
    tot_tokens = prompt_tokens + completion_tokens
    throughput = {
        "prompt_tokens":     prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens":      tot_tokens,
        "llm_elapsed_ms":    llm_elapsed_ms,
        "tokens_per_second": float(tot_tokens / (llm_elapsed_ms / 1000.0))
                              if llm_elapsed_ms > 0 else 0.0,
    }

    cost = {
        "prompt_cost_usd":     float(prompt_tokens / 1000.0 * price_per_1k_prompt_tokens_usd),
        "completion_cost_usd": float(completion_tokens / 1000.0 * price_per_1k_completion_tokens_usd),
    }
    cost["total_cost_usd"] = cost["prompt_cost_usd"] + cost["completion_cost_usd"]
    cost["cache_hits"]     = int(per_stage.get("llm_cache_hit", {}).get("count", 0))
    cost["live_calls"]     = int(per_stage.get("llm_call", {}).get("count", 0))

    return {
        "per_stage":      per_stage,
        "per_decision":   per_decision,
        "llm_throughput": throughput,
        "cost_usd":       cost,
    }

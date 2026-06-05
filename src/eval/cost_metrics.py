"""
Module: src/eval/cost_metrics.py

Spec §7.2 'Cost-adjusted Return' and §7.3 LLM cost/latency.
Reads a list of agent log frames + (optional) LLM cache to compute aggregate
cost statistics.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


def llm_cost_from_cache(cache_path: str) -> Dict[str, float]:
    p = Path(cache_path)
    if not p.exists():
        return {"llm_calls_cached": 0, "llm_prompt_tokens": 0, "llm_completion_tokens": 0}
    n_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_calls += 1
            usage = rec.get("usage") or {}
            prompt_tokens     += int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens += int(usage.get("completion_tokens", 0) or 0)
    return {
        "llm_calls_cached":     int(n_calls),
        "llm_prompt_tokens":    int(prompt_tokens),
        "llm_completion_tokens": int(completion_tokens),
    }


def cost_metrics(backtest_returns: pd.DataFrame,
                 llm_cache_path: Optional[str] = None) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if "gross" in backtest_returns and "net" in backtest_returns:
        out["gross_return_total"] = float(backtest_returns["gross"].sum())
        out["net_return_total"]   = float(backtest_returns["net"].sum())
        out["cost_drag"]          = float(backtest_returns.get("cost", pd.Series([0.0])).sum())
    if llm_cache_path:
        out.update(llm_cost_from_cache(llm_cache_path))
    return out

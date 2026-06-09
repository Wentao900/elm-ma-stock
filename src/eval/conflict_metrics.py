"""
Module: src/eval/conflict_metrics.py

Spec §8.2 Table 4 — high-conflict subset analysis (V2 enhanced).

Adds quantile-binned analysis (low / medium / high conflict) on top of the
V1 single-threshold version, so the paper table can show how performance
degrades as conflict rises. Return metrics are computed after aggregating the
selected subset to daily portfolio returns.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .trading_metrics import cumulative_return, max_drawdown, sharpe_ratio


def _slice_metrics(slc: pd.DataFrame, suffix: str) -> Dict[str, float]:
    out: Dict[str, float] = {f"{suffix}_count": int(len(slc))}
    if slc.empty:
        out[f"{suffix}_dir_acc"] = float("nan")
        out[f"{suffix}_cr"] = float("nan")
        out[f"{suffix}_mdd"] = float("nan")
        out[f"{suffix}_sharpe"] = float("nan")
        return out
    if {"direction_pred", "direction_true"}.issubset(slc.columns):
        out[f"{suffix}_dir_acc"] = float((slc["direction_pred"] == slc["direction_true"]).mean())
    else:
        out[f"{suffix}_dir_acc"] = float("nan")
    if "net_return" in slc.columns:
        if "datetime" in slc.columns:
            returns = slc.groupby("datetime")["net_return"].mean().sort_index()
        else:
            returns = slc["net_return"]
        out[f"{suffix}_cr"] = cumulative_return(returns)
        out[f"{suffix}_mdd"] = max_drawdown(returns)
        out[f"{suffix}_sharpe"] = sharpe_ratio(returns)
    else:
        out[f"{suffix}_cr"] = float("nan")
        out[f"{suffix}_mdd"] = float("nan")
        out[f"{suffix}_sharpe"] = float("nan")
    return out


def conflict_metrics(
    merged: pd.DataFrame,
    conflict_quantile: float = 0.75,
    quantile_bins: List[float] = (0.33, 0.66),
) -> Dict[str, float]:
    """`merged` must contain at least: conflict, direction_pred, direction_true,
    net_return.

    Returns the V1 single-threshold metrics PLUS the V2 quantile-bin metrics:
        low_conflict_*    (lowest tercile by default)
        med_conflict_*    (middle tercile)
        high_conflict_*   (top tercile)
    """
    out: Dict[str, float] = {}
    if merged is None or merged.empty or "conflict" not in merged:
        empty = {f"high_conflict_{m}": float("nan") for m in ("dir_acc", "cr", "mdd")}
        empty["high_conflict_count"] = 0
        return empty

    # ---- V1 single-threshold ----
    thr = merged["conflict"].quantile(conflict_quantile)
    hc = merged[merged["conflict"] >= thr]
    out.update(_slice_metrics(hc, "high_conflict"))

    # ---- V2 quantile bins ----
    if len(quantile_bins) >= 2 and len(merged) > len(quantile_bins) + 1:
        q1, q2 = merged["conflict"].quantile(quantile_bins[0]), \
                 merged["conflict"].quantile(quantile_bins[1])
        low = merged[merged["conflict"] <= q1]
        med = merged[(merged["conflict"] > q1) & (merged["conflict"] <= q2)]
        high = merged[merged["conflict"] > q2]
        out.update(_slice_metrics(low,  "low_conflict_bin"))
        out.update(_slice_metrics(med,  "med_conflict_bin"))
        out.update(_slice_metrics(high, "high_conflict_bin"))
        # Degradation = high_conflict_bin metric - low_conflict_bin metric
        for k in ("dir_acc", "cr", "sharpe"):
            l, h = out.get(f"low_conflict_bin_{k}"), out.get(f"high_conflict_bin_{k}")
            if l is not None and h is not None and np.isfinite(l) and np.isfinite(h):
                out[f"conflict_degradation_{k}"] = float(h - l)
    return out

"""
Module: src/eval/prediction_metrics.py

Reference:
- Repository: scikit-learn/scikit-learn (BSD-3)
- URL: https://github.com/scikit-learn/scikit-learn
- Usage: standard public API (mean_absolute_error / mean_squared_error /
  matthews_corrcoef / f1_score).

Spec §7.1 metrics: MAE, RMSE, IC, RankIC, Direction Accuracy, Macro-F1, MCC.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def ic_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    s = pd.Series(y_true).corr(pd.Series(y_pred), method="pearson")
    return float(s) if s is not None else float("nan")


def _groupwise_corr(df: pd.DataFrame, method: str) -> np.ndarray:
    vals = []
    for _, g in df.groupby("g"):
        if len(g) < 2:
            continue
        c = g["y"].corr(g["p"], method=method)
        if pd.notna(c):
            vals.append(float(c))
    return np.asarray(vals, dtype=float)


def cross_sectional_ic_series(y_true: np.ndarray, y_pred: np.ndarray,
                              groups: np.ndarray) -> np.ndarray:
    """Daily Pearson IC series (ACT-style cross-sectional IC)."""
    df = pd.DataFrame({"y": y_true, "p": y_pred, "g": groups})
    return _groupwise_corr(df, method="pearson")


def cross_sectional_rank_ic_series(y_true: np.ndarray, y_pred: np.ndarray,
                                   groups: np.ndarray) -> np.ndarray:
    """Daily Spearman RankIC series."""
    df = pd.DataFrame({"y": y_true, "p": y_pred, "g": groups})
    return _groupwise_corr(df, method="spearman")


def icir_from_series(ic_series: np.ndarray) -> float:
    s = np.asarray(ic_series, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) < 2 or s.std(ddof=1) < 1e-12:
        return float("nan")
    return float(s.mean() / s.std(ddof=1))


def rank_ic_score(y_true: np.ndarray, y_pred: np.ndarray,
                  groups: np.ndarray | None = None) -> float:
    """Cross-sectional Spearman IC.

    If `groups` (e.g. date) is provided, compute the RankIC per group and average.
    """
    if groups is None:
        s = pd.Series(y_true).corr(pd.Series(y_pred), method="spearman")
        return float(s) if s is not None else float("nan")
    vals = cross_sectional_rank_ic_series(y_true, y_pred, groups)
    return float(np.mean(vals)) if len(vals) else float("nan")


def cross_sectional_ic_score(y_true: np.ndarray, y_pred: np.ndarray,
                             groups: np.ndarray) -> float:
    """Mean daily Pearson IC (ACT convention)."""
    vals = cross_sectional_ic_series(y_true, y_pred, groups)
    return float(np.mean(vals)) if len(vals) else float("nan")


def act_style_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                      groups: np.ndarray) -> Dict[str, float]:
    """ACT-aligned signal quality: IC, ICIR, RankIC, RankICIR on test split."""
    ic_s = cross_sectional_ic_series(y_true, y_pred, groups)
    rank_s = cross_sectional_rank_ic_series(y_true, y_pred, groups)
    return {
        "ic_cs":      float(np.mean(ic_s)) if len(ic_s) else float("nan"),
        "icir":       icir_from_series(ic_s),
        "rank_ic":    float(np.mean(rank_s)) if len(rank_s) else float("nan"),
        "rank_icir":  icir_from_series(rank_s),
        "ic_pooled":  ic_score(y_true, y_pred),
        "n_ic_days":  int(len(ic_s)),
    }


def prediction_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                       groups: np.ndarray | None = None) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = ~np.isnan(yt) & ~np.isnan(yp)
    yt, yp = yt[mask], yp[mask]
    g = None if groups is None else np.asarray(groups)[mask]
    if len(yt) == 0:
        base = {k: float("nan") for k in ("mae", "rmse", "ic", "rank_ic")}
        base.update({k: float("nan") for k in ("ic_cs", "icir", "rank_icir", "ic_pooled")})
        return base
    out = {
        "mae":     float(mean_absolute_error(yt, yp)),
        "rmse":    float(np.sqrt(mean_squared_error(yt, yp))),
        "ic":      ic_score(yt, yp),
        "rank_ic": rank_ic_score(yt, yp, g),
    }
    if g is not None and len(g) > 0:
        out.update(act_style_metrics(yt, yp, g))
        out["ic"] = out["ic_cs"]
    return out

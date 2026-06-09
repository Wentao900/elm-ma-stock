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


def _is_constant(values: np.ndarray) -> bool:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return len(v) < 2 or float(np.nanstd(v)) < 1e-12


def _safe_corr(y_true: np.ndarray, y_pred: np.ndarray, method: str = "pearson") -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) < 2 or _is_constant(yt) or _is_constant(yp):
        return float("nan")
    if method == "spearman":
        yt = pd.Series(yt).rank(method="average").to_numpy(dtype=float)
        yp = pd.Series(yp).rank(method="average").to_numpy(dtype=float)
        if _is_constant(yt) or _is_constant(yp):
            return float("nan")
    return float(np.corrcoef(yt, yp)[0, 1])


def ic_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return _safe_corr(y_true, y_pred, method="pearson")


def _groupwise_corr_stats(df: pd.DataFrame, method: str) -> tuple[np.ndarray, int]:
    vals = []
    skipped = 0
    for _, g in df.groupby("g"):
        c = _safe_corr(g["y"].to_numpy(), g["p"].to_numpy(), method=method)
        if pd.notna(c):
            vals.append(float(c))
        else:
            skipped += 1
    return np.asarray(vals, dtype=float), skipped


def _groupwise_corr(df: pd.DataFrame, method: str) -> np.ndarray:
    vals, _ = _groupwise_corr_stats(df, method)
    return vals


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
        return _safe_corr(y_true, y_pred, method="spearman")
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
    df = pd.DataFrame({"y": y_true, "p": y_pred, "g": groups})
    ic_s, skipped_ic = _groupwise_corr_stats(df, method="pearson")
    rank_s, skipped_rank = _groupwise_corr_stats(df, method="spearman")
    total_days = int(df["g"].nunique())
    return {
        "ic_cs":              float(np.mean(ic_s)) if len(ic_s) else float("nan"),
        "icir":               icir_from_series(ic_s),
        "rank_ic":            float(np.mean(rank_s)) if len(rank_s) else float("nan"),
        "rank_icir":          icir_from_series(rank_s),
        "ic_pooled":          ic_score(y_true, y_pred),
        "n_ic_days":          int(len(ic_s)),
        "n_rank_ic_days":     int(len(rank_s)),
        "n_skipped_ic_days":  int(skipped_ic),
        "n_skipped_rank_ic_days": int(skipped_rank),
        "n_total_ic_days":    total_days,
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

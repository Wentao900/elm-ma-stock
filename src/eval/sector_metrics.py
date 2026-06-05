"""
Module: src/eval/sector_metrics.py  (V3, spec §16.3)

Aggregate per-sector metrics on top of either a backtest frame
(`outputs/backtest/<run>.parquet`) or a prediction frame
(`outputs/predictions/<run>.parquet`).

All inputs include `instrument`. The sector map is supplied externally so
this module stays free of YAML / file I/O.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .prediction_metrics import ic_score, rank_ic_score
from .trading_metrics import cumulative_return, max_drawdown, sharpe_ratio


def attach_sector(df: pd.DataFrame, sector_map: Dict[str, str],
                  sector_col: str = "sector") -> pd.DataFrame:
    out = df.copy()
    out[sector_col] = out["instrument"].astype(str).map(sector_map).fillna("unknown")
    return out


def per_sector_backtest_metrics(backtest_df: pd.DataFrame,
                                sector_map: Dict[str, str]) -> pd.DataFrame:
    """`backtest_df` must include [datetime, instrument, net, position, turnover].
    Returns one row per sector with CR / Sharpe / MDD / mean turnover."""
    df = attach_sector(backtest_df, sector_map)
    rows = []
    for sec, g in df.groupby("sector"):
        if g.empty:
            continue
        portfolio = g.groupby("datetime")["net"].mean()
        rows.append({
            "sector":   sec,
            "n_obs":    int(len(g)),
            "cr":       cumulative_return(portfolio),
            "sharpe":   sharpe_ratio(portfolio),
            "mdd":      max_drawdown(portfolio),
            "turnover": float(g["turnover"].mean()) if "turnover" in g else float("nan"),
            "avg_position": float(g["position"].abs().mean()) if "position" in g else float("nan"),
        })
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)


def per_sector_prediction_metrics(pred_df: pd.DataFrame,
                                  sector_map: Dict[str, str],
                                  target_col: str = "target",
                                  pred_col: str = "y_pred") -> pd.DataFrame:
    df = attach_sector(pred_df, sector_map)
    if target_col not in df.columns or pred_col not in df.columns:
        return pd.DataFrame()
    rows = []
    for sec, g in df.groupby("sector"):
        if len(g) < 5:
            continue
        rows.append({
            "sector":  sec,
            "n":       int(len(g)),
            "ic":      ic_score(g[target_col].to_numpy(), g[pred_col].to_numpy()),
            "rank_ic": rank_ic_score(g[target_col].to_numpy(), g[pred_col].to_numpy(),
                                     groups=g["datetime"].to_numpy()),
        })
    return pd.DataFrame(rows).sort_values("ic", ascending=False).reset_index(drop=True)


def sector_exposure_summary(backtest_df: pd.DataFrame,
                            sector_map: Dict[str, str]) -> pd.DataFrame:
    """Average gross / net sector exposure as a fraction of portfolio gross."""
    df = attach_sector(backtest_df, sector_map)
    if "position" not in df.columns or df.empty:
        return pd.DataFrame()
    daily = df.groupby(["datetime", "sector"])["position"].sum().reset_index()
    daily["gross"] = daily["position"].abs()
    pivot = daily.pivot(index="datetime", columns="sector", values="position").fillna(0.0)
    total_gross = pivot.abs().sum(axis=1).replace(0, np.nan)
    avg_net   = pivot.mean(axis=0)
    avg_gross_share = (pivot.abs().div(total_gross, axis=0)).mean(axis=0)
    return pd.DataFrame({
        "sector":          avg_net.index,
        "avg_net_position": avg_net.values,
        "avg_gross_share":  avg_gross_share.values,
    }).sort_values("avg_gross_share", ascending=False).reset_index(drop=True)

"""
Module: src/eval/regime_metrics.py

FINSABER-inspired regime-conditional evaluation (bull / sideways / bear).
Uses a market proxy return series (e.g. CSI300 or equal-weight universe).
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from .trading_metrics import cumulative_return, max_drawdown, sharpe_ratio


def build_market_proxy_returns(price_features: pd.DataFrame,
                               ret_col: str = "ret_1d") -> pd.Series:
    """Equal-weight cross-sectional daily return as market proxy."""
    if ret_col not in price_features.columns:
        raise ValueError(f"missing column {ret_col} in price_features")
    daily = (
        price_features.groupby("datetime")[ret_col]
        .mean()
        .sort_index()
    )
    return daily.rename("market_ret")


def classify_regime(market_returns: pd.Series,
                    lookback: int = 20,
                    bull_threshold: float = 0.05,
                    bear_threshold: float = -0.05) -> pd.Series:
    """Label each date bull / sideways / bear from trailing cumulative return."""
    trailing = (1.0 + market_returns).rolling(lookback).apply(np.prod, raw=True) - 1.0
    labels = pd.Series("sideways", index=market_returns.index, dtype="object")
    labels[trailing >= bull_threshold] = "bull"
    labels[trailing <= bear_threshold] = "bear"
    return labels.rename("regime")


def regime_conditional_trading(net_returns: pd.Series,
                               regime_labels: pd.Series) -> pd.DataFrame:
    """Sharpe / CR / MDD per regime bucket."""
    df = pd.DataFrame({"net": net_returns, "regime": regime_labels})
    df = df.dropna(subset=["net"])
    rows = []
    for regime, g in df.groupby("regime"):
        rets = g["net"]
        rows.append({
            "regime": regime,
            "n_days": int(len(rets)),
            "cr": cumulative_return(rets),
            "sharpe": sharpe_ratio(rets),
            "mdd": max_drawdown(rets),
        })
    return pd.DataFrame(rows).sort_values("regime").reset_index(drop=True)


def regime_conditional_prediction(pred_df: pd.DataFrame,
                                  regime_labels: pd.Series,
                                  target_col: str = "target",
                                  pred_col: str = "y_pred") -> pd.DataFrame:
    """Direction accuracy per regime (StockMem-style)."""
    from .classification_metrics import classification_metrics

    df = pred_df.copy()
    df["regime"] = df["datetime"].map(regime_labels)
    df = df.dropna(subset=[target_col, pred_col, "regime"])
    rows = []
    for regime, g in df.groupby("regime"):
        ytrue = (g[target_col].to_numpy() > 0).astype(int)
        ypred = (g[pred_col].to_numpy() > 0).astype(int)
        m = classification_metrics(ytrue, ypred)
        rows.append({"regime": regime, "n": int(len(g)), **m})
    return pd.DataFrame(rows).sort_values("regime").reset_index(drop=True)


def flatten_regime_metrics(trading_df: pd.DataFrame,
                           prefix: str = "regime") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for _, row in trading_df.iterrows():
        tag = str(row["regime"])
        for col in ("cr", "sharpe", "mdd", "n_days"):
            if col in row:
                out[f"{prefix}_{tag}_{col}"] = float(row[col])
    return out

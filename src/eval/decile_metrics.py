"""
Module: src/eval/decile_metrics.py

Cross-sectional decile spread and long-short alpha (ACT / Qlib style).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .trading_metrics import (
    cumulative_return,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)


def _effective_groups(n_stocks: int, n_groups: int) -> int:
    if n_stocks < 4:
        return 0
    return max(2, min(n_groups, n_stocks // 2))


def _daily_decile_spreads(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str,
    n_groups: int = 10,
) -> pd.DataFrame:
    rows = []
    for dt, g in df.groupby("datetime"):
        g = g.dropna(subset=[target_col, pred_col])
        ng = _effective_groups(len(g), n_groups)
        if ng < 2:
            continue
        ranks = g[pred_col].rank(method="first")
        g = g.copy()
        g["decile"] = pd.qcut(ranks, ng, labels=False, duplicates="drop")
        if g["decile"].nunique() < 2:
            continue
        by_dec = g.groupby("decile")[target_col].mean()
        top = int(by_dec.index.max())
        bot = int(by_dec.index.min())
        rows.append({
            "datetime": dt,
            "top_ret": float(by_dec.loc[top]),
            "bottom_ret": float(by_dec.loc[bot]),
            "spread": float(by_dec.loc[top] - by_dec.loc[bot]),
            "n": int(len(g)),
            "n_groups": ng,
        })
    return pd.DataFrame(rows)


def decile_monotonicity(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str,
    n_groups: int = 10,
) -> float:
    """Fraction of days where top-decile mean return > bottom-decile mean return."""
    spreads = _daily_decile_spreads(df, target_col, pred_col, n_groups)
    if spreads.empty:
        return float("nan")
    return float((spreads["spread"] > 0).mean())


def long_short_decile_returns(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str,
    n_groups: int = 10,
    transaction_cost_bps: float = 10.0,
) -> pd.Series:
    """Daily long top-decile / short bottom-decile spread minus turnover cost."""
    spreads = _daily_decile_spreads(df, target_col, pred_col, n_groups)
    if spreads.empty:
        return pd.Series(dtype=float)
    gross = spreads.set_index("datetime")["spread"]
    # decile membership changes daily → approximate turnover as 100% when spread computed
    cost = (2.0 * transaction_cost_bps / 1e4)
    net = gross - cost
    return net.rename("ls_net")


def decile_alpha_metrics(
    df: pd.DataFrame,
    target_col: str = "target",
    pred_col: str = "y_pred",
    n_groups: int = 10,
    transaction_cost_bps: float = 10.0,
    market_returns: Optional[pd.Series] = None,
    freq: int = 252,
) -> Dict[str, float]:
    """Decile spread + long-short portfolio metrics on test predictions."""
    spreads = _daily_decile_spreads(df, target_col, pred_col, n_groups)
    ls = long_short_decile_returns(
        df, target_col, pred_col, n_groups, transaction_cost_bps,
    )
    if spreads.empty or ls.empty:
        return {
            "decile_spread_mean": float("nan"),
            "decile_spread_std": float("nan"),
            "decile_spread_ir": float("nan"),
            "decile_monotonicity": float("nan"),
            "ls_alpha_cr": float("nan"),
            "ls_alpha_sharpe": float("nan"),
            "ls_alpha_sortino": float("nan"),
            "ls_alpha_mdd": float("nan"),
            "excess_alpha_cr": float("nan"),
            "excess_alpha_sharpe": float("nan"),
            "n_decile_days": 0,
        }

    sp = spreads["spread"]
    out: Dict[str, float] = {
        "decile_spread_mean": float(sp.mean()),
        "decile_spread_std": float(sp.std(ddof=1)) if len(sp) > 1 else float("nan"),
        "decile_spread_ir": float(sp.mean() / sp.std(ddof=1)) if sp.std(ddof=1) > 1e-12 else float("nan"),
        "decile_monotonicity": decile_monotonicity(df, target_col, pred_col, n_groups),
        "ls_alpha_cr": cumulative_return(ls),
        "ls_alpha_sharpe": sharpe_ratio(ls, freq=freq),
        "ls_alpha_sortino": sortino_ratio(ls, freq=freq),
        "ls_alpha_mdd": max_drawdown(ls),
        "n_decile_days": int(len(sp)),
    }

    if market_returns is not None and not market_returns.empty:
        aligned = pd.DataFrame({"ls": ls, "mkt": market_returns}).dropna()
        if len(aligned) > 2:
            excess = aligned["ls"] - aligned["mkt"]
            out["excess_alpha_cr"] = cumulative_return(excess)
            out["excess_alpha_sharpe"] = sharpe_ratio(excess, freq=freq)
        else:
            out["excess_alpha_cr"] = float("nan")
            out["excess_alpha_sharpe"] = float("nan")
    else:
        out["excess_alpha_cr"] = float("nan")
        out["excess_alpha_sharpe"] = float("nan")

    return out

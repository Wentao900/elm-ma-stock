"""
Module: src/eval/trading_metrics.py

Spec §7.2 + §9.3:
    position = signal.shift(shift_bars)       # NEVER use today's signal on today
    strat_ret = position * future_return - turnover * cost

Sharpe / Sortino / MDD / Cost-adjusted Return are pure-numpy formulas (no
empyrical dependency). The 'reference only' note on vectorbt in REFERENCES.md
covers the shift-and-cost convention.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def realised_strategy_returns(
    signal: pd.Series,
    future_return: pd.Series,
    shift_bars: int = 1,
    transaction_cost_bps: float = 10.0,
    position_cap: float = 1.0,
) -> pd.DataFrame:
    """Apply spec §9.3 shift-and-cost convention.

    `shift_bars` is measured in each instrument's tradable bars/sessions. Returns
    columns: position, future_return, gross, turnover, cost, net (= gross - cost).
    """
    s = signal.copy()
    s = s.clip(-position_cap, position_cap)
    pos = s.shift(shift_bars).fillna(0.0)
    turnover = pos.diff().abs().fillna(pos.abs())
    cost = turnover * (transaction_cost_bps / 1e4)
    gross = pos * future_return.astype(float)
    net = gross - cost
    return pd.DataFrame({
        "position": pos,
        "future_return": future_return.astype(float),
        "gross": gross,
        "turnover": turnover,
        "cost": cost,
        "net": net,
    })


def cumulative_return(rets: pd.Series) -> float:
    rets = rets.dropna()
    if rets.empty:
        return 0.0
    return float((1.0 + rets).prod() - 1.0)


def annualised_return(rets: pd.Series, freq: int = 252) -> float:
    rets = rets.dropna()
    if rets.empty:
        return 0.0
    cum = (1.0 + rets).prod()
    years = len(rets) / freq
    if years <= 0:
        return 0.0
    return float(cum ** (1.0 / years) - 1.0)


def sharpe_ratio(rets: pd.Series, rf: float = 0.0, freq: int = 252) -> float:
    rets = rets.dropna()
    if len(rets) < 2 or rets.std() < 1e-12:
        return 0.0
    excess = rets - rf / freq
    return float(np.sqrt(freq) * excess.mean() / excess.std(ddof=1))


def sortino_ratio(rets: pd.Series, rf: float = 0.0, freq: int = 252) -> float:
    rets = rets.dropna()
    if rets.empty:
        return 0.0
    excess = rets - rf / freq
    downside = excess[excess < 0]
    if len(downside) < 2:
        return 0.0
    dd_std = downside.std(ddof=1)
    if not np.isfinite(dd_std) or dd_std < 1e-12:
        return 0.0
    return float(np.sqrt(freq) * excess.mean() / dd_std)


def max_drawdown(rets: pd.Series) -> float:
    rets = rets.dropna()
    if rets.empty:
        return 0.0
    eq = (1.0 + rets).cumprod()
    dd = eq / eq.cummax() - 1.0
    return float(abs(dd.min()))


def trading_metrics(net_returns: pd.Series, turnover: pd.Series | None = None,
                    cost: pd.Series | None = None, freq: int = 252) -> Dict[str, float]:
    out = {
        "cr":        cumulative_return(net_returns),
        "arr":       annualised_return(net_returns, freq),
        "sharpe":    sharpe_ratio(net_returns, freq=freq),
        "sortino":   sortino_ratio(net_returns, freq=freq),
        "mdd":       max_drawdown(net_returns),
        "volatility": float(net_returns.std() * np.sqrt(freq)) if len(net_returns) > 1 else 0.0,
    }
    if turnover is not None:
        out["turnover"] = float(turnover.mean())
    if cost is not None:
        out["avg_cost"] = float(cost.mean())
    return out

"""
Module: src/eval/portfolio_backtest.py  (V3, spec §16.3)

Portfolio-level backtest that adds sector caps and long-only / long-short modes
on top of the V1 per-instrument shift-and-cost formula.

Spec §9.3 invariants (preserved):
    - Position MUST be shift(1) before realising the return.
    - Transaction cost is subtracted per turnover unit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .trading_metrics import realised_strategy_returns, trading_metrics


@dataclass
class PortfolioConfig:
    shift_bars: int = 1
    transaction_cost_bps: float = 10.0
    position_cap: float = 1.0
    annualisation_factor: int = 252
    mode: str = "long_short"               # "long_only" | "long_short"
    sector_exposure_caps: Optional[Dict[str, float]] = None  # gross share per sector
    default_sector_cap: float = 1.0


def _apply_sector_caps(positions: pd.DataFrame,
                       sector_map: Dict[str, str],
                       caps: Dict[str, float],
                       default_cap: float) -> pd.DataFrame:
    """Scale positions per date so that no sector exceeds its gross-share cap."""
    df = positions.copy()
    df["sector"] = df["instrument"].astype(str).map(sector_map).fillna("unknown")
    out_parts = []
    for dt, day in df.groupby("datetime", sort=False):
        gross = day["position"].abs().sum()
        if gross < 1e-9:
            out_parts.append(day)
            continue
        new = day.copy()
        for sec, gsec in day.groupby("sector"):
            cap = float(caps.get(sec, default_cap))
            sec_gross = gsec["position"].abs().sum()
            sec_share = sec_gross / gross if gross > 0 else 0.0
            if sec_share > cap:
                scale = (cap / sec_share)
                new.loc[gsec.index, "position"] = gsec["position"] * scale
        out_parts.append(new)
    return pd.concat(out_parts, ignore_index=True).drop(columns=["sector"])


def _apply_mode(positions: pd.Series, mode: str) -> pd.Series:
    if mode == "long_only":
        return positions.clip(lower=0.0)
    return positions   # long_short: no change


def portfolio_backtest(predictions: pd.DataFrame,
                       cfg: PortfolioConfig,
                       sector_map: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """`predictions` must contain [datetime, instrument, target, position OR y_pred].

    Returns a long frame with [datetime, instrument, position, future_return,
    gross, turnover, cost, net, sector].
    """
    df = predictions.copy().sort_values(["instrument", "datetime"])
    if "position" not in df.columns:
        df["position"] = df["y_pred"].astype(float)
    df["position"] = _apply_mode(df["position"], cfg.mode)
    df["position"] = df["position"].clip(-cfg.position_cap, cfg.position_cap)

    if sector_map and cfg.sector_exposure_caps:
        df = _apply_sector_caps(df[["datetime", "instrument", "position"]].copy(),
                                sector_map=sector_map,
                                caps=cfg.sector_exposure_caps or {},
                                default_cap=cfg.default_sector_cap) \
              .merge(df.drop(columns=["position"]),
                     on=["datetime", "instrument"], how="left")

    pieces = []
    for inst, g in df.groupby("instrument"):
        ret = realised_strategy_returns(
            signal=g["position"].reset_index(drop=True),
            future_return=g["target"].reset_index(drop=True).astype(float),
            shift_bars=cfg.shift_bars,
            transaction_cost_bps=cfg.transaction_cost_bps,
            position_cap=cfg.position_cap,
        )
        ret["datetime"]   = g["datetime"].reset_index(drop=True)
        ret["instrument"] = inst
        pieces.append(ret)
    full = pd.concat(pieces, ignore_index=True)
    if sector_map is not None:
        full["sector"] = full["instrument"].astype(str).map(sector_map).fillna("unknown")
    return full


def portfolio_metrics(portfolio_returns: pd.DataFrame,
                      cfg: PortfolioConfig) -> Dict[str, float]:
    """Aggregate metrics for the equal-weight cross-sectional portfolio."""
    if portfolio_returns is None or portfolio_returns.empty:
        return {}
    daily = portfolio_returns.groupby("datetime")["net"].mean()
    m = trading_metrics(net_returns=daily,
                        turnover=portfolio_returns["turnover"],
                        cost=portfolio_returns["cost"],
                        freq=cfg.annualisation_factor)
    m["mode"] = cfg.mode
    return m

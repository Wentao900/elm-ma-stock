"""
Module: src/eval/benchmark_eval.py

Unified ACT / StockMem / FINSABER-lite evaluation on held-out test predictions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.data.split_dataset import time_based_split
from src.data.universe import load_universe, sector_map

from .classification_metrics import classification_metrics
from .prediction_metrics import act_style_metrics, prediction_metrics
from .decile_metrics import decile_alpha_metrics
from .regime_metrics import (
    build_market_proxy_returns,
    classify_regime,
    flatten_regime_metrics,
    regime_conditional_prediction,
    regime_conditional_trading,
)
from .sector_metrics import per_sector_prediction_metrics
from .trading_metrics import realised_strategy_returns, trading_metrics


def _target_col(horizon: int) -> str:
    return f"target_ret_{horizon}d"


def _resolve_target_col(df: pd.DataFrame, horizon: int) -> str:
    col = _target_col(horizon)
    if col in df.columns:
        return col
    if "target" in df.columns:
        return "target"
    raise ValueError(f"no target column for horizon {horizon}")


def filter_test_split(df: pd.DataFrame, split_cfg: dict) -> pd.DataFrame:
    split = time_based_split(
        df,
        train_end=split_cfg["train_end"],
        val_end=split_cfg["val_end"],
        test_end=split_cfg["test_end"],
    )
    return split.test.copy()


def direction_labels_from_returns(y_true: np.ndarray,
                                  y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """StockMem-style binary up/down; zero returns excluded."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = (yt != 0) & ~np.isnan(yt) & ~np.isnan(yp)
    ytrue = (yt[mask] > 0).astype(int)
    ypred = (yp[mask] > 0).astype(int)
    return ytrue, ypred


def evaluate_prediction_frame(
    pred_df: pd.DataFrame,
    *,
    run_name: str,
    horizon: int,
    split_cfg: dict,
    backtest_cfg: dict,
    regime_cfg: Optional[dict] = None,
    decile_cfg: Optional[dict] = None,
    price_features: Optional[pd.DataFrame] = None,
    universe_config: Optional[str] = None,
    target_mode: str = "auto",
) -> Dict[str, object]:
    """Full benchmark bundle for one prediction parquet."""
    if target_mode == "abnormal" and f"target_abnormal_ret_{horizon}d" in pred_df.columns:
        target_col = f"target_abnormal_ret_{horizon}d"
    elif target_mode == "raw" and f"raw_target_ret_{horizon}d" in pred_df.columns:
        target_col = f"raw_target_ret_{horizon}d"
    else:
        target_col = _resolve_target_col(pred_df, horizon)
    if target_col != "target":
        pred_df = pred_df.drop(columns=["target"], errors="ignore").rename(columns={target_col: "target"})
        target_col = "target"

    test = filter_test_split(pred_df, split_cfg)
    if test.empty:
        return {"run": run_name, "horizon": horizon, "n_test": 0}

    y_true = test[target_col].to_numpy(dtype=float)
    y_pred = test["y_pred"].to_numpy(dtype=float)
    groups = test["datetime"].to_numpy()

    metrics: Dict[str, object] = {
        "run": run_name,
        "horizon": horizon,
        "n_test": int(len(test)),
        "n_instruments": int(test["instrument"].nunique()),
        "test_start": str(test["datetime"].min()),
        "test_end": str(test["datetime"].max()),
    }
    metrics.update(prediction_metrics(y_true, y_pred, groups=groups))

    # StockMem-style direction metrics (sign-based, zeros dropped)
    ytrue_bin, ypred_bin = direction_labels_from_returns(y_true, y_pred)
    if len(ytrue_bin):
        metrics.update(classification_metrics(ytrue_bin, ypred_bin))
        metrics["direction_n"] = int(len(ytrue_bin))

    # Also honour explicit direction columns when present (multi-agent)
    if {"direction_pred", "direction_true"}.issubset(test.columns):
        mask = test["direction_true"].isin(["up", "down"])
        sub = test.loc[mask]
        if not sub.empty:
            yt = (sub["direction_true"] == "up").astype(int).to_numpy()
            yp = (sub["direction_pred"] == "up").astype(int).to_numpy()
            agent_cls = classification_metrics(yt, yp)
            metrics.update({f"agent_{k}": v for k, v in agent_cls.items()})

    # Trading metrics on test period
    pieces = []
    for inst, g in test.sort_values(["instrument", "datetime"]).groupby("instrument"):
        sig = g["y_pred"].astype(float)
        ret = realised_strategy_returns(
            signal=sig.reset_index(drop=True),
            future_return=g[target_col].reset_index(drop=True).astype(float),
            shift_bars=backtest_cfg["shift_bars"],
            transaction_cost_bps=backtest_cfg["transaction_cost_bps"],
            position_cap=backtest_cfg["position_cap"],
        )
        ret["datetime"] = g["datetime"].reset_index(drop=True)
        ret["instrument"] = inst
        pieces.append(ret)
    bt = pd.concat(pieces, ignore_index=True)
    portfolio = bt.groupby("datetime")["net"].mean()
    metrics.update(trading_metrics(
        net_returns=portfolio,
        turnover=bt["turnover"],
        cost=bt["cost"],
        freq=backtest_cfg["annualisation_factor"],
    ))

    # Decile spread / long-short alpha (ACT / Qlib style)
    if decile_cfg is not False:
        cfg_d = decile_cfg or {}
        mkt = None
        if price_features is not None and "ret_1d" in price_features.columns:
            mkt = build_market_proxy_returns(price_features)
        metrics.update(decile_alpha_metrics(
            test,
            target_col=target_col,
            pred_col="y_pred",
            n_groups=int(cfg_d.get("n_groups", 10)),
            transaction_cost_bps=float(backtest_cfg.get("transaction_cost_bps", 10)),
            market_returns=mkt,
            freq=int(backtest_cfg.get("annualisation_factor", 252)),
        ))

    # Regime-conditional (FINSABER-inspired)
    if regime_cfg and price_features is not None:
        market = build_market_proxy_returns(price_features)
        labels = classify_regime(
            market,
            lookback=int(regime_cfg.get("lookback_days", 20)),
            bull_threshold=float(regime_cfg.get("bull_threshold", 0.05)),
            bear_threshold=float(regime_cfg.get("bear_threshold", -0.05)),
        )
        r_trade = regime_conditional_trading(portfolio, labels)
        r_pred = regime_conditional_prediction(test, labels, target_col=target_col)
        metrics.update(flatten_regime_metrics(r_trade))
        for _, row in r_pred.iterrows():
            tag = row["regime"]
            metrics[f"regime_{tag}_direction_acc"] = float(row["direction_acc"])
            metrics[f"regime_{tag}_mcc"] = float(row["mcc"])

    # Per-sector IC (ACT appendix style)
    if universe_config and Path(universe_config).exists():
        sec = per_sector_prediction_metrics(
            test, sector_map(load_universe(universe_config)), target_col=target_col,
        )
        if not sec.empty:
            metrics["sector_ic_mean"] = float(sec["ic"].mean())
            metrics["sector_rank_ic_mean"] = float(sec["rank_ic"].mean())

    return metrics


def aggregate_seed_metrics(rows: List[Dict[str, object]],
                           group_keys: Iterable[str] = ("model", "horizon")) -> pd.DataFrame:
    """Mean ± std across seeds for numeric fields."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    skip = {
        "horizon", "seed", "n_test", "n_instruments", "direction_n",
        "n_ic_days", "n_rank_ic_days", "n_skipped_ic_days",
        "n_skipped_rank_ic_days", "n_total_ic_days",
    }
    num_cols = [c for c in num_cols if c not in skip]
    grouped = df.groupby(list(group_keys), dropna=False)
    mean = grouped[num_cols].mean().add_suffix("_mean")
    std = grouped[num_cols].std(ddof=0).add_suffix("_std")
    meta = grouped[["n_test", "n_instruments"]].first()
    return pd.concat([meta, mean, std], axis=1).reset_index()

"""
scripts/17_run_rolling_benchmark.py

FINSABER-inspired rolling walk-forward LightGBM on CSI300 / extended universe.
Compares per-window:
  - equal-weight signal backtest (per-stock y_pred)
  - cross-sectional decile long-short alpha
  - buy-and-hold (ret_1d EW)

Writes: outputs/metrics/rolling_benchmark_csi300.json
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.numerical_agent import select_numerical_features
from src.eval.decile_metrics import decile_alpha_metrics, long_short_decile_returns
from src.eval.prediction_metrics import act_style_metrics
from src.eval.trading_metrics import (
    cumulative_return,
    max_drawdown,
    realised_strategy_returns,
    sharpe_ratio,
    trading_metrics,
)
from src.models import LightGBMModel
from src.utils import ensure_dir, get_logger, load_yaml, set_global_seed

log = get_logger("scripts.17_run_rolling_benchmark")


def _walk_forward_windows(dates: pd.Series, train_months: int, test_months: int,
                          step_months: int):
    dmin, dmax = dates.min(), dates.max()
    windows = []
    cursor = dmin + pd.DateOffset(months=train_months)
    while cursor + pd.DateOffset(months=test_months) <= dmax:
        train_start = cursor - pd.DateOffset(months=train_months)
        train_end = cursor - pd.Timedelta(days=1)
        test_start = cursor
        test_end = cursor + pd.DateOffset(months=test_months) - pd.Timedelta(days=1)
        windows.append((train_start, train_end, test_start, test_end))
        cursor = cursor + pd.DateOffset(months=step_months)
    return windows


def _clean_returns(s: pd.Series) -> pd.Series:
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    return s.sort_index()


def _safe(v):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    return float(v)


def _portfolio_signal_backtest(test: pd.DataFrame, yhat: np.ndarray, target: str,
                               bt_cfg: dict) -> tuple[dict, pd.Series]:
    test = test.copy()
    test["y_pred"] = yhat
    pieces = []
    for inst, g in test.groupby("instrument"):
        sig = g["y_pred"].astype(float)
        ret = realised_strategy_returns(
            signal=sig.reset_index(drop=True),
            future_return=g[target].reset_index(drop=True).astype(float),
            shift_bars=bt_cfg["shift_bars"],
            transaction_cost_bps=bt_cfg["transaction_cost_bps"],
            position_cap=bt_cfg["position_cap"],
        )
        ret["datetime"] = g["datetime"].reset_index(drop=True)
        pieces.append(ret)
    full = pd.concat(pieces, ignore_index=True)
    port = _clean_returns(full.groupby("datetime")["net"].mean())
    metrics = trading_metrics(
        net_returns=port,
        turnover=full["turnover"],
        cost=full["cost"],
        freq=bt_cfg["annualisation_factor"],
    )
    return metrics, port


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_config", default="configs/benchmark.yaml")
    ap.add_argument("--universe_config", default="configs/benchmark_universe.yaml")
    ap.add_argument("--backtest_config", default="configs/backtest.yaml")
    args = ap.parse_args()

    bench = load_yaml(args.benchmark_config)
    uni_cfg = load_yaml(args.universe_config)
    bt_cfg = load_yaml(args.backtest_config)
    roll = uni_cfg.get("rolling", bench.get("rolling", {}))
    target_col = f"target_ret_{roll['horizon']}d"
    cost_bps = bt_cfg["transaction_cost_bps"]

    if uni_cfg.get("use_csi300_full") and roll.get("use_csi300", True):
        feat_path = Path(uni_cfg["paths"]["processed_csi300"])
        out_path = Path(uni_cfg["paths"].get("metrics_out_csi300",
                                               uni_cfg["paths"]["metrics_out"]))
    else:
        feat_path = Path(uni_cfg["paths"]["processed"])
        out_path = Path(uni_cfg["paths"]["metrics_out"])

    if not feat_path.exists():
        log.error("missing %s — run scripts/00e_prepare_csi300_universe.py first", feat_path)
        return 1

    feats = pd.read_parquet(feat_path).dropna(subset=[target_col])
    feat_cols = select_numerical_features(list(feats.columns))
    windows = _walk_forward_windows(
        feats["datetime"],
        train_months=int(roll["train_months"]),
        test_months=int(roll["test_months"]),
        step_months=int(roll["step_months"]),
    )
    if not windows:
        log.error("no rolling windows generated")
        return 1

    params = next(m["params"] for m in load_yaml("configs/model.yaml")["numerical_models"]
                  if m["name"] == "lightgbm")
    window_rows = []
    pooled_signal_parts = []
    pooled_ls_parts = []

    for i, (tr_s, tr_e, te_s, te_e) in enumerate(windows):
        train = feats[(feats["datetime"] >= tr_s) & (feats["datetime"] <= tr_e)]
        test = feats[(feats["datetime"] >= te_s) & (feats["datetime"] <= te_e)]
        if len(train) < roll["min_train_rows"] or test.empty:
            continue
        set_global_seed(1)
        p = dict(params)
        p["random_state"] = 1
        model = LightGBMModel(params=p, feature_columns=feat_cols)
        model.fit(train, train[target_col].to_numpy())
        yhat = model.predict(test)
        act = act_style_metrics(test[target_col].to_numpy(), yhat,
                                test["datetime"].to_numpy())
        trade, sig_port = _portfolio_signal_backtest(test, yhat, target_col, bt_cfg)

        pred = test[["datetime", "instrument", target_col]].copy()
        pred["y_pred"] = yhat
        dec = decile_alpha_metrics(
            pred.rename(columns={target_col: "target"}),
            target_col="target",
            pred_col="y_pred",
            n_groups=10,
            transaction_cost_bps=cost_bps,
            freq=bt_cfg["annualisation_factor"],
        )
        ls_port = _clean_returns(long_short_decile_returns(
            pred.rename(columns={target_col: "target"}),
            target_col="target",
            pred_col="y_pred",
            n_groups=10,
            transaction_cost_bps=cost_bps,
        ))

        row = {
            "window": i,
            "train_start": str(tr_s.date()),
            "train_end": str(tr_e.date()),
            "test_start": str(te_s.date()),
            "test_end": str(te_e.date()),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            **act,
            **{f"signal_{k}": v for k, v in trade.items()},
            **{f"decile_{k}": v for k, v in dec.items() if k.startswith(
                ("decile_", "ls_alpha", "n_decile"))},
        }
        window_rows.append(row)
        pooled_signal_parts.append(sig_port.rename(f"w{i}"))
        if not ls_port.empty:
            pooled_ls_parts.append(ls_port.rename(f"w{i}"))

        log.info(
            "window %d IC_cs=%.3f signal_S=%s decile_S=%s",
            i, act.get("ic_cs", 0),
            _safe(trade.get("sharpe")), _safe(dec.get("ls_alpha_sharpe")),
        )

    if not window_rows:
        log.error("all windows skipped")
        return 1

    # Chain non-overlapping test windows (chronological concat, no duplicate dates)
    sig_chain = pd.concat(pooled_signal_parts, axis=1).bfill(axis=1).iloc[:, 0]
    sig_chain = _clean_returns(sig_chain)
    ls_chain = (
        pd.concat(pooled_ls_parts, axis=1).bfill(axis=1).iloc[:, 0]
        if pooled_ls_parts else pd.Series(dtype=float)
    )
    ls_chain = _clean_returns(ls_chain)

    if "ret_1d" in feats.columns:
        bh = _clean_returns(feats.groupby("datetime")["ret_1d"].mean())
        bh = bh.reindex(sig_chain.index).dropna()
    else:
        bh = pd.Series(dtype=float)

    def _nanmean(key: str) -> float | None:
        vals = [r[key] for r in window_rows if key in r and pd.notna(r.get(key))]
        return _safe(float(np.mean(vals))) if vals else None

    summary = {
        "n_windows": len(window_rows),
        "n_symbols": int(feats["instrument"].nunique()),
        "horizon": roll["horizon"],
        "universe": "csi300_full" if uni_cfg.get("use_csi300_full") else "extended_subset",
        "date_range_start": str(feats["datetime"].min().date()),
        "date_range_end": str(feats["datetime"].max().date()),
        "model": "lightgbm_numeric_only",
        "pooled_sharpe_signal": _safe(sharpe_ratio(sig_chain)),
        "pooled_cr_signal": _safe(cumulative_return(sig_chain)),
        "pooled_mdd_signal": _safe(max_drawdown(sig_chain)),
        "pooled_sharpe_decile_ls": _safe(sharpe_ratio(ls_chain)) if len(ls_chain) > 2 else None,
        "pooled_cr_decile_ls": _safe(cumulative_return(ls_chain)) if len(ls_chain) > 0 else None,
        "pooled_mdd_decile_ls": _safe(max_drawdown(ls_chain)) if len(ls_chain) > 0 else None,
        "buy_hold_sharpe": _safe(sharpe_ratio(bh)) if len(bh) > 2 else None,
        "buy_hold_cr": _safe(cumulative_return(bh)) if len(bh) > 0 else None,
        "mean_window_ic_cs": _nanmean("ic_cs"),
        "mean_window_sharpe_signal": _nanmean("signal_sharpe"),
        "mean_window_sharpe_decile_ls": _nanmean("decile_ls_alpha_sharpe"),
        "mean_window_decile_spread": _nanmean("decile_decile_spread_mean"),
        # legacy keys for table10
        "pooled_sharpe": _safe(sharpe_ratio(sig_chain)),
        "pooled_cr": _safe(cumulative_return(sig_chain)),
        "pooled_mdd": _safe(max_drawdown(sig_chain)),
        "mean_window_sharpe": _nanmean("signal_sharpe"),
        "windows": window_rows,
    }

    ensure_dir(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    log.info(
        "rolling done: pooled signal Sharpe=%s decile L/S=%s B&H=%s → %s",
        summary["pooled_sharpe_signal"],
        summary["pooled_sharpe_decile_ls"],
        summary["buy_hold_sharpe"],
        out_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

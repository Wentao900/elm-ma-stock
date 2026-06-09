"""
scripts/07_run_backtest.py

Reads every prediction parquet under outputs/predictions/**, applies the
spec §9.3 shift-and-cost convention, and writes:
    outputs/backtest/<run>.parquet    full per-bar return frame
    outputs/metrics/<run>.json        trading metrics
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.classification_metrics import classification_metrics
from src.eval.conflict_metrics import conflict_metrics
from src.eval.prediction_metrics import prediction_metrics
from src.eval.trading_metrics import realised_strategy_returns, trading_metrics
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.07_run_backtest")


def _signal_from(pred_df: pd.DataFrame) -> pd.Series | None:
    if "position" in pred_df.columns:
        return pred_df["position"].astype(float)
    if "y_pred" in pred_df.columns:
        return pred_df["y_pred"].astype(float)
    return None


def _resolve_target_column(df: pd.DataFrame) -> str | None:
    if "target" in df.columns:
        return "target"
    for c in sorted(df.columns):
        if c.startswith("target_ret_"):
            return c
    return None


def _run_id_from_path(pred_path: Path, pred_root: Path) -> str:
    rel = pred_path.relative_to(pred_root).with_suffix("")
    return "__".join(rel.parts)


def _backtest_one(pred_path: Path, run_id: str, bt_cfg: dict, backtest_dir: Path, metrics_dir: Path) -> dict:
    df = pd.read_parquet(pred_path)
    if df.empty:
        return {}
    target_col = _resolve_target_column(df)
    if target_col is None:
        log.warning("missing target column in %s, skipping", pred_path.name)
        return {}
    if target_col != "target":
        df = df.rename(columns={target_col: "target"})
        target_col = "target"
    df = df.sort_values(["instrument", "datetime"])
    if not ({"position", "y_pred"} & set(df.columns)):
        log.warning("missing signal column (position/y_pred) in %s, skipping", pred_path.name)
        return {}
    pieces = []
    for inst, g in df.groupby("instrument"):
        sig = _signal_from(g)
        if sig is None:
            continue
        ret = realised_strategy_returns(
            signal=sig.reset_index(drop=True),
            future_return=g["target"].reset_index(drop=True).astype(float),
            shift_bars=bt_cfg["shift_bars"],
            transaction_cost_bps=bt_cfg["transaction_cost_bps"],
            position_cap=bt_cfg["position_cap"],
        )
        ret["datetime"] = g["datetime"].reset_index(drop=True)
        ret["instrument"] = inst
        pieces.append(ret)
    full = pd.concat(pieces, ignore_index=True)

    portfolio = full.groupby("datetime")["net"].mean().rename("net_return").reset_index()
    metrics = trading_metrics(
        net_returns=portfolio["net_return"],
        turnover=full["turnover"],
        cost=full["cost"],
        freq=bt_cfg["annualisation_factor"],
    )

    # prediction-quality side-metrics if we have y_pred + target
    if {"y_pred", "target"}.issubset(df.columns):
        pred_m = prediction_metrics(df["target"].to_numpy(), df["y_pred"].to_numpy(),
                                      groups=df["datetime"].to_numpy())
        metrics.update(pred_m)
        from src.eval.benchmark_eval import direction_labels_from_returns
        ytrue_bin, ypred_bin = direction_labels_from_returns(
            df["target"].to_numpy(), df["y_pred"].to_numpy(),
        )
        if len(ytrue_bin):
            metrics.update(classification_metrics(ytrue_bin, ypred_bin))
    if {"direction_pred", "direction_true"}.issubset(df.columns):
        ytrue = (df["direction_true"] == "up").astype(int).to_numpy()
        ypred = (df["direction_pred"] == "up").astype(int).to_numpy()
        metrics.update(classification_metrics(ytrue, ypred))

    if "conflict" in df.columns:
        merged = df[["datetime", "instrument", "conflict", "direction_pred",
                     "direction_true"]].merge(
            portfolio, on="datetime", how="left").rename(columns={"net_return": "net_return"})
        metrics.update(conflict_metrics(merged))

    save_parquet(full, backtest_dir / (run_id + ".parquet"))
    ensure_dir(metrics_dir / (run_id + ".json"))
    with open(metrics_dir / (run_id + ".json"), "w", encoding="utf-8") as f:
        json.dump({"run": run_id, "source_path": str(pred_path), **{k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                                                                  for k, v in metrics.items()}},
                  f, indent=2, ensure_ascii=False)
    return {"run": run_id, "source_path": str(pred_path), **metrics}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/backtest.yaml")
    ap.add_argument("--prediction_dir", default=None)
    args = ap.parse_args()
    bt_cfg = load_yaml(args.config)
    paths = bt_cfg.get("paths", {})
    pred_dir = Path(args.prediction_dir or paths.get("predictions", "outputs/predictions"))
    backtest_dir = Path(paths.get("backtest", "outputs/backtest"))
    metrics_dir = Path(paths.get("metrics", "outputs/metrics"))

    rows = []
    for pred_path in sorted(pred_dir.rglob("*.parquet")):
        if "chunks" in pred_path.parts:
            continue
        run_id = _run_id_from_path(pred_path, pred_dir)
        log.info("backtesting %s as %s", pred_path, run_id)
        m = _backtest_one(pred_path, run_id, bt_cfg, backtest_dir, metrics_dir)
        if m:
            rows.append(m)
    if rows:
        df = pd.DataFrame(rows)
        ensure_dir(metrics_dir / "backtest_summary.csv")
        df.to_csv(metrics_dir / "backtest_summary.csv", index=False)
        log.info("summary: %d runs → %s", len(df), metrics_dir / "backtest_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

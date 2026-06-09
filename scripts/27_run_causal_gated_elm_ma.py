"""Validation-fixed causal-validity gate for hybrid ELM-MA predictions."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.benchmark_eval import evaluate_prediction_frame
from src.utils import ensure_dir, load_yaml


def _date_col(df: pd.DataFrame) -> str:
    for col in ("datetime", "anchor_date", "event_available_date", "publish_date"):
        if col in df.columns:
            return col
    raise ValueError("no date column found")


def _validation_threshold(memory_bank: str, horizon: int, val_start: str, val_end: str, quantile: float) -> dict:
    df = pd.read_parquet(memory_bank)
    val_col = f"causal_validity_{int(horizon)}d"
    if val_col not in df.columns:
        raise ValueError(f"{memory_bank} lacks {val_col}")
    dc = _date_col(df)
    df[dc] = pd.to_datetime(df[dc]).dt.normalize()
    start = pd.Timestamp(val_start)
    end = pd.Timestamp(val_end)
    val = pd.to_numeric(df.loc[df[dc].between(start, end), val_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    val = val[val > 0]
    if val.empty:
        return {"threshold": float("inf"), "n_validation_positive": 0, "validation_mean_validity": 0.0}
    return {
        "threshold": float(val.quantile(float(quantile))),
        "n_validation_positive": int(len(val)),
        "validation_mean_validity": float(val.mean()),
    }


def _load_memory_validity(agent_log: str, horizon: int) -> pd.DataFrame:
    logs = pd.read_parquet(agent_log)
    logs["datetime"] = pd.to_datetime(logs["datetime"]).dt.normalize()
    mem = logs[logs.get("evidence_type", pd.Series(index=logs.index)).eq("memory") | logs.get("agent", pd.Series(index=logs.index)).eq("memory_lag")].copy()
    if mem.empty:
        return pd.DataFrame(columns=["datetime", "instrument", "causal_validity"])
    candidates = [
        "memory_causal_column_mean_validity",
        f"memory_causal_validity_{int(horizon)}d",
        "causal_validity",
    ]
    val_col = next((c for c in candidates if c in mem.columns), None)
    mem["causal_validity"] = pd.to_numeric(mem[val_col], errors="coerce").fillna(0.0) if val_col else 0.0
    keep = ["datetime", "instrument", "causal_validity"]
    for col in (
        "memory_causal_column_mean_confidence",
        "memory_causal_column_mean_balance_after",
        "memory_causal_column_mean_propensity_overlap",
    ):
        if col in mem.columns:
            keep.append(col)
    return mem[keep].drop_duplicates(["datetime", "instrument"], keep="last")


def _make_hybrid(original: pd.DataFrame, causal: pd.DataFrame, validity: pd.DataFrame, threshold: float) -> pd.DataFrame:
    left_cols = ["datetime", "instrument", "y_pred"]
    c = causal[left_cols].rename(columns={"y_pred": "y_pred_causal"})
    o = original.copy().rename(columns={"y_pred": "y_pred_original"})
    df = o.merge(c, on=["datetime", "instrument"], how="inner").merge(validity, on=["datetime", "instrument"], how="left")
    df["causal_validity"] = pd.to_numeric(df["causal_validity"], errors="coerce").fillna(0.0)
    df["causal_gate_used"] = df["causal_validity"] >= float(threshold)
    df["y_pred"] = np.where(df["causal_gate_used"], df["y_pred_causal"], df["y_pred_original"])
    df["direction_pred"] = np.where(df["y_pred"] >= 0, "up", "down")
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-prediction", default="outputs/predictions/elm_ma_h5.parquet")
    ap.add_argument("--causal-prediction", default="outputs/predictions/elm_ma_h5__local_causal_full.parquet")
    ap.add_argument("--causal-agent-log", default="outputs/agent_logs/elm_ma_h5__local_causal_full.parquet")
    ap.add_argument("--memory-bank", default="data/processed/memory_bank_causal.parquet")
    ap.add_argument("--benchmark-config", default="configs/benchmark.yaml")
    ap.add_argument("--backtest-config", default="configs/backtest.yaml")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--val-start", default=None)
    ap.add_argument("--val-end", default=None)
    ap.add_argument("--threshold-quantile", type=float, default=0.75)
    ap.add_argument("--output", default="outputs/predictions/elm_ma_h5__causal_gated_valfixed.parquet")
    ap.add_argument("--metrics-out", default="outputs/metrics/causal_gated_elm_ma_h5.json")
    args = ap.parse_args()

    bench = load_yaml(args.benchmark_config)
    bt_cfg = load_yaml(args.backtest_config)
    split = bench["split"]
    val_start = args.val_start or str(pd.Timestamp(split["train_end"]) + pd.Timedelta(days=1))
    val_end = args.val_end or split["val_end"]

    threshold_info = _validation_threshold(args.memory_bank, args.horizon, val_start, val_end, args.threshold_quantile)
    original = pd.read_parquet(args.original_prediction)
    causal = pd.read_parquet(args.causal_prediction)
    for df in (original, causal):
        df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    validity = _load_memory_validity(args.causal_agent_log, args.horizon)
    hybrid = _make_hybrid(original, causal, validity, threshold_info["threshold"])

    out = Path(args.output)
    ensure_dir(out)
    hybrid.to_parquet(out, index=False)

    price_features = None
    pf_path = Path(bench["paths"].get("price_features", ""))
    if pf_path.exists():
        price_features = pd.read_parquet(pf_path)
    metrics = evaluate_prediction_frame(
        hybrid,
        run_name="elm_ma_causal_gated_valfixed",
        horizon=args.horizon,
        split_cfg=split,
        backtest_cfg=bt_cfg,
        regime_cfg=bench.get("regime"),
        decile_cfg=bench.get("decile"),
        price_features=price_features,
        universe_config=bench["paths"].get("universe_config"),
    )
    metrics.update({
        "threshold_source": "validation_memory_bank",
        "validation_start": val_start,
        "validation_end": val_end,
        "threshold_quantile": float(args.threshold_quantile),
        "causal_validity_threshold": threshold_info["threshold"],
        "n_validation_positive": threshold_info["n_validation_positive"],
        "validation_mean_validity": threshold_info["validation_mean_validity"],
        "gate_coverage": float(hybrid["causal_gate_used"].mean()) if len(hybrid) else 0.0,
        "output_prediction": str(out),
    })
    ensure_dir(args.metrics_out)
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: metrics.get(k) for k in ("n_test", "ic", "rank_ic", "direction_acc", "mcc", "sharpe", "ls_alpha_sharpe", "gate_coverage", "causal_validity_threshold")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

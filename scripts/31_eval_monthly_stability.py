"""Monthly out-of-sample stability evaluation for selected prediction files."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.classification_metrics import classification_metrics
from src.eval.decile_metrics import decile_alpha_metrics
from src.eval.prediction_metrics import prediction_metrics
from src.utils import ensure_dir


def _target_for_mode(df: pd.DataFrame, horizon: int, mode: str) -> pd.DataFrame:
    out = df.copy()
    if mode == "abnormal":
        col = f"target_abnormal_ret_{int(horizon)}d"
        if col not in out.columns:
            raise ValueError(f"missing {col}")
        out["target"] = out[col]
    elif mode == "raw" and f"raw_target_ret_{int(horizon)}d" in out.columns:
        out["target"] = out[f"raw_target_ret_{int(horizon)}d"]
    elif mode == "raw" and f"target_ret_{int(horizon)}d" in out.columns:
        out["target"] = out[f"target_ret_{int(horizon)}d"]
    if "target" not in out.columns:
        raise ValueError("prediction frame lacks target")
    return out.dropna(subset=["target", "y_pred"])


def _load_prediction(path: str, horizon: int, mode: str, features: pd.DataFrame | None) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    if features is not None:
        feats = features.copy()
        feats["datetime"] = pd.to_datetime(feats["datetime"]).dt.normalize()
        cols = ["datetime", "instrument", f"target_ret_{horizon}d", f"target_abnormal_ret_{horizon}d"]
        cols = [c for c in cols if c in feats.columns and c not in df.columns]
        if cols:
            df = df.merge(feats[["datetime", "instrument"] + [c for c in cols if c not in ("datetime", "instrument")]], on=["datetime", "instrument"], how="left")
    return _target_for_mode(df, horizon, mode)


def _month_metrics(run: str, df: pd.DataFrame, cost_bps: float) -> list[dict]:
    rows = []
    df = df.copy()
    df["month"] = df["datetime"].dt.to_period("M").astype(str)
    for month, g in df.groupby("month", sort=True):
        if len(g) < 20 or g["datetime"].nunique() < 2:
            continue
        y = g["target"].to_numpy(dtype=float)
        pred = g["y_pred"].to_numpy(dtype=float)
        m = {"run": run, "month": month, "n": int(len(g)), "n_days": int(g["datetime"].nunique())}
        m.update(prediction_metrics(y, pred, groups=g["datetime"].to_numpy()))
        mask = np.isfinite(y) & np.isfinite(pred) & (y != 0)
        if mask.any():
            m.update(classification_metrics((y[mask] > 0).astype(int), (pred[mask] > 0).astype(int)))
        dec = decile_alpha_metrics(g, target_col="target", pred_col="y_pred", n_groups=10, transaction_cost_bps=cost_bps)
        for k in ("decile_spread_mean", "decile_spread_ir", "ls_alpha_sharpe"):
            if k in dec:
                m[k] = dec[k]
        rows.append(m)
    return rows


def _aggregate(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run, g in monthly.groupby("run", sort=False):
        row = {"run": run, "n_months": int(len(g)), "total_n": int(g["n"].sum())}
        for col in ["ic", "rank_ic", "direction_acc", "mcc", "decile_spread_mean", "ls_alpha_sharpe"]:
            if col in g.columns:
                vals = pd.to_numeric(g[col], errors="coerce").dropna()
                row[f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
                row[f"{col}_std"] = float(vals.std(ddof=0)) if len(vals) else float("nan")
                row[f"{col}_positive_rate"] = float((vals > 0).mean()) if len(vals) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--features", default="data/processed/price_features_abnormal.parquet")
    ap.add_argument("--transaction-cost-bps", type=float, default=10.0)
    ap.add_argument("--monthly-out", default="outputs/metrics/monthly_stability_h5.csv")
    ap.add_argument("--summary-out", default="outputs/metrics/monthly_stability_h5_summary.csv")
    ap.add_argument("--json-output", default="outputs/metrics/monthly_stability_h5.json")
    args = ap.parse_args()

    features = pd.read_parquet(args.features) if Path(args.features).exists() else None
    specs = [
        ("elm_ma_original_raw", "outputs/predictions/elm_ma_h5.parquet", "auto"),
        ("elm_ma_causal_gated_raw", "outputs/predictions/elm_ma_h5__causal_gated_valfixed.parquet", "auto"),
        ("xgboost_abnormal_s3_raw", "outputs/predictions/xgboost_h5_s3_abnormal.parquet", "raw"),
        ("xgboost_abnormal_s3_abnormal", "outputs/predictions/xgboost_h5_s3_abnormal.parquet", "auto"),
        ("elm_ma_original_abnormal", "outputs/predictions/elm_ma_h5.parquet", "abnormal"),
        ("elm_ma_causal_gated_abnormal", "outputs/predictions/elm_ma_h5__causal_gated_valfixed.parquet", "abnormal"),
    ]
    rows = []
    used = []
    for run, path, mode in specs:
        if not Path(path).exists():
            continue
        df = _load_prediction(path, args.horizon, mode, features)
        used.append({"run": run, "path": path, "mode": mode, "n": int(len(df))})
        rows.extend(_month_metrics(run, df, args.transaction_cost_bps))
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        raise ValueError("no monthly metrics produced")
    summary = _aggregate(monthly)
    ensure_dir(args.monthly_out)
    monthly.to_csv(args.monthly_out, index=False)
    summary.to_csv(args.summary_out, index=False)
    Path(args.json_output).write_text(json.dumps({"used": used, "summary": summary.to_dict("records")}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

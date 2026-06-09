"""Reconstruct raw-return predictions from abnormal-alpha predictions."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.eval.benchmark_eval import evaluate_prediction_frame
from src.utils import ensure_dir, load_yaml


def _prediction_paths(pattern: str, seeds: list[int], horizon: int) -> list[tuple[str, Path]]:
    paths = []
    for seed in seeds:
        p = Path(pattern.format(h=horizon, seed=seed))
        if p.exists():
            paths.append((f"s{seed}", p))
    return paths


def _reconstruct(pred: pd.DataFrame, features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    pred = pred.copy()
    pred["datetime"] = pd.to_datetime(pred["datetime"]).dt.normalize()
    features = features.copy()
    features["datetime"] = pd.to_datetime(features["datetime"]).dt.normalize()
    cf_col = f"target_counterfactual_ret_{int(horizon)}d"
    raw_col = f"target_ret_{int(horizon)}d"
    abn_col = f"target_abnormal_ret_{int(horizon)}d"
    needed = ["datetime", "instrument", cf_col, raw_col, abn_col]
    missing = [c for c in needed if c not in features.columns]
    if missing:
        raise ValueError(f"feature frame lacks {missing}")
    df = pred.merge(features[needed], on=["datetime", "instrument"], how="left")
    if "raw_target_ret_5d" in df.columns and horizon == 5:
        raw_target = "raw_target_ret_5d"
    elif f"raw_target_ret_{int(horizon)}d" in df.columns:
        raw_target = f"raw_target_ret_{int(horizon)}d"
    else:
        raw_target = raw_col
    df["y_pred_abnormal"] = pd.to_numeric(df["y_pred"], errors="coerce")
    df["y_pred_counterfactual"] = pd.to_numeric(df[cf_col], errors="coerce")
    df["y_pred_reconstructed"] = df["y_pred_counterfactual"] + df["y_pred_abnormal"]
    df["target_abnormal"] = pd.to_numeric(df.get("target", df[abn_col]), errors="coerce")
    df["target"] = pd.to_numeric(df[raw_target], errors="coerce")
    df["y_pred"] = df["y_pred_reconstructed"]
    return df.dropna(subset=["target", "y_pred"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-config", default="configs/benchmark_abnormal.yaml")
    ap.add_argument("--backtest-config", default="configs/backtest.yaml")
    ap.add_argument("--features", default="data/processed/price_features_abnormal.parquet")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--output-dir", default="outputs/predictions")
    ap.add_argument("--metrics-out", default="outputs/metrics/abnormal_reconstructed_h5.json")
    ap.add_argument("--summary-out", default="outputs/metrics/abnormal_reconstructed_h5_summary.csv")
    args = ap.parse_args()

    bench = load_yaml(args.benchmark_config)
    bt_cfg = load_yaml(args.backtest_config)
    features = pd.read_parquet(args.features)
    price_features = pd.read_parquet(bench["paths"]["price_features"]) if Path(bench["paths"]["price_features"]).exists() else None
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir / ".keep")

    rows = []
    for spec in bench.get("prediction_sets", []):
        if not str(spec.get("label", "")).endswith("abnormal"):
            continue
        model = spec.get("model", spec["label"])
        for seed_label, p in _prediction_paths(spec["pattern"], spec.get("seeds", [1]), args.horizon):
            run = f"{model}_reconstructed_{seed_label}"
            pred = pd.read_parquet(p)
            reconstructed = _reconstruct(pred, features, args.horizon)
            out_path = out_dir / f"{p.stem}_reconstructed.parquet"
            reconstructed.to_parquet(out_path, index=False)
            metrics = evaluate_prediction_frame(
                reconstructed,
                run_name=run,
                horizon=args.horizon,
                split_cfg=bench["split"],
                backtest_cfg=bt_cfg,
                regime_cfg=bench.get("regime"),
                decile_cfg=bench.get("decile"),
                price_features=price_features,
                universe_config=bench["paths"].get("universe_config"),
                target_mode="auto",
            )
            metrics.update({
                "model": model,
                "seed": int(seed_label[1:]),
                "source_prediction": str(p),
                "output_prediction": str(out_path),
                "prediction_mode": "counterfactual_plus_abnormal",
            })
            rows.append(metrics)

    if not rows:
        raise ValueError("no abnormal prediction files found")
    ensure_dir(args.metrics_out)
    Path(args.metrics_out).write_text(json.dumps({"horizon": args.horizon, "runs": rows}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    summary = pd.DataFrame(rows)
    summary.to_csv(args.summary_out, index=False)
    cols = ["run", "ic", "rank_ic", "direction_acc", "mcc", "sharpe", "ls_alpha_sharpe", "decile_spread_mean"]
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate ELM-MA variants against event-excluded abnormal targets."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.eval.benchmark_eval import evaluate_prediction_frame
from src.utils import ensure_dir, load_yaml


def _load_with_abnormal_target(prediction: str, features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    pred = pd.read_parquet(prediction)
    pred["datetime"] = pd.to_datetime(pred["datetime"]).dt.normalize()
    feats = features.copy()
    feats["datetime"] = pd.to_datetime(feats["datetime"]).dt.normalize()
    abn_col = f"target_abnormal_ret_{int(horizon)}d"
    raw_col = f"target_ret_{int(horizon)}d"
    cf_col = f"target_counterfactual_ret_{int(horizon)}d"
    keep = ["datetime", "instrument", abn_col, raw_col, cf_col]
    missing = [c for c in keep if c not in feats.columns]
    if missing:
        raise ValueError(f"feature frame lacks {missing}")
    out = pred.merge(feats[keep], on=["datetime", "instrument"], how="left")
    out["raw_target"] = out[raw_col]
    out["counterfactual_target"] = out[cf_col]
    out["target"] = out[abn_col]
    return out.dropna(subset=["target", "y_pred"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-config", default="configs/benchmark_abnormal.yaml")
    ap.add_argument("--backtest-config", default="configs/backtest.yaml")
    ap.add_argument("--features", default="data/processed/price_features_abnormal.parquet")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--output", default="outputs/metrics/elm_ma_abnormal_target_h5_summary.csv")
    ap.add_argument("--json-output", default="outputs/metrics/elm_ma_abnormal_target_h5.json")
    args = ap.parse_args()

    bench = load_yaml(args.benchmark_config)
    bt_cfg = load_yaml(args.backtest_config)
    features = pd.read_parquet(args.features)
    price_features = pd.read_parquet(bench["paths"]["price_features"]) if Path(bench["paths"]["price_features"]).exists() else None
    specs = [
        ("elm_ma_original_on_abnormal", "outputs/predictions/elm_ma_h5.parquet"),
        ("elm_ma_local_causal_on_abnormal", "outputs/predictions/elm_ma_h5__local_causal_full.parquet"),
        ("elm_ma_causal_gated_on_abnormal", "outputs/predictions/elm_ma_h5__causal_gated_valfixed.parquet"),
        ("elm_ma_causal_gated_q50_on_abnormal", "outputs/predictions/elm_ma_h5__causal_gated_q0p5.parquet"),
    ]
    rows = []
    pred_dir = Path("outputs/predictions")
    for run, path in specs:
        if not Path(path).exists():
            continue
        df = _load_with_abnormal_target(path, features, args.horizon)
        out_path = pred_dir / f"{run}.parquet"
        df.to_parquet(out_path, index=False)
        m = evaluate_prediction_frame(
            df,
            run_name=run,
            horizon=args.horizon,
            split_cfg=bench["split"],
            backtest_cfg=bt_cfg,
            regime_cfg=bench.get("regime"),
            decile_cfg=bench.get("decile"),
            price_features=price_features,
            universe_config=bench["paths"].get("universe_config"),
            target_mode="abnormal",
        )
        m.update({"model": run, "output_prediction": str(out_path), "target_view": "abnormal"})
        rows.append(m)
    if not rows:
        raise ValueError("no ELM-MA prediction files found")
    summary = pd.DataFrame(rows)
    ensure_dir(args.output)
    summary.to_csv(args.output, index=False)
    Path(args.json_output).write_text(json.dumps({"horizon": args.horizon, "runs": rows}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    cols = ["run", "ic", "rank_ic", "direction_acc", "mcc", "sharpe", "ls_alpha_sharpe", "decile_spread_mean"]
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

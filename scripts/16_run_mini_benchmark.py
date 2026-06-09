"""
scripts/16_run_mini_benchmark.py

ACT / StockMem aligned mini-benchmark on held-out test split:
  - IC_cs, ICIR, RankIC, RankICIR  (ACT)
  - direction_acc, MCC             (StockMem)
  - Sharpe, CR, MDD                (trading)
  - bull / sideways / bear splits    (FINSABER-inspired)

Writes:
  outputs/metrics/mini_benchmark.json
  outputs/metrics/mini_benchmark_summary.csv
  outputs/metrics/mini_benchmark_regime.csv
  outputs/metrics/mini_benchmark_ablation.csv
  outputs/tables/table9_mini_benchmark.*
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.eval.benchmark_eval import aggregate_seed_metrics, evaluate_prediction_frame
from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.16_run_mini_benchmark")


def _discover_predictions(bench_cfg: dict, horizon: int) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for spec in bench_cfg.get("prediction_sets", []):
        seeds = spec.get("seeds", [1])
        pattern = spec["pattern"]
        if "{variant}" in pattern:
            for variant in bench_cfg.get("ablation", {}).get("variants", []):
                path = Path(pattern.format(variant=variant, h=horizon))
                if path.exists():
                    found.append((variant, path))
            continue
        for seed in seeds:
            path = Path(pattern.format(h=horizon, seed=seed))
            if path.exists():
                label = f"{spec.get('model', spec['label'])}_s{seed}" if len(seeds) > 1 else spec.get("model", spec["label"])
                if spec["label"] == "elm_ma":
                    label = "elm_ma"
                found.append((label, path))
    return found


def _reference_rows(bench_cfg: dict) -> pd.DataFrame:
    refs = bench_cfg.get("published_refs", {})
    rows = []
    for name, d in refs.items():
        row = {"run": f"ref_{name}", "model": "published", **d}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--backtest_config", default="configs/backtest.yaml")
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--target-mode", choices=["auto", "raw", "abnormal"], default="auto")
    args = ap.parse_args()

    bench = load_yaml(args.config)
    bt_cfg = load_yaml(args.backtest_config)
    horizon = args.horizon or bench["protocol"]["primary_horizon"]
    split_cfg = bench["split"]
    paths = bench["paths"]

    price_features = None
    pf_path = Path(paths["price_features"])
    if pf_path.exists():
        price_features = pd.read_parquet(pf_path)

    all_metrics = []
    for run_name, pred_path in _discover_predictions(bench, horizon):
        log.info("evaluating %s ← %s", run_name, pred_path)
        pred_df = pd.read_parquet(pred_path)
        m = evaluate_prediction_frame(
            pred_df,
            run_name=run_name,
            horizon=horizon,
            split_cfg=split_cfg,
            backtest_cfg=bt_cfg,
            regime_cfg=bench.get("regime"),
            decile_cfg=bench.get("decile"),
            price_features=price_features,
            universe_config=paths.get("universe_config"),
            target_mode=args.target_mode,
        )
        if "seed" not in m:
            if "_s" in run_name and run_name.split("_s")[-1].isdigit():
                m["seed"] = int(run_name.split("_s")[-1])
            else:
                m["seed"] = 1
        m["model"] = run_name.split("_s")[0] if run_name.startswith("lightgbm") else run_name
        all_metrics.append(m)

    if not all_metrics:
        log.error("no prediction files found for horizon=%d", horizon)
        return 1

    out_json = Path(paths["metrics_out"])
    ensure_dir(out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"horizon": horizon, "protocol": bench["protocol"], "runs": all_metrics},
                  f, indent=2, ensure_ascii=False, default=str)

    summary = pd.DataFrame(all_metrics)
    summary.to_csv(paths["summary_csv"], index=False)
    log.info("wrote %s (%d runs)", paths["summary_csv"], len(summary))

    agg = aggregate_seed_metrics(all_metrics)
    if not agg.empty:
        agg.to_csv(str(Path(paths["summary_csv"]).with_name("mini_benchmark_agg.csv")), index=False)

    # Regime sub-table
    regime_cols = [c for c in summary.columns if c.startswith("regime_")]
    if regime_cols:
        regime_df = summary[["run", "model"] + regime_cols]
        regime_df.to_csv(paths["regime_csv"], index=False)

    # Ablation sub-table
    ab_variants = set(bench.get("ablation", {}).get("variants", []))
    ab_df = summary[summary["run"].isin(ab_variants)].copy()
    if not ab_df.empty:
        ab_df.to_csv(paths["ablation_csv"], index=False)

    # Table 9 for paper
    table_dir = Path("outputs/tables")
    ensure_dir(table_dir / ".keep")
    cols = [
        "run", "model", "n_test", "ic_cs", "icir", "rank_ic", "rank_icir",
        "direction_acc", "mcc", "decile_spread_mean", "decile_spread_ir",
        "decile_monotonicity", "ls_alpha_sharpe", "ls_alpha_cr", "excess_alpha_sharpe",
        "sharpe", "cr", "mdd",
        "regime_bull_sharpe", "regime_bear_sharpe", "regime_sideways_sharpe",
    ]
    t9 = summary[[c for c in cols if c in summary.columns]]
    refs = _reference_rows(bench)
    if not refs.empty:
        t9 = pd.concat([t9, refs[[c for c in cols if c in refs.columns]]], ignore_index=True)
    t9.to_csv(table_dir / "table9_mini_benchmark.csv", index=False)
    with open(table_dir / "table9_mini_benchmark.md", "w", encoding="utf-8") as f:
        f.write(t9.to_markdown(index=False) if hasattr(t9, "to_markdown") else t9.to_string())
    decile_cols = [c for c in summary.columns if c.startswith(("decile_", "ls_alpha", "excess_alpha"))]
    if decile_cols:
        summary[["run", "model"] + decile_cols].to_csv(paths["decile_csv"], index=False)
    log.info("wrote table9_mini_benchmark (%d rows)", len(t9))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

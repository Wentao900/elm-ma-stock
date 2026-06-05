"""
scripts/14_run_portfolio_backtest.py  (V3, spec §16.3)

Portfolio backtest: long-only or long-short, with sector exposure caps and
per-sector metrics. Consumes any prediction parquet produced earlier in the
pipeline.

Outputs:
    outputs/backtest/portfolio/<run>__<mode>.parquet
    outputs/metrics/portfolio_<run>__<mode>.json
    outputs/metrics/portfolio_<run>__<mode>__sectors.csv
    outputs/metrics/portfolio_<run>__<mode>__exposure.csv
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.universe import load_universe, sector_caps, sector_map
from src.eval.portfolio_backtest import PortfolioConfig, portfolio_backtest, portfolio_metrics
from src.eval.sector_metrics import (
    per_sector_backtest_metrics, sector_exposure_summary,
)
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.14_run_portfolio_backtest")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/backtest.yaml")
    ap.add_argument("--universe", default="configs/universe.yaml")
    ap.add_argument("--prediction", required=True,
                    help="path to a prediction parquet (must contain target column)")
    ap.add_argument("--mode", default="long_short", choices=["long_only", "long_short"])
    ap.add_argument("--name", default=None,
                    help="run name (default: prediction-file stem)")
    args = ap.parse_args()

    bt_cfg = load_yaml(args.config)
    pred_df = pd.read_parquet(args.prediction)
    run_name = args.name or Path(args.prediction).stem

    universe = load_universe(args.universe)
    sec_map  = sector_map(universe)
    caps     = sector_caps(args.universe)
    log.info("portfolio universe: %d symbols across %d sectors",
             len(universe), len(set(sec_map.values())))

    cfg = PortfolioConfig(
        shift_bars=bt_cfg["shift_bars"],
        transaction_cost_bps=bt_cfg["transaction_cost_bps"],
        position_cap=bt_cfg["position_cap"],
        annualisation_factor=bt_cfg["annualisation_factor"],
        mode=args.mode,
        sector_exposure_caps={k: v for k, v in caps.items() if k != "default"},
        default_sector_cap=float(caps.get("default", 1.0)),
    )

    full = portfolio_backtest(pred_df, cfg, sector_map=sec_map)
    out_pq = Path("outputs/backtest/portfolio") / f"{run_name}__{args.mode}.parquet"
    save_parquet(full, out_pq)

    metrics = portfolio_metrics(full, cfg)
    log.info("portfolio CR=%.4f Sharpe=%.3f MDD=%.4f turnover=%.4f",
             metrics.get("cr", 0.0), metrics.get("sharpe", 0.0),
             metrics.get("mdd", 0.0), metrics.get("turnover", 0.0))

    out_m = Path("outputs/metrics") / f"portfolio_{run_name}__{args.mode}.json"
    ensure_dir(out_m)
    with open(out_m, "w", encoding="utf-8") as f:
        json.dump({"run": run_name, "mode": args.mode, **metrics}, f,
                  ensure_ascii=False, indent=2, default=float)

    per_sec = per_sector_backtest_metrics(full, sec_map)
    per_sec.to_csv(out_m.with_suffix("").as_posix() + "__sectors.csv", index=False)
    exposure = sector_exposure_summary(full, sec_map)
    exposure.to_csv(out_m.with_suffix("").as_posix() + "__exposure.csv", index=False)
    log.info("wrote per-sector and exposure CSVs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

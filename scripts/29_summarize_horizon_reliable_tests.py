"""
scripts/29_summarize_horizon_reliable_tests.py

Summarize reliable rank-overlay RankIC and alpha Newey-West tests across horizons.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, get_logger

log = get_logger("scripts.29_summarize_horizon_reliable_tests")


def _read_metric(path: Path, value_col: str, t_col: str = "newey_west_t") -> pd.DataFrame:
    if not path.exists():
        log.warning("missing metric: %s", path)
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df[["horizon", "bucket", "n", "n_days", value_col, t_col, "p_value", "win_rate"]].copy()


def build_summary(horizons: list[int], tag_template: str, out_name: str) -> pd.DataFrame:
    rows = []
    for horizon in horizons:
        tag = tag_template.format(h=horizon)
        rank_path = Path("outputs/metrics") / f"time_series_rank_ic_newey_west_h{horizon}_{tag}.csv"
        alpha_path = Path("outputs/metrics") / f"time_series_alpha_newey_west_h{horizon}_{tag}.csv"
        rank = _read_metric(rank_path, "mean_daily_rank_ic_improvement")
        alpha = _read_metric(alpha_path, "mean_daily_ls_alpha_improvement")
        if rank.empty and alpha.empty:
            continue
        merged = rank.rename(columns={
            "mean_daily_rank_ic_improvement": "rank_ic_improvement",
            "newey_west_t": "rank_ic_nw_t",
            "p_value": "rank_ic_p_value",
            "win_rate": "rank_ic_win_rate",
        })
        merged = merged.merge(
            alpha.rename(columns={
                "mean_daily_ls_alpha_improvement": "ls_alpha_improvement",
                "newey_west_t": "ls_alpha_nw_t",
                "p_value": "ls_alpha_p_value",
                "win_rate": "ls_alpha_win_rate",
            })[["horizon", "bucket", "ls_alpha_improvement", "ls_alpha_nw_t", "ls_alpha_p_value", "ls_alpha_win_rate"]],
            on=["horizon", "bucket"], how="outer",
        )
        merged.insert(0, "experiment", out_name)
        rows.append(merged)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="3,5,10")
    ap.add_argument("--tag-template", default="reliable_lightgbm_h{h}")
    ap.add_argument("--name", default="reliable_lightgbm")
    ap.add_argument("--output", default="outputs/metrics/horizon_reliable_lightgbm_summary.csv")
    args = ap.parse_args()

    horizons = [int(v.strip()) for v in args.horizons.split(",") if v.strip()]
    summary = build_summary(horizons, args.tag_template, args.name)
    out = Path(args.output)
    ensure_dir(out)
    summary.to_csv(out, index=False)
    log.info("wrote %s (%d rows)", out, len(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

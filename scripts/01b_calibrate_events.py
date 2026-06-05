"""scripts/01b_calibrate_events.py — post-process LLM events for cninfo announcements."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.llm.announcement_calibrator import calibrate_event_table
from src.utils import get_logger, save_parquet

log = get_logger("scripts.01b_calibrate_events")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  default="data/processed/event_table_llm.parquet")
    ap.add_argument("--output", default="data/processed/event_table_llm.parquet")
    ap.add_argument("--backup", default="data/processed/event_table_llm_raw.parquet")
    ap.add_argument("--news", default="data/raw/news/news_raw.parquet",
                    help="raw news parquet for calibrator context")
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    news_path = Path(args.news)
    news_raw = pd.read_parquet(news_path) if news_path.exists() else None
    log.info("loaded %d events; other=%.1f%% conf_mean=%.3f",
             len(df),
             100 * (df["event_type"] == "other").mean(),
             df["confidence"].mean())

    if Path(args.backup).exists() is False or args.input != args.output:
        save_parquet(df, args.backup)
        log.info("backup → %s", args.backup)

    out = calibrate_event_table(df, news_raw=news_raw)
    if "title" in out.columns:
        out = out.drop(columns=["title"])
    stats = out.attrs.get("calibrator_stats", {})
    save_parquet(out, args.output)
    log.info("calibrated → %s  fixed_type=%d  boosted_scores=%d",
             args.output, stats.get("n_fixed_type", 0), stats.get("n_boosted", 0))
    log.info("after: other=%.1f%% conf_mean=%.3f",
             100 * (out["event_type"] == "other").mean(), out["confidence"].mean())

    meta = Path("outputs/metrics") / "event_calibration.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    with open(meta, "w", encoding="utf-8") as f:
        json.dump({
            "n_input": len(df),
            "other_pct_before": float((df["event_type"] == "other").mean()),
            "other_pct_after": float((out["event_type"] == "other").mean()),
            "conf_mean_before": float(df["confidence"].mean()),
            "conf_mean_after": float(out["confidence"].mean()),
            **stats,
        }, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

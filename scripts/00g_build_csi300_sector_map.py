"""
scripts/00g_build_csi300_sector_map.py

Build a reproducible CSI300 symbol -> sector map from AkShare SW first-level
industry constituents, with a cached raw snapshot for offline reproduction.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

from src.data.sector_mapping import build_sector_map, save_sector_map
from src.utils import get_logger

log = get_logger("scripts.00g_build_csi300_sector_map")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-config", default="configs/data_csi300.yaml")
    ap.add_argument("--output", default="data/processed/csi300_sector_map.csv")
    ap.add_argument("--coverage-output", default="outputs/metrics/csi300_sector_coverage.json")
    ap.add_argument("--raw-cache", default="data/raw/index/akshare_sw_sector_snapshot.parquet")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--min-coverage", type=float, default=0.95)
    ap.add_argument("--overrides", default=None)
    args = ap.parse_args()

    sector_map, coverage = build_sector_map(
        data_config=args.data_config,
        raw_cache=args.raw_cache,
        refresh=args.refresh,
        offline=args.offline,
        overrides=args.overrides,
    )
    save_sector_map(sector_map, args.output, coverage, args.coverage_output)
    log.info(
        "sector coverage: mapped=%d total=%d coverage=%.2f%% unknown=%d",
        coverage["mapped_symbols"], coverage["total_symbols"],
        coverage["symbol_coverage"] * 100.0, coverage["unknown_symbols"],
    )
    if coverage["symbol_coverage"] < args.min_coverage:
        log.error("coverage %.2f%% < required %.2f%%", coverage["symbol_coverage"] * 100.0, args.min_coverage * 100.0)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

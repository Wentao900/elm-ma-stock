"""
scripts/00d_prepare_extended_universe.py

Fetch extended CSI300 subset prices for FINSABER-style rolling numeric benchmark.
Does NOT re-run LLM pipeline — LightGBM-only walk-forward on more symbols.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from src.data.build_price_features import build_price_features
from src.data.build_targets import build_targets
from src.data.fetch_prices import fetch_prices
from src.data.universe import load_universe
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.00d_prepare_extended_universe")


def _all_symbols(bench_uni: dict, data_cfg: dict) -> list[str]:
    syms = set(bench_uni.get("extra_symbols", []))
    if bench_uni.get("include_core", True):
        uni_path = data_cfg.get("universe_config")
        if uni_path and Path(uni_path).exists():
            syms.update(r.symbol for r in load_universe(uni_path))
        syms.update(data_cfg.get("universe", []))
    return sorted(syms)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_universe", default="configs/benchmark_universe.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    args = ap.parse_args()

    bench_uni = load_yaml(args.benchmark_universe)
    data_cfg = load_yaml(args.data_config)
    symbols = _all_symbols(bench_uni, data_cfg)
    log.info("extended universe: %d symbols", len(symbols))

    prices_dir = Path(bench_uni["paths"]["prices_dir"])
    prices_file = prices_dir / "prices_extended.parquet"
    dr = bench_uni.get("date_range", data_cfg["date_range"])

    if prices_file.exists():
        prices = pd.read_parquet(prices_file)
        log.info("loaded cached extended prices: %d rows", len(prices))
    else:
        prices = fetch_prices(symbols, start=dr["start"], end=dr["end"])
        ensure_dir(prices_file)
        prices.to_parquet(prices_file, index=False)
        log.info("fetched extended prices: %d rows", len(prices))

    feats = build_price_features(
        prices,
        return_windows=data_cfg["feature"]["return_windows"],
        ma_windows=data_cfg["feature"]["ma_windows"],
        vol_windows=data_cfg["feature"]["vol_windows"],
        rsi_window=data_cfg["feature"]["rsi_window"],
    )
    feats = build_targets(feats, horizons=data_cfg["target_horizons"])
    out = Path(bench_uni["paths"]["processed"])
    save_parquet(feats, out)
    log.info("wrote %s: %d rows, %d instruments", out, len(feats), feats["instrument"].nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

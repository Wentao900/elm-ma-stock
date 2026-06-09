"""
scripts/00e_prepare_csi300_universe.py

Build CSI300 point-in-time universe (2015+, incl. historical/delisted members)
and price_features_csi300.parquet for FINSABER-style rolling benchmark.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from src.data.build_price_features import build_price_features
from src.data.build_targets import build_targets
from src.data.csi300_universe import (
    filter_active_membership,
    load_csi300_history,
    normalize_a_share_symbol,
    symbols_in_period,
)
from src.data.fetch_prices import fetch_prices
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.00e_prepare_csi300_universe")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmark_universe.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--max_symbols", type=int, default=0,
                    help="0 = all symbols in period")
    ap.add_argument("--force_fetch", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)
    dr = cfg.get("date_range", {"start": "2015-01-01", "end": "2024-12-31"})

    history = load_csi300_history(
        cache_path=Path(cfg["paths"].get("csi300_history_cache", "data/raw/index/csi300_history.csv")),
    )
    symbols = symbols_in_period(history, dr["start"], dr["end"])
    log.info("CSI300 symbols active in %s–%s: %d", dr["start"], dr["end"], len(symbols))

    if args.max_symbols > 0:
        symbols = symbols[: args.max_symbols]
        log.info("truncated to max_symbols=%d", args.max_symbols)

    meta_path = Path(cfg["paths"].get("csi300_symbols", "data/raw/index/csi300_symbols_2015.json"))
    ensure_dir(meta_path)
    meta_path.write_text(
        pd.Series(symbols).to_json(orient="values", force_ascii=False),
        encoding="utf-8",
    )

    prices_dir = Path(cfg["paths"]["prices_dir"])
    prices_file = prices_dir / "prices_csi300.parquet"

    if prices_file.exists() and not args.force_fetch:
        prices = pd.read_parquet(prices_file)
        have = set(prices["instrument"].astype(str).unique())
        missing = [s for s in symbols if s not in have]
        log.info("cached prices: %d symbols, missing %d", len(have), len(missing))
        if missing:
            extra = fetch_prices(missing, start=dr["start"], end=dr["end"],
                                 max_workers=args.workers)
            prices = pd.concat([prices, extra], ignore_index=True)
            prices = prices.drop_duplicates(["instrument", "datetime"])
            prices.to_parquet(prices_file, index=False)
    else:
        prices = fetch_prices(symbols, start=dr["start"], end=dr["end"],
                              max_workers=args.workers)
        ensure_dir(prices_file)
        prices.to_parquet(prices_file, index=False)

    prices["instrument"] = prices["instrument"].map(normalize_a_share_symbol)
    n_inst = prices["instrument"].nunique()
    log.info("price rows=%d instruments=%d", len(prices), n_inst)

    feats = build_price_features(
        prices,
        return_windows=data_cfg["feature"]["return_windows"],
        ma_windows=data_cfg["feature"]["ma_windows"],
        vol_windows=data_cfg["feature"]["vol_windows"],
        rsi_window=data_cfg["feature"]["rsi_window"],
    )
    feats = build_targets(feats, horizons=data_cfg["target_horizons"])
    feats = filter_active_membership(feats, history)
    out = Path(cfg["paths"]["processed_csi300"])
    save_parquet(feats, out)
    log.info("wrote %s (%d rows × %d inst)", out, len(feats), feats["instrument"].nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

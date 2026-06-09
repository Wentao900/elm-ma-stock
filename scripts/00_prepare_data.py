"""
scripts/00_prepare_data.py

Step 1 of the ELM-MA pipeline (spec §4.2):
- fetch prices via akshare (or read existing parquet files)
- build backward-looking price features
- build target columns (future returns at multiple horizons)
- (optionally) load a user-provided news parquet and copy it to processed/
- emit aligned_samples.parquet (price features + targets; events joined later)
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from src.data.build_price_features import build_price_features
from src.data.build_targets import build_targets
from src.data.csi300_universe import filter_active_membership, load_csi300_history, symbols_in_period
from src.data.fetch_prices import fetch_prices
from src.data.split_dataset import dump_split_meta, time_based_split
from src.data.universe import load_universe
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.00_prepare_data")


def _resolve_universe(cfg: dict) -> list[str]:
    """Prefer explicit universe configs; fall back to the V1 inline list."""
    uni_cfg = cfg.get("universe", {})
    if isinstance(uni_cfg, dict) and uni_cfg.get("mode") == "csi300":
        history = load_csi300_history(
            cache_path=Path(uni_cfg.get("history_cache", "data/raw/index/csi300_history.csv")),
        )
        start = uni_cfg.get("membership_start", cfg["date_range"]["start"])
        end = uni_cfg.get("membership_end", cfg["date_range"]["end"])
        symbols = symbols_in_period(history, start, end)
        log.info("loaded %d CSI300 symbols for %s–%s", len(symbols), start, end)
        return symbols
    uni_path = cfg.get("universe_config")
    if uni_path and Path(uni_path).exists():
        rows = load_universe(uni_path)
        log.info("loaded %d symbols from sector universe %s", len(rows), uni_path)
        return [r.symbol for r in rows]
    symbols = list(cfg.get("universe", [])) if isinstance(cfg.get("universe", []), list) else []
    log.info("using inline universe (%d symbols) from data.yaml", len(symbols))
    return symbols


def _load_or_fetch_prices(cfg: dict, symbols: list[str]) -> pd.DataFrame:
    prices_dir = Path(cfg["paths"]["prices_dir"])
    prices_file = prices_dir / "prices_all.parquet"
    if prices_file.exists():
        log.info("loading cached prices from %s", prices_file)
        return pd.read_parquet(prices_file)
    log.info("fetching prices via akshare for %d symbols", len(symbols))
    df = fetch_prices(symbols=symbols,
                      start=cfg["date_range"]["start"],
                      end=cfg["date_range"]["end"])
    ensure_dir(prices_file)
    df.to_parquet(prices_file, index=False)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    symbols = _resolve_universe(cfg)
    prices = _load_or_fetch_prices(cfg, symbols)

    feats = build_price_features(
        prices,
        return_windows=cfg["feature"]["return_windows"],
        ma_windows=cfg["feature"]["ma_windows"],
        vol_windows=cfg["feature"]["vol_windows"],
        rsi_window=cfg["feature"]["rsi_window"],
    )
    feats = build_targets(feats, horizons=cfg["target_horizons"])
    uni_cfg = cfg.get("universe", {})
    if isinstance(uni_cfg, dict) and uni_cfg.get("mode") == "csi300":
        history = load_csi300_history(
            cache_path=Path(uni_cfg.get("history_cache", "data/raw/index/csi300_history.csv")),
        )
        feats = filter_active_membership(feats, history)

    out_dir = Path(cfg["paths"]["processed_dir"])
    price_features_path = Path(cfg["paths"].get("price_features", out_dir / "price_features.parquet"))
    save_parquet(feats, price_features_path)
    log.info("%s: %d rows × %d cols", price_features_path, len(feats), feats.shape[1])

    split = time_based_split(
        feats,
        train_end=cfg["train_val_test_split"]["train_end"],
        val_end=cfg["train_val_test_split"]["val_end"],
        test_end=cfg["train_val_test_split"]["test_end"],
    )
    dump_split_meta(split, out_dir / "train_val_test_split.json")
    log.info("split: train=%d val=%d test=%d", len(split.train), len(split.val), len(split.test))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

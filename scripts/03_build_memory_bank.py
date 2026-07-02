"""
scripts/03_build_memory_bank.py

Build the memory bank used by the Memory-Lag Agent (spec §6.2.4).
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from src.memory import build_memory_bank
from src.utils import get_logger, load_yaml, save_parquet

log = get_logger("scripts.03_build_memory_bank")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)
    events_path = Path(cfg["paths"]["event_table"])
    if not events_path.exists():
        log.error("event table missing: %s — run 01_llm_structure_events.py first.", events_path)
        return 2
    events = pd.read_parquet(events_path)

    pf = data_cfg["paths"].get("price_features")
    feats_path = Path(pf) if pf else Path(data_cfg["paths"]["processed_dir"]) / "price_features.parquet"
    feats = pd.read_parquet(feats_path)

    sector_map = {}
    if "sector" in feats.columns:
        tmp = feats[["instrument", "sector"]].dropna().drop_duplicates("instrument", keep="last")
        sector_map = dict(zip(tmp["instrument"].astype(str), tmp["sector"].astype(str)))
    regime_by_date = {}
    if "market_regime" in feats.columns:
        tmp = feats[["datetime", "market_regime"]].dropna().drop_duplicates("datetime", keep="last")
        regime_by_date = {pd.Timestamp(d).normalize(): str(r) for d, r in zip(tmp["datetime"], tmp["market_regime"])}

    bank = build_memory_bank(
        events=events,
        price_features_with_targets=feats,
        horizons=cfg["memory_bank"]["horizons"],
        min_history_days=cfg["memory_bank"]["min_history_days"],
        sector_map=sector_map,
        regime_by_date=regime_by_date,
    )
    save_parquet(bank, cfg["paths"]["memory_bank"])
    log.info("memory bank: %d rows → %s", len(bank), cfg["paths"]["memory_bank"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

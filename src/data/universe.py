"""
Module: src/data/universe.py  (V3, spec §16.3)

Loads a sector-grouped universe from `configs/universe.yaml` and exposes
two helpers:
    - `load_universe(cfg)` → list of (symbol, name, sector) tuples
    - `sector_of(symbol)`  → str ("unknown" if not mapped)

The mapping is used by:
    - `scripts/00_prepare_data.py`        (picks the symbols to fetch)
    - `src/eval/sector_metrics.py`        (per-sector backtest metrics)
    - `src/eval/portfolio_backtest.py`    (sector exposure caps)

Reference: none — sector classification is a manual curation following the
公开 申万一级行业 standard (no third-party library involved).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .csi300_universe import normalize_a_share_symbol
from ..utils.io import load_yaml


@dataclass(frozen=True)
class UniverseRow:
    symbol: str
    name: str
    sector: str


def load_universe(config_or_path: Any) -> List[UniverseRow]:
    """Accept either a parsed config dict or a path to the YAML."""
    if isinstance(config_or_path, (str, Path)):
        cfg = load_yaml(config_or_path)
    else:
        cfg = dict(config_or_path)
    if cfg.get("sector_map_file"):
        df = pd.read_csv(cfg["sector_map_file"])
        active_cfg = cfg.get("active_sectors") or []
        active = set(active_cfg)
        rows = []
        for _, entry in df.iterrows():
            sector = str(entry.get("sector", "unknown") or "unknown")
            if active and sector not in active:
                continue
            rows.append(UniverseRow(
                symbol=normalize_a_share_symbol(str(entry["symbol"])),
                name=str(entry.get("name", entry["symbol"])),
                sector=sector,
            ))
        seen, deduped = set(), []
        for r in rows:
            if r.symbol in seen:
                continue
            seen.add(r.symbol)
            deduped.append(r)
        return deduped

    sectors_cfg: Dict[str, list] = cfg.get("sectors", {})
    active: List[str] = list(cfg.get("active_sectors", list(sectors_cfg.keys())))
    rows: List[UniverseRow] = []
    for sec in active:
        for entry in sectors_cfg.get(sec, []):
            rows.append(UniverseRow(
                symbol=str(entry["symbol"]),
                name=str(entry.get("name", entry["symbol"])),
                sector=sec,
            ))
    seen, deduped = set(), []
    for r in rows:
        if r.symbol in seen:
            continue
        seen.add(r.symbol)
        deduped.append(r)
    return deduped


def sector_map(universe: List[UniverseRow]) -> Dict[str, str]:
    return {r.symbol: r.sector for r in universe}


def name_map(universe: List[UniverseRow]) -> Dict[str, str]:
    return {r.symbol: r.name for r in universe}


def sector_caps(config_or_path: Any) -> Dict[str, float]:
    if isinstance(config_or_path, (str, Path)):
        cfg = load_yaml(config_or_path)
    else:
        cfg = dict(config_or_path)
    caps = dict(cfg.get("sector_exposure_caps", {}))
    caps.setdefault("default", 1.0)
    return caps


def get_cap(caps: Dict[str, float], sector: str) -> float:
    return float(caps.get(sector, caps.get("default", 1.0)))

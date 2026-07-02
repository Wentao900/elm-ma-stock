"""Point-in-time A-share index membership utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .csi300_universe import normalize_a_share_symbol
from ..utils.logger import get_logger

logger = get_logger("elm_ma.data.index_universe")

DEFAULT_HISTORY_URLS = {
    "csi300": "https://raw.githubusercontent.com/unliftedq/index-constitution/main/history/csi300.csv",
    "csi500": "https://raw.githubusercontent.com/unliftedq/index-constitution/main/history/csi500.csv",
    "csi1000": "https://raw.githubusercontent.com/unliftedq/index-constitution/main/history/csi1000.csv",
}


def load_index_history(index: str, cache_path: str | Path | None = None, url: Optional[str] = None) -> pd.DataFrame:
    index = str(index).lower()
    cache = Path(cache_path) if cache_path is not None else Path(f"data/raw/index/{index}_history.csv")
    source = url or DEFAULT_HISTORY_URLS.get(index)
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        if source is None:
            raise ValueError(f"no default history URL for index={index}; pass url or create {cache}")
        logger.info("downloading %s history from %s", index, source)
        df = pd.read_csv(source)
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    df = df.rename(columns={"opt-in": "opt_in", "opt-out": "opt_out"})
    required = {"symbol", "opt_in", "opt_out"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{cache} missing columns: {sorted(missing)}")
    df["symbol"] = df["symbol"].map(normalize_a_share_symbol)
    df["opt_in"] = pd.to_datetime(df["opt_in"])
    df["opt_out"] = pd.to_datetime(df["opt_out"])
    return df


def symbols_in_period(history: pd.DataFrame, start: str, end: str, *, min_overlap_days: int = 1) -> list[str]:
    t0 = pd.Timestamp(start)
    t1 = pd.Timestamp(end)
    active = []
    for _, row in history.iterrows():
        opt_in = row["opt_in"]
        opt_out = row["opt_out"] if pd.notna(row["opt_out"]) else t1
        if opt_in <= t1 and opt_out >= t0:
            overlap = min(opt_out, t1) - max(opt_in, t0)
            if overlap.days >= min_overlap_days - 1:
                active.append(row["symbol"])
    return sorted(set(active))


def members_on(history: pd.DataFrame, date: str) -> list[str]:
    dt = pd.Timestamp(date)
    mask = (history["opt_in"] <= dt) & (history["opt_out"].isna() | (history["opt_out"] >= dt))
    return sorted(history.loc[mask, "symbol"].unique().tolist())

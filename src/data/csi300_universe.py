"""
Module: src/data/csi300_universe.py

Point-in-time CSI300 membership (incl. historical / delisted names).

Data source: index-constitution history CSV (MIT-compatible metadata only;
we download the public CSV at runtime and cache locally).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from ..utils.logger import get_logger

logger = get_logger("elm_ma.data.csi300_universe")

DEFAULT_HISTORY_URL = (
    "https://raw.githubusercontent.com/unliftedq/index-constitution/"
    "main/history/csi300.csv"
)


def normalize_a_share_symbol(symbol: str) -> str:
    s = str(symbol).strip().upper()
    if len(s) > 6:
        s = s[-6:]
    return s.zfill(6)


def load_csi300_history(cache_path: Optional[Path] = None,
                        url: str = DEFAULT_HISTORY_URL) -> pd.DataFrame:
    cache_path = cache_path or Path("data/raw/index/csi300_history.csv")
    if cache_path.exists():
        df = pd.read_csv(cache_path)
    else:
        logger.info("downloading CSI300 history from %s", url)
        df = pd.read_csv(url)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
    df = df.rename(columns={
        "symbol": "symbol",
        "name": "name",
        "opt-in": "opt_in",
        "opt-out": "opt_out",
    })
    df["symbol"] = df["symbol"].map(normalize_a_share_symbol)
    df["opt_in"] = pd.to_datetime(df["opt_in"])
    df["opt_out"] = pd.to_datetime(df["opt_out"])
    return df


def symbols_in_period(
    history: pd.DataFrame,
    start: str,
    end: str,
    *,
    min_overlap_days: int = 1,
) -> List[str]:
    """All symbols that were CSI300 members at any time in [start, end]."""
    t0 = pd.Timestamp(start)
    t1 = pd.Timestamp(end)
    active = []
    for _, row in history.iterrows():
        oi = row["opt_in"]
        oo = row["opt_out"] if pd.notna(row["opt_out"]) else t1
        if oi <= t1 and oo >= t0:
            overlap = min(oo, t1) - max(oi, t0)
            if overlap.days >= min_overlap_days - 1:
                active.append(row["symbol"])
    return sorted(set(active))


def members_on(history: pd.DataFrame, date: str) -> List[str]:
    dt = pd.Timestamp(date)
    mask = (history["opt_in"] <= dt) & (
        history["opt_out"].isna() | (history["opt_out"] >= dt)
    )
    return sorted(history.loc[mask, "symbol"].unique().tolist())


def delisted_symbols(history: pd.DataFrame, as_of: str) -> List[str]:
    """Symbols with opt-out before as_of (removed from index or stopped trading)."""
    dt = pd.Timestamp(as_of)
    removed = history[history["opt_out"].notna() & (history["opt_out"] <= dt)]
    return sorted(removed["symbol"].unique().tolist())


def fetch_delisted_from_akshare() -> List[str]:
    """Supplement with exchange delisting tables via akshare."""
    try:
        import akshare as ak  # type: ignore
    except ImportError:
        return []
    codes: set[str] = set()
    for fn in ("stock_info_sh_delist", "stock_info_sz_delist"):
        try:
            df = getattr(ak, fn)()
            col = df.columns[0]
            codes.update(normalize_a_share_symbol(x) for x in df[col])
        except Exception as exc:
            logger.warning("%s failed: %s", fn, exc)
    return sorted(codes)

"""Event dataset utilities for leakage-safe event windows."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def add_available_trade_date(
    events: pd.DataFrame,
    trading_days: pd.Series | np.ndarray | list,
    *,
    market_close_hour: int = 15,
) -> pd.DataFrame:
    out = events.copy()
    out["publish_time"] = pd.to_datetime(out["publish_time"], errors="coerce")
    out = out.dropna(subset=["publish_time"])
    days = pd.DatetimeIndex(pd.to_datetime(pd.Series(trading_days)).dt.normalize().dropna().unique()).sort_values()
    if len(days) == 0:
        out["available_trade_date"] = out["publish_time"].dt.normalize()
        return out
    publish_date = out["publish_time"].dt.normalize()
    after_close = out["publish_time"].dt.hour >= market_close_hour
    target_date = publish_date + pd.to_timedelta(after_close.astype(int), unit="D")
    positions = days.searchsorted(pd.DatetimeIndex(target_date), side="left")
    valid = positions < len(days)
    out = out.loc[valid].copy()
    out["available_trade_date"] = days.take(positions[valid]).to_numpy()
    return out


def _cluster_key(row: pd.Series) -> str:
    summary = str(row.get("event_summary", "")).strip().lower()[:80]
    raw = "|".join([
        str(row.get("stock_id", row.get("instrument", ""))),
        str(pd.Timestamp(row.get("publish_time")).date() if pd.notna(row.get("publish_time")) else row.get("publish_date", "")),
        str(row.get("event_type", "")),
        str(row.get("impact_direction", "")),
        summary,
    ])
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def add_event_cluster_id(events: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    out["event_cluster_id"] = out.apply(_cluster_key, axis=1)
    return out


def deduplicate_events(events: pd.DataFrame, *, sort_col: str = "event_quality") -> pd.DataFrame:
    out = add_event_cluster_id(events)
    if sort_col in out.columns:
        out = out.sort_values(["event_cluster_id", sort_col], ascending=[True, False])
    return out.drop_duplicates("event_cluster_id", keep="first").reset_index(drop=True)

"""
Module: src/memory/build_memory_bank.py

Build a parquet-backed memory bank of (historical_event, realised_future_return).
Each row records:
    - event_id, stock_id, publish_date
    - event_type, impact_direction, impact_horizon
    - 5-day price pattern just before the event (closing-price normalised)
    - market state (recent volatility & momentum)
    - realised forward returns for the configured horizons
"""
from __future__ import annotations

from typing import Iterable, List, Mapping

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..data.align_events_to_prices import add_event_available_date
from ..data.trading_calendar import build_calendar_from_frames
from ..utils.logger import get_logger

logger = get_logger("elm_ma.memory.build")

def _pattern_vector(close: np.ndarray, idx: int, window: int = 10) -> List[float]:
    """Pattern from closes strictly before anchor index idx."""
    if idx < window:
        return [0.0] * window
    seg = close[idx - window: idx].astype(float)
    base = seg[0]
    if not np.isfinite(base) or base == 0.0:
        return [0.0] * window
    with np.errstate(divide="ignore", invalid="ignore"):
        out = seg / base - 1.0
    out[~np.isfinite(out)] = 0.0
    return list(out.tolist())


def _state_vector(vol20: np.ndarray, rsi: np.ndarray, ret20: np.ndarray, idx: int) -> dict:
    if idx < 0:
        return {"state_vol": 0.0, "state_rsi": 50.0, "state_ret20": 0.0}
    return {
        "state_vol":   float(vol20[idx]) if np.isfinite(vol20[idx]) else 0.0,
        "state_rsi":   float(rsi[idx]) if np.isfinite(rsi[idx]) else 50.0,
        "state_ret20": float(ret20[idx]) if np.isfinite(ret20[idx]) else 0.0,
    }


def build_memory_bank(
    events: pd.DataFrame,
    price_features_with_targets: pd.DataFrame,
    horizons: Iterable[int] = (1, 3, 5, 10),
    pattern_window: int = 10,
    min_history_days: int = 60,
    sector_map: Mapping[str, str] | None = None,
    regime_by_date: Mapping[pd.Timestamp, str] | None = None,
) -> pd.DataFrame:
    """Construct the memory-bank parquet.

    `events` must include columns: news_id, stock_id, publish_time,
        event_type, impact_direction, impact_horizon.
    `price_features_with_targets` must contain the target_ret_<h>d columns built
        by `build_targets`.
    """
    if events.empty:
        return pd.DataFrame()

    px = price_features_with_targets.copy()
    px["datetime"] = pd.to_datetime(px["datetime"]).dt.normalize()
    px = px.sort_values(["instrument", "datetime"]).reset_index(drop=True)

    calendar, instrument_calendar = build_calendar_from_frames(px)
    ev = add_event_available_date(events, px, calendar=calendar, instrument_calendar=instrument_calendar)
    if ev.empty:
        return pd.DataFrame()
    ev["instrument"] = ev["stock_id"].astype(str)

    # Pre-split by instrument once to avoid expensive full-table filtering
    # inside the per-event loop.
    by_inst: dict[str, dict] = {}
    for inst, g in px.groupby("instrument", sort=False):
        gg = g.reset_index(drop=True)
        by_inst[str(inst)] = {
            "dt": gg["datetime"].to_numpy(dtype="datetime64[ns]"),
            "close": gg["close"].astype(float).to_numpy(),
            "vol_20": gg.get("vol_20", pd.Series([0.0] * len(gg))).astype(float).to_numpy(),
            "rsi": gg.get("rsi", pd.Series([50.0] * len(gg))).astype(float).to_numpy(),
            "ret_20d": gg.get("ret_20d", pd.Series([0.0] * len(gg))).astype(float).to_numpy(),
            "targets": {
                h: gg.get(f"target_ret_{h}d", pd.Series([np.nan] * len(gg))).astype(float).to_numpy()
                for h in horizons
            },
        }

    sector_map = {str(k): str(v) for k, v in (sector_map or {}).items()}
    regime_by_date = {pd.Timestamp(k).normalize(): str(v) for k, v in (regime_by_date or {}).items()}

    records = []
    it = ev.itertuples(index=False)
    for row in tqdm(it, total=len(ev), desc="build memory bank"):
        dt = row.event_available_date
        inst = row.instrument
        inst_px = by_inst.get(inst)
        if inst_px is None:
            continue
        anchor_dt = instrument_calendar.next_session(str(inst), dt, strictly=False)
        if pd.isna(anchor_dt):
            continue
        pos = instrument_calendar.position(str(inst), anchor_dt, side="left")
        if pos is None or pos >= len(inst_px["dt"]) or pos < int(min_history_days):
            continue
        anchor_idx = pos

        rec = {
            "event_id":     row.news_id,
            "instrument":   inst,
            "publish_date": row.publish_date,
            "event_available_date": dt,
            "anchor_date":  anchor_dt,
            "event_type":   getattr(row, "event_type", "other"),
            "impact_direction": getattr(row, "impact_direction", "uncertain"),
            "impact_horizon":   getattr(row, "impact_horizon", "unclear"),
            "relevance_score":  float(getattr(row, "relevance_score", 0.0) or 0.0),
            "importance_score": float(getattr(row, "importance_score", 0.0) or 0.0),
            "confidence":       float(getattr(row, "confidence", 0.0) or 0.0),
            "sector":           sector_map.get(str(inst), "unknown"),
            "market_regime":    regime_by_date.get(anchor_dt.normalize(), "unknown"),
        }
        for h in horizons:
            v = inst_px["targets"][h][anchor_idx]
            rec[f"realised_ret_{h}d"] = float(v) if np.isfinite(v) else np.nan
        rec["pattern_vec"] = _pattern_vector(inst_px["close"], anchor_idx, pattern_window)
        rec.update(_state_vector(inst_px["vol_20"], inst_px["rsi"], inst_px["ret_20d"], anchor_idx))
        records.append(rec)
    if not records:
        return pd.DataFrame()
    bank = pd.DataFrame.from_records(records)
    logger.info("memory bank built: %d rows", len(bank))
    return bank

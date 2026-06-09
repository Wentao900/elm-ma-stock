"""
Module: src/data/align_events_to_prices.py

Spec §9.2: For a sample anchored at trading day `t` for stock `s`, only events
that were available before the sample date are eligible.
"""
from __future__ import annotations

import pandas as pd

from .trading_calendar import InstrumentCalendarIndex, TradingCalendar, build_calendar_from_frames


def add_event_available_date(
    events: pd.DataFrame,
    price_features: pd.DataFrame,
    max_lag_days: int | None = 14,
    max_lag_sessions: int | None = 10,
    calendar: TradingCalendar | None = None,
    instrument_calendar: InstrumentCalendarIndex | None = None,
) -> pd.DataFrame:
    """Attach the first tradable instrument session after publication."""
    if events is None or events.empty:
        return pd.DataFrame() if events is None else events.copy()

    if calendar is None or instrument_calendar is None:
        calendar, instrument_calendar = build_calendar_from_frames(price_features)

    ev = events.copy()
    ev["publish_time"] = pd.to_datetime(ev["publish_time"], errors="coerce")
    ev = ev.dropna(subset=["publish_time"])
    if ev.empty:
        return ev.assign(publish_date=pd.NaT, event_available_date=pd.NaT)
    ev["publish_date"] = ev["publish_time"].dt.normalize()
    ev["instrument"] = ev.get("stock_id", "").astype(str)

    available = []
    lag_sessions = []
    for inst, pub in zip(ev["instrument"], ev["publish_date"]):
        if pd.isna(pub):
            available.append(pd.NaT)
            lag_sessions.append(None)
            continue
        market_avail = calendar.next_session(pub, strictly=True)
        inst_avail = instrument_calendar.next_session(str(inst), market_avail, strictly=False)
        if pd.isna(inst_avail):
            available.append(pd.NaT)
            lag_sessions.append(None)
            continue
        dist = instrument_calendar.session_distance(str(inst), market_avail, inst_avail)
        if max_lag_days is not None and (inst_avail - pd.Timestamp(pub)).days > int(max_lag_days):
            available.append(pd.NaT)
            lag_sessions.append(None)
            continue
        if max_lag_sessions is not None and dist is not None and dist > int(max_lag_sessions):
            available.append(pd.NaT)
            lag_sessions.append(None)
            continue
        available.append(inst_avail)
        lag_sessions.append(dist)
    ev["event_available_date"] = pd.to_datetime(available).normalize()
    ev["event_available_lag_sessions"] = pd.Series(lag_sessions, index=ev.index, dtype="Int32")
    return ev.dropna(subset=["event_available_date"]).reset_index(drop=True)


def align_events_to_prices(
    price_features: pd.DataFrame,
    events: pd.DataFrame,
    event_window_days: int = 7,
) -> pd.DataFrame:
    """Return a (datetime, instrument) -> list[event_dict] long frame.

    Each row of the returned frame corresponds to ONE (sample_date, event).
    Multiple events per sample → multiple rows.
    """
    if events.empty:
        return events.iloc[0:0].assign(sample_date=pd.NaT)

    calendar, instrument_calendar = build_calendar_from_frames(price_features)
    px = price_features[["datetime", "instrument"]].drop_duplicates()
    px["sample_date"] = pd.to_datetime(px["datetime"]).dt.normalize()

    ev = add_event_available_date(events, price_features, calendar=calendar, instrument_calendar=instrument_calendar)
    if ev.empty:
        return ev.assign(sample_date=pd.NaT)

    merged = ev.merge(px, on="instrument", how="inner")
    merged["window_start"] = merged["sample_date"].map(lambda d: calendar.window_start(d, event_window_days))
    mask = (merged["event_available_date"] <= merged["sample_date"]) & \
           (merged["event_available_date"] >= merged["window_start"])
    merged = merged.loc[mask].copy()
    merged["event_age_days"] = (
        merged["sample_date"] - merged["event_available_date"]
    ).dt.days.astype("Int32")
    merged["event_age_sessions"] = [
        instrument_calendar.session_distance(str(inst), avail, sample)
        for inst, avail, sample in zip(merged["instrument"], merged["event_available_date"], merged["sample_date"])
    ]
    merged["event_age_sessions"] = pd.Series(merged["event_age_sessions"], index=merged.index, dtype="Int32")
    return merged.reset_index(drop=True)

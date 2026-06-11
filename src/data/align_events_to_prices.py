"""
Module: src/data/align_events_to_prices.py

Spec §9.2: For a sample anchored at trading day `t` for stock `s`, only events
with publish_time in [t - event_window, t] are eligible. The event time must be
strictly <= t (no future news allowed).

We additionally tag each event with `event_age_days = t - publish_date`, which
the Memory-Lag Agent uses as a lag signal.
"""
from __future__ import annotations

import pandas as pd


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

    px = price_features[["datetime", "instrument"]].drop_duplicates()
    px["sample_date"] = pd.to_datetime(px["datetime"]).dt.normalize()

    ev = events.copy()
    ev["publish_time"] = pd.to_datetime(ev["publish_time"], errors="coerce")
    ev = ev.dropna(subset=["publish_time"])
    ev["publish_date"] = ev["publish_time"].dt.normalize()
    ev["instrument"] = ev["stock_id"].astype(str)

    merged = ev.merge(px, on="instrument", how="inner")
    window = pd.Timedelta(days=event_window_days)
    mask = (merged["publish_date"] <= merged["sample_date"]) & \
           (merged["publish_date"] >= merged["sample_date"] - window)
    merged = merged.loc[mask].copy()
    merged["event_age_days"] = (
        merged["sample_date"] - merged["publish_date"]
    ).dt.days.astype("Int32")
    return merged.reset_index(drop=True)

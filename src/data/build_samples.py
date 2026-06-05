"""
Module: src/data/build_samples.py

Builds the final supervised dataset:
    one row per (datetime, instrument) with backward-looking price features +
    aggregated event signals + targets for each horizon.

Spec §6.2.3: aggregated event signal s_event = Σ rel·imp·conf·dir / Σ rel·imp·conf
"""
from __future__ import annotations

import numpy as np
import pandas as pd


_DIR_MAP = {"bullish": 1.0, "bearish": -1.0, "neutral": 0.0, "uncertain": 0.0}


def _aggregate_events(events_aligned: pd.DataFrame) -> pd.DataFrame:
    if events_aligned.empty:
        return pd.DataFrame(columns=[
            "datetime", "instrument", "event_count",
            "event_signal", "event_confidence",
            "event_pos_count", "event_neg_count", "event_avg_age",
        ])
    df = events_aligned.copy()
    df["dir_num"] = df["impact_direction"].map(_DIR_MAP).fillna(0.0)
    df["w"] = (df["relevance_score"].astype(float)
               * df["importance_score"].astype(float)
               * df["confidence"].astype(float))
    df["w_dir"] = df["w"] * df["dir_num"]

    g = df.groupby(["sample_date", "instrument"], sort=False)
    agg = g.agg(
        event_count=("news_id", "count"),
        sum_w=("w", "sum"),
        sum_w_dir=("w_dir", "sum"),
        event_confidence=("confidence", "mean"),
        event_pos_count=("dir_num", lambda s: int((s > 0).sum())),
        event_neg_count=("dir_num", lambda s: int((s < 0).sum())),
        event_avg_age=("event_age_days", "mean"),
    ).reset_index().rename(columns={"sample_date": "datetime"})
    agg["event_signal"] = np.where(agg["sum_w"] > 1e-9,
                                   agg["sum_w_dir"] / agg["sum_w"], 0.0)
    return agg.drop(columns=["sum_w", "sum_w_dir"])


def build_samples(
    price_features_with_targets: pd.DataFrame,
    events_aligned: pd.DataFrame,
) -> pd.DataFrame:
    """Join price features (with future targets) with aggregated events."""
    px = price_features_with_targets.copy()
    px["datetime"] = pd.to_datetime(px["datetime"]).dt.normalize()
    agg = _aggregate_events(events_aligned)
    if not agg.empty:
        agg["datetime"] = pd.to_datetime(agg["datetime"]).dt.normalize()
    out = px.merge(agg, on=["datetime", "instrument"], how="left")
    fill_zero = ["event_count", "event_signal", "event_pos_count", "event_neg_count"]
    for c in fill_zero:
        if c in out.columns:
            out[c] = out[c].fillna(0.0)
    if "event_confidence" in out.columns:
        out["event_confidence"] = out["event_confidence"].fillna(0.0)
    if "event_avg_age" in out.columns:
        out["event_avg_age"] = out["event_avg_age"].fillna(-1)
    return out

from __future__ import annotations

import pandas as pd

from src.data.trading_calendar import (
    InstrumentCalendarIndex,
    TradingCalendar,
    build_calendar_from_frames,
    rolling_session_windows,
)


def test_market_calendar_next_previous_offset():
    cal = TradingCalendar(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04"]))
    assert cal.next_session("2024-01-03") == pd.Timestamp("2024-01-04")
    assert cal.previous_session("2024-01-03") == pd.Timestamp("2024-01-02")
    assert cal.next_session("2024-01-02", strictly=True) == pd.Timestamp("2024-01-04")
    assert cal.previous_session("2024-01-02", strictly=True) == pd.Timestamp("2024-01-01")
    assert cal.offset("2024-01-01", 2) == pd.Timestamp("2024-01-04")
    assert cal.window_start("2024-01-04", 2) == pd.Timestamp("2024-01-01")


def test_instrument_calendar_handles_missing_bars():
    feats = pd.DataFrame({
        "datetime": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-01", "2024-01-02"]),
        "instrument": ["A", "A", "B", "B"],
    })
    idx = InstrumentCalendarIndex.from_price_features(feats)
    assert idx.next_session("A", "2024-01-01", strictly=True) == pd.Timestamp("2024-01-03")
    assert idx.previous_session("A", "2024-01-03", strictly=True) == pd.Timestamp("2024-01-01")
    assert idx.offset("B", "2024-01-01", 1) == pd.Timestamp("2024-01-02")


def test_build_calendar_from_frames_uses_union_sessions():
    feats = pd.DataFrame({
        "datetime": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-02"]),
        "instrument": ["A", "A", "B"],
    })
    cal, inst = build_calendar_from_frames(feats)
    assert list(cal.sessions) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert inst.next_session("A", "2024-01-01", strictly=True) == pd.Timestamp("2024-01-03")


def test_rolling_session_windows_snap_boundaries():
    sessions = pd.bdate_range("2024-01-02", "2024-06-28")
    cal = TradingCalendar(sessions)
    windows = rolling_session_windows(sessions, train_months=2, test_months=1, step_months=1, calendar=cal)
    assert windows
    for train_start, train_end, test_start, test_end in windows:
        assert train_start <= train_end < test_start <= test_end
        assert cal.is_session(train_start)
        assert cal.is_session(train_end)
        assert cal.is_session(test_start)
        assert cal.is_session(test_end)

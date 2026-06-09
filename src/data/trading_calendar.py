"""
Trading-session utilities for A-share daily-bar experiments.

The module separates market-wide sessions from per-instrument tradable bars:
market sessions define global windows, while instrument sessions handle
suspensions, missing bars, and delistings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np
import pandas as pd


RollMode = Literal["next", "previous", "nearest"]


@dataclass(frozen=True)
class CalendarConfig:
    source: str = "price_union"
    market_symbol: str = "sh000300"
    event_availability: str = "strict_next_session"
    event_window_unit: str = "sessions"
    max_event_lag_sessions: int | None = 10
    fallback_to_price_union: bool = True


def _normalise_index(values: Iterable) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(list(values), errors="coerce")).dropna().normalize()
    return pd.DatetimeIndex(sorted(idx.unique()))


def _to_ts(date) -> pd.Timestamp:
    if pd.isna(date):
        return pd.NaT
    return pd.Timestamp(date).normalize()


class TradingCalendar:
    def __init__(self, sessions: Iterable):
        self.sessions = _normalise_index(sessions)
        self._values = self.sessions.to_numpy(dtype="datetime64[ns]")

    @classmethod
    def from_market_index(cls, market_index: pd.DataFrame) -> "TradingCalendar":
        if market_index is None or market_index.empty or "datetime" not in market_index.columns:
            return cls([])
        return cls(market_index["datetime"])

    @classmethod
    def from_price_features(cls, price_features: pd.DataFrame, mode: str = "union") -> "TradingCalendar":
        if price_features is None or price_features.empty or "datetime" not in price_features.columns:
            return cls([])
        if mode == "intersection" and "instrument" in price_features.columns:
            sets = [set(pd.to_datetime(g["datetime"]).dt.normalize()) for _, g in price_features.groupby("instrument")]
            dates = sorted(set.intersection(*sets)) if sets else []
            return cls(dates)
        return cls(price_features["datetime"])

    def __len__(self) -> int:
        return len(self.sessions)

    def is_session(self, date) -> bool:
        ts = _to_ts(date)
        if pd.isna(ts):
            return False
        pos = int(np.searchsorted(self._values, np.datetime64(ts), side="left"))
        return pos < len(self._values) and pd.Timestamp(self._values[pos]) == ts

    def next_session(self, date, *, strictly: bool = False) -> pd.Timestamp:
        ts = _to_ts(date)
        if pd.isna(ts) or len(self._values) == 0:
            return pd.NaT
        side = "right" if strictly else "left"
        pos = int(np.searchsorted(self._values, np.datetime64(ts), side=side))
        return pd.Timestamp(self._values[pos]) if pos < len(self._values) else pd.NaT

    def previous_session(self, date, *, strictly: bool = False) -> pd.Timestamp:
        ts = _to_ts(date)
        if pd.isna(ts) or len(self._values) == 0:
            return pd.NaT
        side = "left" if strictly else "right"
        pos = int(np.searchsorted(self._values, np.datetime64(ts), side=side)) - 1
        return pd.Timestamp(self._values[pos]) if pos >= 0 else pd.NaT

    def _position_for_offset(self, date, roll: RollMode) -> int | None:
        ts = _to_ts(date)
        if pd.isna(ts) or len(self._values) == 0:
            return None
        exact = int(np.searchsorted(self._values, np.datetime64(ts), side="left"))
        if exact < len(self._values) and pd.Timestamp(self._values[exact]) == ts:
            return exact
        if roll == "next":
            return exact if exact < len(self._values) else None
        if roll == "previous":
            return exact - 1 if exact > 0 else None
        prev_pos = exact - 1 if exact > 0 else None
        next_pos = exact if exact < len(self._values) else None
        if prev_pos is None:
            return next_pos
        if next_pos is None:
            return prev_pos
        prev_delta = abs((ts - pd.Timestamp(self._values[prev_pos])).days)
        next_delta = abs((pd.Timestamp(self._values[next_pos]) - ts).days)
        return prev_pos if prev_delta <= next_delta else next_pos

    def offset(self, date, n: int, *, roll: RollMode = "nearest") -> pd.Timestamp:
        pos = self._position_for_offset(date, roll)
        if pos is None:
            return pd.NaT
        target = pos + int(n)
        if target < 0 or target >= len(self._values):
            return pd.NaT
        return pd.Timestamp(self._values[target])

    def session_distance(self, start, end) -> int | None:
        s = self._position_for_offset(start, "next")
        e = self._position_for_offset(end, "previous")
        if s is None or e is None:
            return None
        return int(e - s)

    def sessions_between(self, start, end, *, inclusive: str = "both") -> pd.DatetimeIndex:
        s = _to_ts(start)
        e = _to_ts(end)
        if pd.isna(s) or pd.isna(e) or len(self._values) == 0:
            return pd.DatetimeIndex([])
        left_side = "left" if inclusive in {"both", "left"} else "right"
        right_side = "right" if inclusive in {"both", "right"} else "left"
        left = int(np.searchsorted(self._values, np.datetime64(s), side=left_side))
        right = int(np.searchsorted(self._values, np.datetime64(e), side=right_side))
        return pd.DatetimeIndex(self._values[left:right])

    def window_start(self, end, lookback_sessions: int) -> pd.Timestamp:
        end_pos = self._position_for_offset(end, "previous")
        if end_pos is None:
            return pd.NaT
        start_pos = max(0, end_pos - int(lookback_sessions))
        return pd.Timestamp(self._values[start_pos])


class InstrumentCalendarIndex:
    def __init__(self, calendars: dict[str, Iterable]):
        self._calendars = {
            str(inst): _normalise_index(dates).to_numpy(dtype="datetime64[ns]")
            for inst, dates in calendars.items()
        }

    @classmethod
    def from_price_features(cls, price_features: pd.DataFrame) -> "InstrumentCalendarIndex":
        if price_features is None or price_features.empty:
            return cls({})
        work = price_features[["datetime", "instrument"]].drop_duplicates().copy()
        work["datetime"] = pd.to_datetime(work["datetime"]).dt.normalize()
        work["instrument"] = work["instrument"].astype(str)
        return cls({inst: g["datetime"] for inst, g in work.groupby("instrument", sort=False)})

    def sessions(self, instrument: str) -> np.ndarray:
        return self._calendars.get(str(instrument), np.zeros(0, dtype="datetime64[ns]"))

    def next_session(self, instrument: str, date, *, strictly: bool = False) -> pd.Timestamp:
        dates = self.sessions(instrument)
        ts = _to_ts(date)
        if pd.isna(ts) or len(dates) == 0:
            return pd.NaT
        side = "right" if strictly else "left"
        pos = int(np.searchsorted(dates, np.datetime64(ts), side=side))
        return pd.Timestamp(dates[pos]) if pos < len(dates) else pd.NaT

    def previous_session(self, instrument: str, date, *, strictly: bool = False) -> pd.Timestamp:
        dates = self.sessions(instrument)
        ts = _to_ts(date)
        if pd.isna(ts) or len(dates) == 0:
            return pd.NaT
        side = "left" if strictly else "right"
        pos = int(np.searchsorted(dates, np.datetime64(ts), side=side)) - 1
        return pd.Timestamp(dates[pos]) if pos >= 0 else pd.NaT

    def position(self, instrument: str, date, *, side: str = "left") -> int | None:
        dates = self.sessions(instrument)
        ts = _to_ts(date)
        if pd.isna(ts) or len(dates) == 0:
            return None
        pos = int(np.searchsorted(dates, np.datetime64(ts), side=side))
        return pos

    def offset(self, instrument: str, date, n: int, *, roll: RollMode = "nearest") -> pd.Timestamp:
        dates = self.sessions(instrument)
        if len(dates) == 0:
            return pd.NaT
        calendar = TradingCalendar(pd.DatetimeIndex(dates))
        return calendar.offset(date, n, roll=roll)

    def window_slice(self, instrument: str, end, lookback_sessions: int) -> slice | None:
        dates = self.sessions(instrument)
        if len(dates) == 0:
            return None
        end_pos = int(np.searchsorted(dates, np.datetime64(_to_ts(end)), side="left"))
        if end_pos <= 0:
            return slice(0, 0)
        return slice(max(0, end_pos - int(lookback_sessions)), end_pos)

    def session_distance(self, instrument: str, start, end) -> int | None:
        dates = self.sessions(instrument)
        if len(dates) == 0:
            return None
        s = int(np.searchsorted(dates, np.datetime64(_to_ts(start)), side="left"))
        e = int(np.searchsorted(dates, np.datetime64(_to_ts(end)), side="right")) - 1
        if s < 0 or e < 0 or s >= len(dates):
            return None
        return int(e - s)


def build_calendar_from_frames(
    price_features: pd.DataFrame,
    market_index: pd.DataFrame | None = None,
    config: CalendarConfig | None = None,
) -> tuple[TradingCalendar, InstrumentCalendarIndex]:
    cfg = config or CalendarConfig()
    calendar = TradingCalendar.from_market_index(market_index) if cfg.source == "market_index" and market_index is not None else TradingCalendar([])
    if len(calendar) == 0:
        mode = "intersection" if cfg.source == "price_intersection" else "union"
        calendar = TradingCalendar.from_price_features(price_features, mode=mode)
    return calendar, InstrumentCalendarIndex.from_price_features(price_features)


def rolling_session_windows(
    dates: pd.Series | pd.DatetimeIndex,
    train_months: int,
    test_months: int,
    step_months: int,
    calendar: TradingCalendar,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    if len(calendar) == 0:
        calendar = TradingCalendar(dates)
    idx = _normalise_index(dates)
    if len(idx) == 0:
        return []
    dmin, dmax = idx.min(), idx.max()
    windows: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    cursor = dmin + pd.DateOffset(months=int(train_months))
    while cursor + pd.DateOffset(months=int(test_months)) <= dmax:
        raw_train_start = cursor - pd.DateOffset(months=int(train_months))
        raw_test_end = cursor + pd.DateOffset(months=int(test_months)) - pd.Timedelta(days=1)
        train_start = calendar.next_session(raw_train_start, strictly=False)
        test_start = calendar.next_session(cursor, strictly=False)
        test_end = calendar.previous_session(raw_test_end, strictly=False)
        train_end = calendar.previous_session(test_start, strictly=True)
        if not any(pd.isna(x) for x in (train_start, train_end, test_start, test_end)) and train_start <= train_end < test_start <= test_end:
            windows.append((train_start, train_end, test_start, test_end))
        cursor = cursor + pd.DateOffset(months=int(step_months))
    return windows

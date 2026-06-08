"""
Module: src/data/build_price_features.py

Reference:
- Repository: pandas-dev/pandas (BSD-3), bukosabino/ta (MIT)
- Usage: standard public APIs (rolling/ewm); no source copied.

Spec §9: every feature on bar t is computed from data available <= t-0 close.
We DO NOT use future bars; rolling windows look backward only.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1 / window, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / window, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig, macd - sig


def _per_instrument(df: pd.DataFrame, return_windows: Sequence[int],
                    ma_windows: Sequence[int], vol_windows: Sequence[int],
                    rsi_window: int) -> pd.DataFrame:
    out = df.copy().sort_values("datetime")
    close = out["close"].astype(float).replace(0, np.nan)
    out["ret_1d"] = close.pct_change(fill_method=None)
    for w in return_windows:
        out[f"ret_{w}d"] = close.pct_change(w, fill_method=None)
    for w in ma_windows:
        out[f"ma_{w}"] = close.rolling(w).mean()
        ma = out[f"ma_{w}"].replace(0, np.nan)
        out[f"close_over_ma_{w}"] = close / ma - 1.0
    for w in vol_windows:
        out[f"vol_{w}"] = out["ret_1d"].rolling(w).std()
    out["rsi"] = _rsi(close, rsi_window)
    macd, macd_sig, macd_hist = _macd(close)
    out["macd"] = macd
    out["macd_signal"] = macd_sig
    out["macd_hist"] = macd_hist
    if "volume" in out.columns:
        out["vol_ma_5"] = out["volume"].rolling(5).mean()
        out["vol_ratio_5"] = out["volume"] / out["vol_ma_5"].replace(0, np.nan)
    out["high_low_range"] = (out["high"] - out["low"]) / close
    return out.replace([np.inf, -np.inf], np.nan)


def build_price_features(
    prices: pd.DataFrame,
    return_windows: Sequence[int] = (1, 3, 5, 10, 20),
    ma_windows: Sequence[int] = (5, 10, 20, 60),
    vol_windows: Sequence[int] = (5, 10, 20),
    rsi_window: int = 14,
) -> pd.DataFrame:
    """Build per-instrument backward-looking price features.

    Input columns required: datetime, instrument, open, high, low, close, volume.
    Returns a frame in the same long-format with feature columns appended.
    """
    required = {"datetime", "instrument", "open", "high", "low", "close"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"prices missing columns: {missing}")
    parts = []
    for inst, g in prices.groupby("instrument", sort=False):
        parts.append(_per_instrument(g, return_windows, ma_windows, vol_windows, rsi_window))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["instrument", "datetime"]).reset_index(drop=True)

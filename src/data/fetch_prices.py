"""
Module: src/data/fetch_prices.py

Reference:
- Repository: akfamily/akshare (MIT)
- URL: https://github.com/akfamily/akshare
- Usage: standard public API (stock_zh_a_hist, stock_zh_a_hist_tx,
  stock_zh_index_daily). We do NOT modify or vendor akshare.

If akshare is not installed (or the network is unavailable), this module raises
a clean RuntimeError so the caller can fall back to user-provided CSV/Parquet.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Iterable, List, Optional

import pandas as pd

# Bypass broken system proxy on Windows (akshare → eastmoney/cninfo).
os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")

from ..utils.logger import get_logger

logger = get_logger("elm_ma.data.fetch")
_eastmoney_disabled = False
_eastmoney_lock = Lock()


def _try_import_akshare():
    try:
        import akshare as ak  # type: ignore
        return ak
    except ImportError as exc:
        raise RuntimeError(
            "akshare is not installed. `pip install akshare` or place pre-downloaded "
            "parquet files under data/raw/prices/."
        ) from exc


def _to_tx_symbol(sym: str) -> str:
    """600519 → sh600519, 000001 → sz000001 (Tencent API prefix)."""
    s = str(sym).zfill(6)
    if s.startswith(("5", "6", "9")):
        return f"sh{s}"
    return f"sz{s}"


def _fetch_one_em(ak, sym: str, start_compact: str, end_compact: str, adjust: str) -> pd.DataFrame:
    return ak.stock_zh_a_hist(
        symbol=sym, period="daily",
        start_date=start_compact, end_date=end_compact, adjust=adjust,
    )


def _fetch_one_tx(ak, sym: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    df = ak.stock_zh_a_hist_tx(
        symbol=_to_tx_symbol(sym),
        start_date=start, end_date=end, adjust=adjust,
    )
    if df is None or df.empty:
        return df
    df = df.rename(columns={"date": "datetime", "amount": "volume"})
    # tx API returns volume in the `amount' column name sometimes — keep volume if present
    if "volume" not in df.columns and "amount" in df.columns:
        df = df.rename(columns={"amount": "volume"})
    return df


def _normalise_ohlcv(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    rename = {
        "日期": "datetime", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount",
        "date": "datetime",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    keep = ["datetime", "open", "close", "high", "low", "volume", "amount"]
    df = df[[c for c in keep if c in df.columns]].copy()
    df["instrument"] = str(sym)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def _fetch_one_symbol(sym: str, start: str, end: str, start_compact: str,
                      end_compact: str, adjust: str, retries: int,
                      sleep_seconds: float) -> Optional[pd.DataFrame]:
    global _eastmoney_disabled

    ak = _try_import_akshare()
    raw = None
    source = "em"
    with _eastmoney_lock:
        eastmoney_enabled = not _eastmoney_disabled
    if eastmoney_enabled:
        for attempt in range(1, retries + 2):
            try:
                raw = _fetch_one_em(ak, sym, start_compact, end_compact, adjust)
                if raw is not None and not raw.empty:
                    break
            except Exception as exc:
                logger.warning("eastmoney fetch failed for %s (attempt %d): %s", sym, attempt, exc)
                if attempt <= retries:
                    time.sleep(sleep_seconds * attempt)
        if raw is None or raw.empty:
            with _eastmoney_lock:
                if not _eastmoney_disabled:
                    logger.warning("eastmoney unavailable; using tencent fallback for remaining symbols")
                _eastmoney_disabled = True
    if raw is None or raw.empty:
        source = "tx"
        for attempt in range(1, retries + 2):
            try:
                raw = _fetch_one_tx(ak, sym, start, end, adjust)
                if raw is not None and not raw.empty:
                    break
            except Exception as exc:
                logger.warning("tencent fetch failed for %s (attempt %d): %s", sym, attempt, exc)
                if attempt <= retries:
                    time.sleep(sleep_seconds * attempt)
    if raw is None or raw.empty:
        logger.warning("no price data for %s after em+tx fallbacks", sym)
        return None
    df = _normalise_ohlcv(raw, sym)
    logger.info("fetched %s via %s: %d rows", sym, source, len(df))
    return df


def fetch_prices(symbols: Iterable[str], start: str, end: str,
                 adjust: str = "qfq", retries: int = 2,
                 sleep_seconds: float = 0.3, max_workers: int = 1) -> pd.DataFrame:
    """Fetch daily OHLCV for a list of A-share symbols using akshare.

    Primary: eastmoney (`stock_zh_a_hist`).  Fallback: Tencent (`stock_zh_a_hist_tx`)
    when eastmoney is unreachable (common behind broken proxies / rate limits).

    Returns a long-format frame with columns
    ['datetime', 'instrument', 'open', 'high', 'low', 'close', 'volume', 'amount'].
    """
    start_compact = start.replace("-", "")
    end_compact = end.replace("-", "")
    sym_list: List[str] = list(symbols)
    frames: List[pd.DataFrame] = []

    if max_workers <= 1:
        for sym in sym_list:
            df = _fetch_one_symbol(sym, start, end, start_compact, end_compact,
                                   adjust, retries, sleep_seconds)
            if df is not None:
                frames.append(df)
            time.sleep(sleep_seconds)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_fetch_one_symbol, sym, start, end, start_compact,
                            end_compact, adjust, retries, sleep_seconds): sym
                for sym in sym_list
            }
            for fut in as_completed(futs):
                df = fut.result()
                if df is not None:
                    frames.append(df)
    if not frames:
        raise RuntimeError("no price data fetched for any symbol")
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["instrument", "datetime"]).reset_index(drop=True)


def fetch_market_index(index_symbol: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily index OHLCV using akshare's stock_zh_index_daily."""
    ak = _try_import_akshare()
    try:
        df = ak.stock_zh_index_daily(symbol=index_symbol)
    except Exception as exc:
        raise RuntimeError(f"akshare index fetch failed: {exc}") from exc
    df = df.rename(columns={"date": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df[(df["datetime"] >= pd.Timestamp(start)) & (df["datetime"] <= pd.Timestamp(end))]
    df["instrument"] = index_symbol
    return df.reset_index(drop=True)

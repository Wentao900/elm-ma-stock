"""
Module: src/data/fetch_news.py

Free / legal news + announcement fetchers for the ELM-MA pipeline.

All sources are accessed through `akshare` (MIT) public APIs and stay within
**personal research** boundaries set by 巨潮 / 东方财富 / 财联社 终端服务条款:
    - rate-limited (configurable `sleep_seconds`),
    - User-Agent left at akshare default,
    - no parallel scraping, no bulk redistribution.

Three primary backends are exposed:
    - `fetch_announcements_cninfo` — 巨潮资讯 (官方信披平台), HISTORICAL OK
    - `fetch_news_em`              — 东方财富 个股新闻, RECENT ONLY (~100)
    - `fetch_news_cls`             — 财联社 7×24 电报, RECENT ONLY

All three return frames in the canonical news schema expected by
`scripts/01_llm_structure_events.py`:
    [news_id, stock_id, publish_time, title, content, source]

References:
- akfamily/akshare (MIT) — https://github.com/akfamily/akshare
- 巨潮资讯 — http://www.cninfo.com.cn (官方信披平台, free public access)
- 东方财富 — https://www.eastmoney.com   (free quote / news terminal)
- 财联社  — https://www.cls.cn          (free 7×24 wire)
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")

from ..utils.logger import get_logger

logger = get_logger("elm_ma.data.fetch_news")

CANONICAL_COLUMNS = ["news_id", "stock_id", "publish_time",
                     "title", "content", "source"]


def _try_import_akshare():
    try:
        import akshare as ak  # type: ignore
        return ak
    except ImportError as exc:
        raise RuntimeError(
            "akshare is not installed. Run `pip install akshare` (MIT)."
        ) from exc


def _hash_id(*parts: str) -> str:
    h = hashlib.sha1("||".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return h[:16]


def _normalise(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    df = pd.DataFrame(rows)
    for c in CANONICAL_COLUMNS:
        if c not in df.columns:
            df[c] = None
    df = df[CANONICAL_COLUMNS].copy()
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    df = df.dropna(subset=["publish_time"])
    df = df.drop_duplicates(subset=["news_id"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 1. 巨潮资讯 — historical announcements (RECOMMENDED for backtest history)
# ---------------------------------------------------------------------------
def _cninfo_raw_to_rows(sym: str, df: pd.DataFrame,
                        max_per_symbol: Optional[int] = None) -> list[dict]:
    """Normalise one akshare cninfo frame to canonical row dicts."""
    rename = {"代码": "stock_id", "简称": "name", "公告标题": "title",
              "公告时间": "publish_time", "公告链接": "url",
              "公告类型": "category"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if "title" not in df.columns and len(df.columns) >= 4:
        pos = {df.columns[0]: "stock_id", df.columns[1]: "name",
               df.columns[2]: "title", df.columns[3]: "publish_time"}
        if len(df.columns) >= 5:
            pos[df.columns[4]] = "url"
        df = df.rename(columns=pos)
    title_s = df["title"].astype(str) if "title" in df.columns else pd.Series([""] * len(df))
    cat_s = df["category"].astype(str) if "category" in df.columns else pd.Series([""] * len(df))
    df["stock_id"] = df["stock_id"].astype(str) if "stock_id" in df.columns else str(sym)
    df["source"] = "cninfo_announcement"
    df["content"] = title_s + "  " + cat_s
    df["publish_time"] = (
        pd.to_datetime(df["publish_time"], errors="coerce")
        if "publish_time" in df.columns else pd.NaT
    )
    if max_per_symbol:
        df = df.head(max_per_symbol)
    rows: list[dict] = []
    for _, r in df.iterrows():
        rows.append({
            "news_id": _hash_id(sym, str(r.get("publish_time")), str(r.get("title", ""))),
            "stock_id": str(sym),
            "publish_time": r["publish_time"],
            "title": str(r.get("title", "")),
            "content": str(r.get("content", "")),
            "source": "cninfo_announcement",
        })
    return rows


def fetch_cninfo_symbol(symbol: str,
                        start: str, end: str,
                        max_per_symbol: Optional[int] = None,
                        ak_module=None) -> pd.DataFrame:
    """Fetch cninfo announcements for a single symbol."""
    ak = ak_module or _try_import_akshare()
    sym = str(symbol)
    try:
        df = ak.stock_zh_a_disclosure_report_cninfo(
            symbol=sym,
            category="",
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
        )
    except Exception as exc:
        logger.warning("cninfo announcements failed for %s: %s", sym, exc)
        return _normalise([])
    if df is None or df.empty:
        return _normalise([])
    rows = _cninfo_raw_to_rows(sym, df, max_per_symbol=max_per_symbol)
    logger.info("cninfo %s: %d announcements", sym, len(rows))
    return _normalise(rows)


def fetch_announcements_cninfo(symbols: Iterable[str],
                               start: str, end: str,
                               sleep_seconds: float = 1.0,
                               max_per_symbol: Optional[int] = None,
                               ak_module=None) -> pd.DataFrame:
    """
    Pull official disclosures from 巨潮资讯 (the SSE/SZSE designated
    disclosure platform). This is the cleanest historical source for
    Chinese A-shares and the closest match to the V1-V3 event schema.

    `ak_module` is injected for tests; defaults to a real `import akshare`.
    """
    rows: list[dict] = []
    for sym in symbols:
        df_sym = fetch_cninfo_symbol(
            sym, start=start, end=end,
            max_per_symbol=max_per_symbol, ak_module=ak_module,
        )
        rows.extend(df_sym.to_dict("records"))
        time.sleep(sleep_seconds)
    return _normalise(rows)


def fetch_announcements_cninfo_resumable(
    symbols: Iterable[str],
    *,
    start: str,
    end: str,
    checkpoint_path: str | os.PathLike,
    symbols_dir: str | os.PathLike,
    output_path: str | os.PathLike,
    sleep_seconds: float = 1.0,
    max_per_symbol: Optional[int] = None,
    ak_module=None,
) -> pd.DataFrame:
    """
    Resumable cninfo fetch: one parquet per symbol + JSON checkpoint.
    Safe to interrupt and restart; skips symbols already on disk.
    """
    import json

    ckpt_path = Path(checkpoint_path)
    sym_dir = Path(symbols_dir)
    out_path = Path(output_path)
    sym_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    if ckpt_path.exists():
        with open(ckpt_path, encoding="utf-8") as f:
            checkpoint = json.load(f)
    else:
        checkpoint = {"completed": [], "failed": {}}

    completed = set(checkpoint.get("completed", []))
    symbol_list = [str(s) for s in symbols]
    pending = [s for s in symbol_list if s not in completed]

    for sym in pending:
        sym_path = sym_dir / f"{sym}.parquet"
        if sym_path.exists():
            completed.add(sym)
            continue
        df_sym = fetch_cninfo_symbol(
            sym, start=start, end=end,
            max_per_symbol=max_per_symbol, ak_module=ak_module,
        )
        if not df_sym.empty:
            df_sym.to_parquet(sym_path, index=False)
        else:
            # Write empty marker so we don't re-fetch zero-announcement symbols.
            _normalise([]).to_parquet(sym_path, index=False)
        completed.add(sym)
        checkpoint["completed"] = sorted(completed)
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)
        time.sleep(sleep_seconds)

    frames = []
    for sym in symbol_list:
        sym_path = sym_dir / f"{sym}.parquet"
        if sym_path.exists():
            frames.append(pd.read_parquet(sym_path))
    merged = merge_sources(*frames) if frames else _normalise([])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, index=False)
    logger.info("merged %d symbols → %s (%d rows)", len(symbol_list), out_path, len(merged))
    return merged


# ---------------------------------------------------------------------------
# 2. 东方财富 — recent per-stock news (~100 latest items)
# ---------------------------------------------------------------------------
def fetch_news_em(symbols: Iterable[str],
                  sleep_seconds: float = 1.0,
                  ak_module=None) -> pd.DataFrame:
    """
    Pull recent individual-stock news from 东方财富.

    Note: this endpoint returns only the most recent ~100 items per stock.
    Use `fetch_announcements_cninfo` for historical backtest periods.
    """
    ak = ak_module or _try_import_akshare()
    rows: list[dict] = []
    for sym in symbols:
        try:
            df = ak.stock_news_em(symbol=str(sym))
        except Exception as exc:
            logger.warning("eastmoney news failed for %s: %s", sym, exc)
            time.sleep(sleep_seconds)
            continue
        if df is None or df.empty:
            time.sleep(sleep_seconds)
            continue
        rename = {"关键词": "keyword", "新闻标题": "title", "新闻内容": "content",
                  "发布时间": "publish_time", "文章来源": "source_pub",
                  "新闻链接": "url"}
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        for _, r in df.iterrows():
            rows.append({
                "news_id":      _hash_id(sym, str(r.get("publish_time")), str(r.get("title", ""))),
                "stock_id":     str(sym),
                "publish_time": pd.to_datetime(r.get("publish_time"), errors="coerce"),
                "title":        str(r.get("title", "")),
                "content":      str(r.get("content", "")),
                "source":       f"eastmoney/{r.get('source_pub', 'em')}",
            })
        logger.info("eastmoney %s: %d news rows", sym, len(df))
        time.sleep(sleep_seconds)
    return _normalise(rows)


# ---------------------------------------------------------------------------
# 3. 财联社 7×24 wire — broad-market recent flash news
# ---------------------------------------------------------------------------
def fetch_news_cls(sleep_seconds: float = 1.0,
                   ak_module=None) -> pd.DataFrame:
    """
    Pull the latest 财联社 telegrams (market-wide, not per-stock).
    The downstream LLM (`01_llm_structure_events.py`) will assign
    `stock_id` if the title/content mentions a specific ticker.
    """
    ak = ak_module or _try_import_akshare()
    try:
        df = ak.stock_zh_a_alerts_cls()
    except Exception as exc:
        logger.warning("cls flash news failed: %s", exc)
        return _normalise([])
    if df is None or df.empty:
        return _normalise([])
    rename = {"时间": "publish_time", "标题": "title", "内容": "content"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "news_id":      _hash_id("cls", str(r.get("publish_time")), str(r.get("title", ""))),
            "stock_id":     "",   # market-wide; downstream may infer
            "publish_time": pd.to_datetime(r.get("publish_time"), errors="coerce"),
            "title":        str(r.get("title", "")),
            "content":      str(r.get("content", "")),
            "source":       "cls_telegram",
        })
    time.sleep(sleep_seconds)
    return _normalise(rows)


def merge_sources(*frames: pd.DataFrame) -> pd.DataFrame:
    """Concatenate news frames and de-duplicate by news_id."""
    non_empty = [f for f in frames if f is not None and not f.empty]
    if not non_empty:
        return _normalise([])
    out = pd.concat(non_empty, ignore_index=True)
    out = out.drop_duplicates(subset=["news_id"]).reset_index(drop=True)
    out = out.sort_values("publish_time").reset_index(drop=True)
    return out

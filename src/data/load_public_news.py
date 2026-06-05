"""
Module: src/data/load_public_news.py

Loaders for publicly available financial-news datasets, so the ELM-MA
pipeline can be benchmarked without scraping anything.

All datasets below are released under permissive licenses (CC-BY, Apache-2.0,
MIT, or research-only with citation requirement). You MUST cite them per
the upstream license — see `REFERENCES.md` §22.

Currently supported:

    FNSPID  — Financial News and Stock Price Integration Dataset
              https://github.com/Zdong104/FNSPID_Financial_News_Dataset
              ~29.7M news rows, US tickers + dates, Apache-2.0.
              Use `load_fnspid(path)`.

    Astock — A-share Multi-modal news dataset (3,600 stocks, 1.6M articles)
             https://github.com/JinanZou/Astock
             Research use only.
             Use `load_astock(path)`.

    Generic CSV/Parquet — `load_generic(path, column_map=...)` maps an
             arbitrary user CSV to the canonical schema.

Canonical schema produced by every loader:
    [news_id, stock_id, publish_time, title, content, source]
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from ..utils.logger import get_logger
from .fetch_news import CANONICAL_COLUMNS, _normalise

logger = get_logger("elm_ma.data.public_news")


def _make_id(*parts: str) -> str:
    return hashlib.sha1("||".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def _read_any(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix in (".csv", ".tsv"):
        sep = "\t" if p.suffix == ".tsv" else ","
        return pd.read_csv(p, sep=sep)
    if p.suffix in (".jsonl", ".ndjson"):
        return pd.read_json(p, lines=True)
    if p.suffix == ".json":
        return pd.read_json(p)
    raise ValueError(f"unsupported file extension: {p.suffix}")


# --------------------------------------------------------------------------
# FNSPID  (US tickers)
# --------------------------------------------------------------------------
def load_fnspid(path: str) -> pd.DataFrame:
    """FNSPID columns we use: `Date`, `Article_title`, `Stock_symbol`, `Url`, `Publisher`, `Article`.

    Example file: `FNSPID_2023.csv` or per-symbol parquet shards."""
    df = _read_any(path)
    rename = {
        "Date":          "publish_time",
        "date":          "publish_time",
        "Article_title": "title",
        "Stock_symbol":  "stock_id",
        "Url":           "url",
        "Publisher":     "source_pub",
        "Article":       "content",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if "title" not in df.columns:
        raise ValueError("FNSPID file missing `Article_title` column")
    df["publish_time"] = pd.to_datetime(df.get("publish_time"), errors="coerce")
    df["stock_id"]     = df.get("stock_id", "").astype(str)
    df["content"]      = df.get("content", df["title"]).fillna(df["title"])
    df["news_id"]      = [_make_id(r["stock_id"], str(r["publish_time"]), r["title"])
                          for _, r in df.iterrows()]
    df["source"]       = "fnspid/" + df.get("source_pub", pd.Series(["unknown"] * len(df))).fillna("unknown").astype(str)
    df = df[CANONICAL_COLUMNS]
    return _normalise(df.to_dict("records"))


# --------------------------------------------------------------------------
# Astock  (Chinese A-shares)
# --------------------------------------------------------------------------
def load_astock(path: str) -> pd.DataFrame:
    """Astock dataset by Zou et al. (2022). Columns vary by release; the loader
    is tolerant and maps the most common variants."""
    df = _read_any(path)
    rename = {
        "date":      "publish_time", "datetime": "publish_time",
        "code":      "stock_id",     "symbol":   "stock_id",
        "title":     "title",        "headline": "title",
        "content":   "content",      "body":     "content",
        "source":    "source_pub",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    df["publish_time"] = pd.to_datetime(df.get("publish_time"), errors="coerce")
    df["stock_id"]     = df.get("stock_id", "").astype(str).str.zfill(6)
    df["title"]        = df.get("title", "").astype(str)
    df["content"]      = df.get("content", df["title"]).fillna(df["title"])
    df["news_id"]      = [_make_id(r["stock_id"], str(r["publish_time"]), r["title"])
                          for _, r in df.iterrows()]
    df["source"]       = "astock/" + df.get("source_pub", pd.Series(["unknown"] * len(df))).fillna("unknown").astype(str)
    df = df[CANONICAL_COLUMNS]
    return _normalise(df.to_dict("records"))


# --------------------------------------------------------------------------
# Generic mapper
# --------------------------------------------------------------------------
def load_generic(path: str, column_map: Optional[Dict[str, str]] = None,
                 default_source: str = "user_provided") -> pd.DataFrame:
    """Map an arbitrary CSV/Parquet to the canonical schema.

    `column_map` example:
        {"日期": "publish_time", "代码": "stock_id", "标题": "title",
         "正文": "content", "来源": "source"}
    Missing fields are filled with sensible defaults; `content` falls back
    to `title` when absent.
    """
    df = _read_any(path)
    if column_map:
        df = df.rename(columns=column_map)
    df["publish_time"] = pd.to_datetime(df.get("publish_time"), errors="coerce")
    if "title" not in df.columns:
        raise ValueError("generic loader requires a `title` column after mapping")
    df["stock_id"] = df.get("stock_id", "").astype(str).str.zfill(6)
    df["content"]  = df.get("content", df["title"]).fillna(df["title"])
    df["source"]   = df.get("source", default_source).astype(str) if "source" in df.columns else default_source
    df["news_id"]  = [_make_id(r["stock_id"], str(r["publish_time"]), r["title"])
                      for _, r in df.iterrows()]
    cols = [c for c in CANONICAL_COLUMNS if c in df.columns]
    return _normalise(df[cols].to_dict("records"))

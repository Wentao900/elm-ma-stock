"""
scripts/00c_load_public_news.py

Convert a publicly available news dataset (FNSPID / Astock / arbitrary CSV)
into the canonical news parquet expected by `01_llm_structure_events.py`.

Use this when you do NOT want to scrape anything yourself and instead rely
on a research dataset that the upstream authors already published.

Usage:
    # FNSPID (US tickers, Apache-2.0)
    python scripts/00c_load_public_news.py --dataset fnspid \\
        --input  data/raw/news/public/fnspid_2023.parquet \\
        --output data/raw/news/news_raw.parquet

    # Astock (Chinese A-shares, research-only)
    python scripts/00c_load_public_news.py --dataset astock \\
        --input  data/raw/news/public/astock_news.parquet \\
        --output data/raw/news/news_raw.parquet

    # Generic CSV with --column_map JSON
    python scripts/00c_load_public_news.py --dataset generic \\
        --input  data/raw/news/public/my.csv \\
        --output data/raw/news/news_raw.parquet \\
        --column_map '{"日期":"publish_time","代码":"stock_id","标题":"title","正文":"content"}'
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json

from src.data.load_public_news import load_astock, load_fnspid, load_generic
from src.utils import get_logger, save_parquet

log = get_logger("scripts.00c_load_public_news")

LOADERS = {"fnspid": load_fnspid, "astock": load_astock}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["fnspid", "astock", "generic"])
    ap.add_argument("--input",   required=True)
    ap.add_argument("--output",  required=True)
    ap.add_argument("--column_map", default=None,
                    help="JSON dict mapping raw columns to canonical names "
                         "(only used with --dataset generic)")
    args = ap.parse_args()

    if args.dataset == "generic":
        cmap = json.loads(args.column_map) if args.column_map else None
        df = load_generic(args.input, column_map=cmap)
    else:
        df = LOADERS[args.dataset](args.input)

    save_parquet(df, args.output)
    log.info("%s → %s  (%d rows; %d unique stock_ids)",
             args.dataset, args.output, len(df),
             df["stock_id"].nunique() if not df.empty else 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

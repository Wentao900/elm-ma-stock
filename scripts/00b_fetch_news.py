"""
scripts/00b_fetch_news.py

Fetch announcements + news for the configured universe and write a single
parquet that matches the canonical schema expected by
`scripts/01_llm_structure_events.py`.

Sources (all free, accessed via akshare):
    1. 巨潮资讯 announcements (historical, recommended)
    2. 东方财富 per-stock news (recent only)
    3. 财联社 7×24 telegrams   (market-wide, off by default)

Usage:
    python scripts/00b_fetch_news.py --config configs/news.yaml \\
        --universe configs/universe.yaml
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from src.data.fetch_news import (
    fetch_announcements_cninfo, fetch_news_cls, fetch_news_em, merge_sources,
)
from src.data.universe import load_universe
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.00b_fetch_news")


def _resolve_universe(universe_cfg_path: str) -> list[str]:
    rows = load_universe(universe_cfg_path)
    log.info("loaded %d symbols from %s", len(rows), universe_cfg_path)
    return [r.symbol for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",   default="configs/news.yaml")
    ap.add_argument("--universe", default="configs/universe.yaml")
    ap.add_argument("--dry_run",  action="store_true",
                    help="only print what would be fetched")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    symbols = _resolve_universe(args.universe)
    sleep_s = float(cfg.get("sleep_seconds", 1.0))
    backends = cfg.get("backends", {})

    if args.dry_run:
        log.info("[DRY RUN] would fetch for %d symbols", len(symbols))
        for name, b in backends.items():
            if b.get("enabled"):
                log.info("  + %s", name)
        return 0

    frames = []
    raw_dir = Path(cfg["paths"]["raw_dir"])
    ensure_dir(raw_dir / ".keep")

    # ---------------- 1. cninfo announcements (historical) -------------------
    cnf = backends.get("cninfo_announcements", {})
    if cnf.get("enabled"):
        log.info("fetching 巨潮 announcements %s → %s …", cnf["start"], cnf["end"])
        df = fetch_announcements_cninfo(
            symbols, start=cnf["start"], end=cnf["end"],
            sleep_seconds=sleep_s,
            max_per_symbol=cnf.get("max_per_symbol"),
        )
        save_parquet(df, raw_dir / "cninfo_announcements.parquet")
        log.info("→ %d cninfo announcements", len(df))
        frames.append(df)

    # ---------------- 2. eastmoney per-stock news (recent) -------------------
    em = backends.get("eastmoney_news", {})
    if em.get("enabled"):
        log.info("fetching 东方财富 per-stock news (recent only) …")
        df = fetch_news_em(symbols, sleep_seconds=sleep_s)
        save_parquet(df, raw_dir / "eastmoney_news.parquet")
        log.info("→ %d eastmoney news rows", len(df))
        frames.append(df)

    # ---------------- 3. cls 7×24 telegrams ----------------------------------
    cls = backends.get("cls_telegram", {})
    if cls.get("enabled"):
        log.info("fetching 财联社 7×24 telegrams …")
        df = fetch_news_cls(sleep_seconds=sleep_s)
        save_parquet(df, raw_dir / "cls_telegrams.parquet")
        log.info("→ %d cls telegrams", len(df))
        frames.append(df)

    if not frames:
        log.warning("no backend enabled — nothing fetched")
        return 1

    merged = merge_sources(*frames)
    out_path = Path(cfg["paths"]["output"])
    save_parquet(merged, out_path)
    log.info("merged → %s (%d rows across %d sources)",
             out_path, len(merged), merged["source"].nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
scripts/00f_fetch_csi300_news.py

Resumable cninfo announcement fetch for the full CSI300 universe.
Writes data/raw/news_csi300/news_raw.parquet (separate from 17-stock news).

Usage:
    python scripts/00f_fetch_csi300_news.py
    python scripts/00f_fetch_csi300_news.py --dry_run
    python scripts/00f_fetch_csi300_news.py --max_symbols 10   # pilot
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

from src.data.csi300_universe import load_csi300_history, normalize_a_share_symbol, symbols_in_period
from src.data.fetch_news import fetch_announcements_cninfo_resumable
from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.00f_fetch_csi300_news")


def _load_symbol_file(path: Path) -> list[str]:
    symbols: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            token = line.split(",", 1)[0].strip()
            symbols.append(normalize_a_share_symbol(token))
    return sorted(set(symbols))


def _resolve_symbols(cfg: dict) -> list[str]:
    uni = cfg.get("universe", {})
    if uni.get("symbols"):
        symbols = [normalize_a_share_symbol(s) for s in uni["symbols"]]
        log.info("explicit CSI300 symbol list: %d symbols", len(symbols))
        return sorted(set(symbols))
    if uni.get("symbols_file"):
        symbols = _load_symbol_file(Path(uni["symbols_file"]))
        log.info("explicit CSI300 symbols from %s: %d symbols", uni["symbols_file"], len(symbols))
        return symbols
    if uni.get("mode") != "csi300":
        raise ValueError("news_csi300.yaml expects universe.mode=csi300")
    history = load_csi300_history(
        cache_path=Path(uni.get("history_cache", "data/raw/index/csi300_history.csv")),
    )
    symbols = symbols_in_period(
        history,
        uni.get("membership_start", "2015-01-01"),
        uni.get("membership_end", "2024-12-31"),
    )
    log.info("CSI300 membership %s–%s: %d symbols",
             uni.get("membership_start"), uni.get("membership_end"), len(symbols))
    return symbols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/news_csi300.yaml")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--max_symbols", type=int, default=None,
                    help="limit symbols (pilot / debug)")
    ap.add_argument("--symbols-file", default=None,
                    help="explicit symbol list file for subset experiments")
    ap.add_argument("--force", action="store_true",
                    help="re-fetch even if checkpoint marks symbol done")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    if args.symbols_file:
        cfg.setdefault("universe", {})["symbols_file"] = args.symbols_file
    symbols = _resolve_symbols(cfg)
    if args.max_symbols:
        symbols = symbols[: args.max_symbols]
        log.info("limited to first %d symbols", len(symbols))

    cnf = cfg.get("backends", {}).get("cninfo_announcements", {})
    if not cnf.get("enabled"):
        log.error("cninfo_announcements disabled in config")
        return 1

    paths = cfg["paths"]
    if args.dry_run:
        log.info("[DRY RUN] would fetch %d symbols, window %s–%s",
                 len(symbols), cnf["start"], cnf["end"])
        log.info("  output → %s", paths["output"])
        return 0

    if args.force:
        ckpt = Path(paths["checkpoint"])
        sym_dir = Path(paths["symbols_dir"])
        if ckpt.exists():
            ckpt.unlink()
        if sym_dir.exists():
            for p in sym_dir.glob("*.parquet"):
                p.unlink()

    ensure_dir(Path(paths["raw_dir"]) / ".keep")
    fetch_announcements_cninfo_resumable(
        symbols,
        start=cnf["start"],
        end=cnf["end"],
        checkpoint_path=paths["checkpoint"],
        symbols_dir=paths["symbols_dir"],
        output_path=paths["output"],
        sleep_seconds=float(cfg.get("sleep_seconds", 1.0)),
        max_per_symbol=cnf.get("max_per_symbol"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

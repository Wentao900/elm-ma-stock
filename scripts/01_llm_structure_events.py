"""
scripts/01_llm_structure_events.py

LLM event structuring (spec §6.1). Reads a raw news parquet with columns
[news_id, stock_id, publish_time, title, content, source], emits an
event_table_llm.parquet validated by the Pydantic schema.

Falls back to rule-based structuring when LLM_API_KEY is missing or invalid
(see `configs/llm.yaml: allow_rule_fallback`).
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import os
from pathlib import Path

import pandas as pd

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except ImportError:
    pass

from src.llm import EventStructurer, LLMClient
from src.llm.chunk_writer import (
    append_chunk,
    chunk_dir_for,
    count_chunk_rows,
    ids_sidecar_for,
    list_chunks,
    load_done_ids,
    merge_chunks,
    migrate_legacy_output,
)
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.01_llm_structure_events")


def _run_batched(structurer: EventStructurer, df: pd.DataFrame, out_path: Path,
                 batch_size: int, max_rows: int | None) -> int:
    chunk_dir = chunk_dir_for(out_path)
    ids_path = ids_sidecar_for(out_path)
    migrate_legacy_output(out_path, chunk_dir, ids_path)
    batch_idx = len(list_chunks(chunk_dir))
    total_done = count_chunk_rows(chunk_dir)

    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start:start + batch_size]
        log.info("batch %d–%d / %d (checkpoint rows=%d)",
                 start, start + len(chunk), len(df), total_done)
        events_chunk = structurer.structure_frame(chunk, max_rows=max_rows)
        append_chunk(events_chunk, chunk_dir, batch_idx, ids_path)
        batch_idx += 1
        total_done += len(events_chunk)
        log.info("wrote chunk %s (%d rows, cumulative=%d)",
                 batch_idx - 1, len(events_chunk), total_done)

    merge_chunks(chunk_dir, out_path)
    return total_done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="raw news parquet")
    ap.add_argument("--output", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--config", default="configs/llm.yaml")
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None,
                    help="concurrent LLM calls (overrides llm.yaml max_workers)")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="process news in batches (chunk checkpoint)")
    ap.add_argument("--resume", action="store_true",
                    help="skip news_id already checkpointed")
    ap.add_argument("--hybrid-rules", action="store_true",
                    help="title-rule fast path for cninfo (skip LLM when confident)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    cache_path = args.cache or cfg.get("cache_path")
    if cache_path:
        ensure_dir(Path(cache_path))

    model = cfg.get("model_override") or os.environ.get(
        cfg["model_env"], cfg.get("default_model", "qwen-plus"))
    client = LLMClient(
        model=model,
        base_url=os.environ.get(cfg["base_url_env"]),
        api_key=os.environ.get(cfg["api_key_env"]),
        temperature=cfg.get("temperature", 0.0),
        max_tokens=cfg.get("max_tokens", 1024),
        request_timeout=cfg.get("request_timeout", 60),
        max_retries=cfg.get("max_retries", 3),
        retry_backoff=cfg.get("retry_backoff", 2.0),
        cache_path=cache_path,
        response_format=cfg.get("response_format", "json_object"),
        max_inflight=cfg.get("max_inflight"),
    )
    log.info("LLM model=%s max_tokens=%s max_inflight=%s",
             model, cfg.get("max_tokens"), cfg.get("max_inflight"))
    if client.is_offline:
        log.warning("LLM API key missing — running rule-based fallback "
                    "(set LLM_API_KEY in .env to enable real LLM).")

    structurer = EventStructurer(
        llm_client=client,
        allow_rule_fallback=bool(cfg.get("allow_rule_fallback", True)),
        error_log_path=cfg.get("error_log"),
        max_workers=int(args.workers if args.workers is not None else cfg.get("max_workers", 1)),
        hybrid_cninfo_rules=bool(args.hybrid_rules or cfg.get("hybrid_cninfo_rules", False)),
    )
    if structurer.hybrid_cninfo_rules:
        log.info("hybrid cninfo rules enabled — high-confidence titles skip LLM")
    if structurer.max_workers > 1:
        log.info("concurrent LLM structuring: max_workers=%d", structurer.max_workers)

    src = Path(args.input)
    if not src.exists():
        log.error("input parquet missing: %s", src)
        log.error("expected schema: news_id, stock_id, publish_time, title, content, source")
        return 2
    df = pd.read_parquet(src)
    log.info("loaded %d raw news rows", len(df))

    out_path = Path(args.output)
    ensure_dir(out_path.parent)

    if args.resume:
        chunk_dir = chunk_dir_for(out_path)
        ids_path = ids_sidecar_for(out_path)
        migrate_legacy_output(out_path, chunk_dir, ids_path)
        done = load_done_ids(out_path, chunk_dir, ids_path)
        before = len(df)
        df = df[~df["news_id"].astype(str).isin(done)].reset_index(drop=True)
        log.info("resume: skipping %d already structured rows (%d remaining)",
                 before - len(df), len(df))
        if df.empty:
            merge_chunks(chunk_dir, out_path)
            log.info("nothing left to structure; merged %d rows → %s",
                     count_chunk_rows(chunk_dir), out_path)
            return 0

    batch_size = args.batch_size
    if batch_size is None or batch_size <= 0 or len(df) <= batch_size:
        events = structurer.structure_frame(df, max_rows=args.max_rows)
        if args.resume:
            chunk_dir = chunk_dir_for(out_path)
            ids_path = ids_sidecar_for(out_path)
            migrate_legacy_output(out_path, chunk_dir, ids_path)
            append_chunk(events, chunk_dir, len(list_chunks(chunk_dir)), ids_path)
            merge_chunks(chunk_dir, out_path)
        else:
            save_parquet(events, args.output)
        log.info("wrote %d structured events → %s", len(events), args.output)
        return 0

    total = _run_batched(structurer, df, out_path, batch_size, args.max_rows)
    log.info("wrote %d structured events → %s", total, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Chunk-based checkpoint writer for large LLM structuring runs.

Avoids O(n²) re-read/rewrite of the full output parquet on every batch.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ..utils.logger import get_logger
from ..utils import save_parquet

log = get_logger("elm_ma.llm.chunk_writer")


def chunk_dir_for(output: Path) -> Path:
    return output.parent / f".{output.stem}_chunks"


def ids_sidecar_for(output: Path) -> Path:
    return output.parent / f".{output.stem}_done_ids.parquet"


def list_chunks(chunk_dir: Path) -> list[Path]:
    return sorted(chunk_dir.glob("chunk_*.parquet"))


def count_chunk_rows(chunk_dir: Path) -> int:
    total = 0
    for p in list_chunks(chunk_dir):
        total += len(pd.read_parquet(p, columns=["news_id"]))
    return total


def load_done_ids(output: Path, chunk_dir: Path, ids_path: Path) -> set[str]:
    if ids_path.exists():
        return set(pd.read_parquet(ids_path)["news_id"].astype(str))
    done: set[str] = set()
    for p in list_chunks(chunk_dir):
        done.update(pd.read_parquet(p, columns=["news_id"])["news_id"].astype(str))
    if output.exists():
        done.update(pd.read_parquet(output, columns=["news_id"])["news_id"].astype(str))
    return done


def migrate_legacy_output(output: Path, chunk_dir: Path, ids_path: Path) -> int:
    """Move monolithic checkpoint into chunk_000000 + ids sidecar."""
    if not output.exists():
        return 0
    chunk_dir.mkdir(parents=True, exist_ok=True)
    if list_chunks(chunk_dir):
        return count_chunk_rows(chunk_dir)
    df = pd.read_parquet(output)
    if df.empty:
        return 0
    chunk_path = chunk_dir / "chunk_000000.parquet"
    save_parquet(df, chunk_path)
    df[["news_id"]].astype({"news_id": str}).drop_duplicates().to_parquet(ids_path, index=False)
    backup = output.with_suffix(output.suffix + ".bak")
    output.replace(backup)
    log.info("migrated %d rows → %s (backup %s)", len(df), chunk_path, backup)
    return len(df)


def append_chunk(events: pd.DataFrame, chunk_dir: Path, batch_idx: int,
                 ids_path: Path) -> Path:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_path = chunk_dir / f"chunk_{batch_idx:06d}.parquet"
    save_parquet(events, chunk_path)
    new_ids = events[["news_id"]].astype({"news_id": str})
    if ids_path.exists():
        merged = pd.concat([pd.read_parquet(ids_path), new_ids], ignore_index=True)
        merged = merged.drop_duplicates(subset=["news_id"], keep="last")
    else:
        merged = new_ids.drop_duplicates(subset=["news_id"])
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(ids_path, index=False)
    return chunk_path


def merge_chunks(chunk_dir: Path, output: Path,
                 extra_parts: Iterable[Path] = ()) -> pd.DataFrame:
    files = list_chunks(chunk_dir) + sorted(extra_parts)
    if not files:
        return pd.DataFrame()
    parts = [pd.read_parquet(p) for p in files]
    merged = pd.concat(parts, ignore_index=True)
    merged = merged.drop_duplicates(subset=["news_id"], keep="last")
    save_parquet(merged, output)
    log.info("merged %d chunks → %s (%d rows)", len(files), output, len(merged))
    return merged

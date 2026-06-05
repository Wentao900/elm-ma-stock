"""Tests for chunk-based LLM checkpoint writer."""
from __future__ import annotations

import pandas as pd

from src.llm.chunk_writer import (
    append_chunk,
    chunk_dir_for,
    count_chunk_rows,
    ids_sidecar_for,
    load_done_ids,
    merge_chunks,
    migrate_legacy_output,
)


def _events(n: int, prefix: str = "a") -> pd.DataFrame:
    return pd.DataFrame({
        "news_id": [f"{prefix}{i}" for i in range(n)],
        "stock_id": ["600519"] * n,
        "publish_time": ["2024-01-01"] * n,
        "event_type": ["other"] * n,
        "event_summary": ["x"] * n,
        "sentiment": ["neutral"] * n,
        "impact_direction": ["neutral"] * n,
        "impact_horizon": ["short_1_3d"] * n,
        "relevance_score": [0.1] * n,
        "importance_score": [0.1] * n,
        "confidence": [0.1] * n,
        "affected_entities": [[] for _ in range(n)],
        "evidence_span": [""] * n,
    })


def test_migrate_and_append_chunks(tmp_path):
    out = tmp_path / "events.parquet"
    _events(3, "old").to_parquet(out, index=False)

    chunk_dir = chunk_dir_for(out)
    ids_path = ids_sidecar_for(out)
    n = migrate_legacy_output(out, chunk_dir, ids_path)
    assert n == 3
    assert not out.exists()
    assert count_chunk_rows(chunk_dir) == 3

    append_chunk(_events(2, "new"), chunk_dir, 1, ids_path)
    assert count_chunk_rows(chunk_dir) == 5
    done = load_done_ids(out, chunk_dir, ids_path)
    assert len(done) == 5

    merged = merge_chunks(chunk_dir, out)
    assert len(merged) == 5
    assert out.exists()

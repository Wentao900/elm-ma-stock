"""Concurrent JsonlCache + EventStructurer smoke test (no network)."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.llm.event_structurer import EventStructurer
from src.utils.cache import JsonlCache


def test_jsonl_cache_thread_safe(tmp_path):
    cache = JsonlCache(tmp_path / "c.jsonl")

    def _writer(i: int):
        cache.put(f"k{i}", {"text": f"v{i}"})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_writer, range(40)))
    assert len(cache) == 40


def test_concurrent_structurer_offline():
    df = pd.DataFrame([
        {"news_id": f"n{i}", "stock_id": "600519", "publish_time": "2024-01-01",
         "title": f"业绩公告{i}", "content": "净利润增长", "source": "test"}
        for i in range(20)
    ])
    s = EventStructurer(llm_client=None, allow_rule_fallback=True, max_workers=8)
    out = s.structure_frame(df)
    assert len(out) == 20
    assert out["news_id"].tolist() == [f"n{i}" for i in range(20)]

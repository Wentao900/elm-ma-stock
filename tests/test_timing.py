"""V3: latency registry + timed context manager."""
from __future__ import annotations

import time

from src.utils.timing import (
    LatencyRegistry, dump_latency_records, load_latency_records, timed,
)


def test_timed_records_into_registry():
    reg = LatencyRegistry()
    with timed("stage_a", {"foo": "bar"}, registry=reg):
        time.sleep(0.01)
    with timed("stage_a", registry=reg):
        time.sleep(0.005)
    with timed("stage_b", registry=reg):
        pass

    assert len(reg.records) == 3
    summary = reg.summary()
    assert summary["stage_a"]["count"] == 2
    assert summary["stage_b"]["count"] == 1
    assert summary["stage_a"]["mean_ms"] > 0
    # metadata preserved
    assert reg.records[0].metadata == {"foo": "bar"}


def test_timed_disabled():
    reg = LatencyRegistry()
    reg.enable(False)
    with timed("stage", registry=reg):
        pass
    assert reg.records == []


def test_dump_and_load_round_trip(tmp_path):
    reg = LatencyRegistry()
    with timed("s", registry=reg):
        time.sleep(0.001)
    out = tmp_path / "latency.json"
    dump_latency_records(str(out), registry=reg)
    payload = load_latency_records(str(out))
    assert payload["n_total"] == 1
    assert "s" in payload["summary"]

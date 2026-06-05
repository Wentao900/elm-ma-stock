"""V3: latency report aggregation."""
from __future__ import annotations

from src.eval.latency_metrics import latency_report
from src.utils.timing import LatencyRegistry, dump_latency_records, timed


def test_latency_report_summarises_stages(tmp_path):
    reg = LatencyRegistry()
    with timed("multi_agent_decision", registry=reg):
        with timed("agent_numerical_agent", registry=reg):
            pass
    with timed("multi_agent_decision", registry=reg):
        pass
    reg.add("llm_call", 250.0, {"prompt_tokens": 100, "completion_tokens": 50})
    reg.add("llm_call", 350.0, {"prompt_tokens": 200, "completion_tokens": 100})
    reg.add("llm_cache_hit", 0.0, {})

    out = tmp_path / "latency.json"
    dump_latency_records(str(out), registry=reg)

    rep = latency_report(str(out),
                         price_per_1k_prompt_tokens_usd=0.002,
                         price_per_1k_completion_tokens_usd=0.006)
    assert rep["per_stage"]["multi_agent_decision"]["count"] == 2
    assert rep["per_decision"]["count"] == 2
    assert rep["llm_throughput"]["prompt_tokens"] == 300
    assert rep["llm_throughput"]["completion_tokens"] == 150
    assert rep["cost_usd"]["prompt_cost_usd"] > 0
    assert rep["cost_usd"]["completion_cost_usd"] > 0
    assert rep["cost_usd"]["total_cost_usd"] > 0
    assert rep["cost_usd"]["cache_hits"] == 1
    assert rep["cost_usd"]["live_calls"] == 2

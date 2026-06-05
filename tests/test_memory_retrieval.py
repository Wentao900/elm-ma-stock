import numpy as np
import pandas as pd
import pytest

from src.memory.retrieve_cases import retrieve_similar_cases


def _toy_bank() -> pd.DataFrame:
    rows = []
    for i in range(10):
        rows.append({
            "event_id": f"E{i}",
            "instrument": "X",
            "publish_date": pd.Timestamp("2022-01-01") + pd.Timedelta(days=i),
            "anchor_date":  pd.Timestamp("2022-01-01") + pd.Timedelta(days=i),
            "event_type": "earnings" if i < 5 else "regulation",
            "impact_direction": "bullish" if i < 5 else "bearish",
            "impact_horizon": "short_1_3d",
            "relevance_score": 0.7, "importance_score": 0.6, "confidence": 0.8,
            "realised_ret_5d": 0.03 if i < 5 else -0.03,
            "pattern_vec": [0.0, 0.01, 0.02, 0.01, 0.0, -0.01, -0.02, -0.01, 0.0, 0.01],
            "state_vol": 0.02, "state_rsi": 50.0, "state_ret20": 0.01,
        })
    return pd.DataFrame(rows)


def test_retrieval_returns_topk_and_signs_correctly():
    bank = _toy_bank()
    res = retrieve_similar_cases(
        memory_bank=bank,
        query_event={"event_type": "earnings", "impact_direction": "bullish",
                     "impact_horizon": "short_1_3d"},
        query_pattern=[0.0, 0.01, 0.02, 0.01, 0.0, -0.01, -0.02, -0.01, 0.0, 0.01],
        query_state={"state_vol": 0.02, "state_rsi": 50.0, "state_ret20": 0.01},
        top_k=5, horizon_days=5,
    )
    assert len(res.matches) == 5
    assert res.memory_signal > 0


def test_retrieval_as_of_filters_future_events():
    bank = _toy_bank()
    res = retrieve_similar_cases(
        memory_bank=bank,
        query_event={"event_type": "earnings", "impact_direction": "bullish",
                     "impact_horizon": "short_1_3d"},
        query_pattern=[0.0] * 10,
        query_state={"state_vol": 0.02, "state_rsi": 50.0, "state_ret20": 0.01},
        top_k=10, horizon_days=5,
        as_of=pd.Timestamp("2022-01-03"),
    )
    if not res.matches.empty:
        assert (pd.to_datetime(res.matches["publish_date"]) < pd.Timestamp("2022-01-03")).all()


def test_retrieval_empty_bank():
    res = retrieve_similar_cases(
        memory_bank=pd.DataFrame(),
        query_event={"event_type": "earnings", "impact_direction": "bullish",
                     "impact_horizon": "short_1_3d"},
        query_pattern=[0.0] * 10,
        query_state={"state_vol": 0.02, "state_rsi": 50.0, "state_ret20": 0.01},
        top_k=5, horizon_days=5,
    )
    assert res.matches.empty
    assert res.memory_signal == 0.0

import numpy as np
import pandas as pd
import pytest

from src.memory.retrieve_cases import MemoryScoringConfig, retrieve_similar_cases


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


def test_time_decay_prefers_recent_equal_case():
    bank = pd.DataFrame([
        {
            "event_id": "old", "instrument": "X",
            "publish_date": pd.Timestamp("2021-01-01"),
            "event_type": "earnings", "impact_direction": "bullish",
            "impact_horizon": "short_1_3d", "realised_ret_5d": 0.02,
            "pattern_vec": [0.0] * 10,
            "state_vol": 0.02, "state_rsi": 50.0, "state_ret20": 0.01,
        },
        {
            "event_id": "recent", "instrument": "X",
            "publish_date": pd.Timestamp("2022-12-01"),
            "event_type": "earnings", "impact_direction": "bullish",
            "impact_horizon": "short_1_3d", "realised_ret_5d": 0.02,
            "pattern_vec": [0.0] * 10,
            "state_vol": 0.02, "state_rsi": 50.0, "state_ret20": 0.01,
        },
    ])
    res = retrieve_similar_cases(
        memory_bank=bank,
        query_event={"event_type": "earnings", "impact_direction": "bullish"},
        query_pattern=[0.0] * 10,
        query_state={"state_vol": 0.02, "state_rsi": 50.0, "state_ret20": 0.01},
        top_k=1, horizon_days=5,
        as_of=pd.Timestamp("2023-01-01"),
        scoring_config=MemoryScoringConfig(time_decay_enable=True, time_decay_half_life_days=180),
    )
    assert res.matches.iloc[0]["event_id"] == "recent"
    assert "mean_time_decay" in res.diagnostics


def test_context_factors_are_recorded_for_sector_and_regime():
    bank = _toy_bank()
    bank["sector"] = ["finance"] * 5 + ["energy"] * 5
    bank["market_regime"] = ["bull"] * 5 + ["bear"] * 5
    res = retrieve_similar_cases(
        memory_bank=bank,
        query_event={"event_type": "earnings", "impact_direction": "bullish"},
        query_pattern=[0.0] * 10,
        query_state={"state_vol": 0.02, "state_rsi": 50.0, "state_ret20": 0.01},
        top_k=5, horizon_days=5,
        scoring_config=MemoryScoringConfig(enable_sector=True, enable_regime=True),
        query_context={"sector": "finance", "market_regime": "bull"},
    )
    assert (res.matches["sector_factor"] > 1.0).all()
    assert (res.matches["regime_factor"] > 1.0).all()
    assert res.diagnostics["same_sector_share"] == 1.0
    assert res.diagnostics["same_regime_share"] == 1.0


def test_robust_outcome_reports_dispersion_and_effective_n():
    bank = _toy_bank()
    bank.loc[0, "realised_ret_5d"] = 1.0
    res = retrieve_similar_cases(
        memory_bank=bank,
        query_event={"event_type": "earnings", "impact_direction": "bullish"},
        query_pattern=[0.0] * 10,
        query_state={"state_vol": 0.02, "state_rsi": 50.0, "state_ret20": 0.01},
        top_k=5, horizon_days=5,
        scoring_config=MemoryScoringConfig(outcome_method="weighted_robust"),
    )
    assert res.memory_signal > 0
    assert res.diagnostics["return_dispersion"] >= 0.0
    assert res.diagnostics["effective_n"] > 0.0

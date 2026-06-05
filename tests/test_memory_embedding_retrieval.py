"""V2: retrieval with EmbeddingIndex replaces the rule-based EventSim."""
import numpy as np
import pandas as pd

from src.memory.embedding_index import EmbeddingIndex
from src.memory.retrieve_cases import retrieve_similar_cases


def _bank():
    return pd.DataFrame([
        {"event_id": "E0", "publish_date": pd.Timestamp("2022-01-01"),
         "event_type": "earnings",   "impact_direction": "bullish",
         "impact_horizon": "short_1_3d",
         "realised_ret_5d": 0.02,
         "pattern_vec": [0.0] * 10,
         "state_vol": 0.01, "state_rsi": 50, "state_ret20": 0.0},
        {"event_id": "E1", "publish_date": pd.Timestamp("2022-01-02"),
         "event_type": "regulation", "impact_direction": "bearish",
         "impact_horizon": "short_1_3d",
         "realised_ret_5d": -0.02,
         "pattern_vec": [0.0] * 10,
         "state_vol": 0.01, "state_rsi": 50, "state_ret20": 0.0},
        {"event_id": "E2", "publish_date": pd.Timestamp("2022-01-03"),
         "event_type": "earnings",   "impact_direction": "bullish",
         "impact_horizon": "short_1_3d",
         "realised_ret_5d": 0.03,
         "pattern_vec": [0.0] * 10,
         "state_vol": 0.01, "state_rsi": 50, "state_ret20": 0.0},
    ])


def test_embedding_retrieval_picks_embedded_neighbours():
    bank = _bank()
    # Embeddings: E0 and E2 are nearly identical; E1 is orthogonal.
    M = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.95, 0.31, 0.0, 0.0],
    ], dtype=np.float32)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    idx = EmbeddingIndex(M)
    q = M[0]                       # query close to E0 / E2 but not E1
    res = retrieve_similar_cases(
        memory_bank=bank,
        query_event={"event_type": "earnings", "impact_direction": "bullish",
                     "impact_horizon": "short_1_3d"},
        query_pattern=[0.0] * 10,
        query_state={"state_vol": 0.01, "state_rsi": 50, "state_ret20": 0.0},
        top_k=2, horizon_days=5,
        embedding_index=idx,
        query_embedding=q,
    )
    assert not res.matches.empty
    chosen = set(res.matches["event_id"].tolist())
    assert "E1" not in chosen          # bearish regulation is far away in the index
    assert res.memory_signal > 0       # E0 / E2 both bullish


def test_embedding_retrieval_respects_as_of():
    bank = _bank()
    M = np.eye(3, dtype=np.float32)
    idx = EmbeddingIndex(M)
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    res = retrieve_similar_cases(
        memory_bank=bank,
        query_event={"event_type": "earnings", "impact_direction": "bullish",
                     "impact_horizon": "short_1_3d"},
        query_pattern=[0.0] * 10,
        query_state={"state_vol": 0.01, "state_rsi": 50, "state_ret20": 0.0},
        top_k=3, horizon_days=5,
        embedding_index=idx, query_embedding=q,
        as_of=pd.Timestamp("2022-01-02"),    # exclude E1 (== 2022-01-02) and E2
    )
    if not res.matches.empty:
        assert "E2" not in set(res.matches["event_id"].tolist())

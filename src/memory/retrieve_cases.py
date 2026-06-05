"""
Module: src/memory/retrieve_cases.py

Implements the memory-retrieval scoring of spec §6.2.4:

    MemoryScore = α · EventSim + β · PatternSim + γ · StateSim

V1 behaviour (rule-based EventSim) is preserved as the default. When the
caller passes `embedding_index` and `query_embedding`, V2 replaces EventSim
with the cosine similarity computed by `EmbeddingIndex` — providing real
semantic similarity over event text.

PatternSim is the cosine similarity between the 10-day close-pattern vectors.
StateSim is 1 - normalised L2 distance between the (vol, rsi, ret20) state
vectors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .embedding_index import EmbeddingIndex


@dataclass
class MemoryRetrievalResult:
    matches: pd.DataFrame
    memory_signal: float           # in [-1, 1]
    confidence: float              # in [0, 1]
    expected_horizon_days: float   # weighted mean of horizon priors
    explanation: str


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if va.size == 0 or vb.size == 0 or va.shape != vb.shape:
        return 0.0
    na = np.linalg.norm(va)
    nb = np.linalg.norm(vb)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


def _state_sim(a_row: pd.Series, b_state: dict) -> float:
    va = np.array([a_row.get("state_vol", 0.0),
                   a_row.get("state_rsi", 50.0) / 100.0,
                   a_row.get("state_ret20", 0.0)], dtype=float)
    vb = np.array([b_state.get("state_vol", 0.0),
                   b_state.get("state_rsi", 50.0) / 100.0,
                   b_state.get("state_ret20", 0.0)], dtype=float)
    dist = float(np.linalg.norm(va - vb))
    return float(np.exp(-dist))


_HORIZON_DAYS = {
    "intraday":     1.0,
    "short_1_3d":   2.0,
    "mid_4_10d":    7.0,
    "long_10d_plus": 15.0,
    "unclear":      5.0,
}


def retrieve_similar_cases(
    memory_bank: pd.DataFrame,
    query_event: dict,
    query_pattern: Sequence[float],
    query_state: dict,
    top_k: int = 10,
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
    horizon_days: int = 5,
    as_of: pd.Timestamp | None = None,
    embedding_index: Optional[EmbeddingIndex] = None,
    query_embedding: Optional[np.ndarray] = None,
) -> MemoryRetrievalResult:
    """Retrieve up to `top_k` historical cases scored by spec §6.2.4.

    `as_of` (if provided) restricts the bank to events whose `publish_date < as_of`,
    so the retrieval itself cannot leak future information.

    V2 upgrade: if `embedding_index` and `query_embedding` are provided, EventSim
    is replaced by the cosine similarity between query and bank embeddings.
    The embedding index MUST be aligned with `memory_bank.reset_index(drop=True)`.
    """
    if memory_bank is None or memory_bank.empty:
        return MemoryRetrievalResult(
            matches=pd.DataFrame(), memory_signal=0.0, confidence=0.0,
            expected_horizon_days=horizon_days, explanation="empty memory bank",
        )

    bank = memory_bank.reset_index(drop=True).copy()
    n_full = len(bank)

    # ----- as-of mask (no future events) -----
    if as_of is not None and "publish_date" in bank.columns:
        as_of_ts = pd.Timestamp(as_of)
        keep_mask = pd.to_datetime(bank["publish_date"]).values < np.datetime64(as_of_ts)
    else:
        keep_mask = np.ones(n_full, dtype=bool)

    if not keep_mask.any():
        return MemoryRetrievalResult(
            matches=pd.DataFrame(), memory_signal=0.0, confidence=0.0,
            expected_horizon_days=horizon_days,
            explanation="no historical data before as_of",
        )

    # ----- EventSim -----
    if embedding_index is not None and query_embedding is not None:
        if embedding_index.n != n_full:
            raise ValueError(
                f"embedding_index size {embedding_index.n} != memory_bank size {n_full}"
            )
        hits = embedding_index.search(query_embedding,
                                      top_k=min(max(top_k * 5, 20), n_full),
                                      allow_mask=keep_mask)
        idx_arr = np.array([h.idx for h in hits], dtype=int)
        sim_arr = np.array([max(h.score, 0.0) for h in hits], dtype=float)  # clip neg→0
        if len(idx_arr) == 0:
            return MemoryRetrievalResult(
                matches=pd.DataFrame(), memory_signal=0.0, confidence=0.0,
                expected_horizon_days=horizon_days, explanation="no embedding hits",
            )
        bank = bank.iloc[idx_arr].copy().reset_index(drop=True)
        bank["event_sim"] = sim_arr
    else:
        bank = bank[keep_mask].copy().reset_index(drop=True)
        q_type = query_event.get("event_type")
        q_dir = query_event.get("impact_direction")

        def _rule_event_sim(row: pd.Series) -> float:
            if row.get("event_type") == q_type and row.get("impact_direction") == q_dir:
                return 1.0
            if row.get("event_type") == q_type:
                return 0.5
            return 0.0

        bank["event_sim"] = bank.apply(_rule_event_sim, axis=1)

    # ----- PatternSim + StateSim -----
    bank["pattern_sim"] = bank["pattern_vec"].apply(lambda v: _cosine(v, query_pattern))
    bank["state_sim"]   = bank.apply(lambda r: _state_sim(r, query_state), axis=1)
    bank["memory_score"] = (alpha * bank["event_sim"]
                            + beta  * bank["pattern_sim"]
                            + gamma * bank["state_sim"])

    top = bank.sort_values("memory_score", ascending=False).head(top_k).reset_index(drop=True)
    if top.empty:
        return MemoryRetrievalResult(
            matches=top, memory_signal=0.0, confidence=0.0,
            expected_horizon_days=horizon_days, explanation="no matches",
        )
    target_col = f"realised_ret_{horizon_days}d"
    if target_col in top.columns:
        rets = top[target_col].dropna().astype(float)
        if not rets.empty:
            mean_ret = float(rets.mean())
            sign_consistency = float(((rets > 0).sum() - (rets < 0).sum()) / len(rets))
            signal = float(np.clip(np.sign(mean_ret) * abs(sign_consistency), -1.0, 1.0))
            confidence = float(np.clip(top["memory_score"].mean(), 0.0, 1.0))
        else:
            signal, confidence = 0.0, 0.0
    else:
        signal, confidence = 0.0, 0.0
    horizon_prior = np.mean([
        _HORIZON_DAYS.get(h, 5.0) for h in top["impact_horizon"].tolist()
    ])
    backend = "embedding" if embedding_index is not None and query_embedding is not None else "rule"
    return MemoryRetrievalResult(
        matches=top,
        memory_signal=signal,
        confidence=confidence,
        expected_horizon_days=float(horizon_prior),
        explanation=f"[{backend}] top{len(top)} memory_score mean={top['memory_score'].mean():.3f}",
    )

"""
Module: src/agents/memory_lag_agent.py

Memory-Lag Agent (spec §6.2.4 + §16.2 V2 upgrades).

V1: rule-based EventSim, hard-coded horizon prior from `impact_horizon` enum.
V2: optional embedding-based EventSim and learned lag-horizon prediction
    from `LagClassifier`. Both V1 fields are preserved as fall-back, so the
    runner works whether or not V2 artefacts are present on disk.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ..memory.embedding_index import EmbeddingIndex
from ..memory.retrieve_cases import MemoryScoringConfig, retrieve_similar_cases
from .base_agent import BaseAgent
from .lag_classifier import LAG_TO_HORIZON_DAYS, LagClassifier


class MemoryLagAgent(BaseAgent):
    evidence_type = "memory"

    def __init__(self, name: str = "memory_lag", weight: float = 1.0,
                 top_k: int = 10, alpha: float = 0.5, beta: float = 0.3,
                 gamma: float = 0.2, horizon_days: int = 5,
                 lag_classifier: Optional[LagClassifier] = None,
                 use_predicted_horizon: bool = True,
                 scoring_config: Optional[MemoryScoringConfig] = None):
        super().__init__(name=name, weight=weight)
        self.top_k = int(top_k)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.horizon_days = int(horizon_days)
        self.lag_classifier = lag_classifier
        self.use_predicted_horizon = bool(use_predicted_horizon)
        self.scoring_config = scoring_config
        self._embedding_cache: dict[str, np.ndarray] = {}

    def _query_embedding(self, context: Dict[str, Any], top_event: pd.Series) -> Optional[np.ndarray]:
        embedder = context.get("event_embedder")
        if embedder is None:
            return None
        cache_key = str(top_event.get("news_id") or top_event.get("event_id") or "")
        if cache_key and cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]
        text = " ".join([
            str(top_event.get("event_summary", "") or ""),
            str(top_event.get("evidence_span", "") or ""),
        ]).strip()
        if not text:
            return None
        try:
            vec = embedder.encode([text])
        except Exception:
            return None
        out = vec[0] if vec.shape[0] > 0 else None
        if cache_key and out is not None:
            self._embedding_cache[cache_key] = out
        return out

    def analyse(self, sample_row: Dict[str, Any], context: Dict[str, Any]):
        memory_bank: pd.DataFrame = context.get("memory_bank", pd.DataFrame())
        events: pd.DataFrame = context.get("events_today", pd.DataFrame())
        embedding_index: Optional[EmbeddingIndex] = context.get("embedding_index")

        if memory_bank is None or memory_bank.empty:
            return self._wrap(score=0.0, confidence=0.1, explanation="empty memory bank")
        if events is None or events.empty:
            return self._wrap(score=0.0, confidence=0.1, explanation="no events to query")

        importance = pd.to_numeric(events.get("importance_score", 0.0), errors="coerce").fillna(0.0).to_numpy()
        confidence = pd.to_numeric(events.get("confidence", 0.0), errors="coerce").fillna(0.0).to_numpy()
        top_event = events.iloc[int(np.argmax(importance * 1_000_000.0 + confidence))]
        query_event = {
            "event_type":       top_event.get("event_type", "other"),
            "impact_direction": top_event.get("impact_direction", "uncertain"),
            "impact_horizon":   top_event.get("impact_horizon", "unclear"),
        }
        query_pattern = context.get("query_pattern", [0.0] * 10)
        query_state = context.get("query_state", {"state_vol": 0.0, "state_rsi": 50.0, "state_ret20": 0.0})
        as_of = context.get("sample_date")

        # V2: optional embedding query
        q_emb = self._query_embedding(context, top_event)
        if q_emb is not None and embedding_index is not None and q_emb.shape[0] != embedding_index.dim:
            q_emb = None

        res = retrieve_similar_cases(
            memory_bank=memory_bank,
            query_event=query_event,
            query_pattern=query_pattern,
            query_state=query_state,
            top_k=self.top_k,
            alpha=self.alpha, beta=self.beta, gamma=self.gamma,
            horizon_days=self.horizon_days,
            as_of=as_of,
            embedding_index=embedding_index,
            query_embedding=q_emb,
            publish_ns=context.get("memory_publish_ns"),
            scoring_config=self.scoring_config,
            query_context=context.get("query_context"),
        )

        # V2: optional learned lag horizon
        predicted_horizon_days: Optional[float] = None
        predicted_label: Optional[str] = None
        if self.use_predicted_horizon and self.lag_classifier is not None:
            single = top_event.to_frame().T.copy()
            for k, v in query_state.items():
                single[k] = v
            try:
                exp = float(self.lag_classifier.expected_horizon_days(single)[0])
                predicted_horizon_days = exp
                predicted_label = self.lag_classifier.predict_label(single)[0]
            except Exception:
                predicted_horizon_days = None

        expected_horizon = predicted_horizon_days if predicted_horizon_days is not None \
            else res.expected_horizon_days

        evidence_ids = res.matches["event_id"].astype(str).tolist() if not res.matches.empty else []
        return self._wrap(
            score=res.memory_signal,
            confidence=res.confidence,
            evidence_ids=evidence_ids,
            explanation=f"{res.explanation}; expected_horizon={expected_horizon:.1f}d",
            metadata={
                "n_matches": int(len(res.matches)),
                "expected_horizon_days": float(expected_horizon),
                "predicted_lag_label": predicted_label,
                "embedding_used": q_emb is not None,
                **{f"memory_{k}": v for k, v in res.diagnostics.items()},
            },
        )

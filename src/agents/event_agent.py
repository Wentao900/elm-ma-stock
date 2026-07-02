"""
Module: src/agents/event_agent.py

Event Agent (spec §6.2.3). Reads LLM-structured events, filters by relevance /
importance / confidence, computes the weighted event signal:

    s_event = Σ rel·imp·conf·dir / Σ rel·imp·conf

with dir = +1 (bullish), -1 (bearish), 0 (neutral / uncertain).
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from .base_agent import BaseAgent


_DIR_MAP = {"bullish": 1.0, "bearish": -1.0, "neutral": 0.0, "uncertain": 0.0}


class EventAgent(BaseAgent):
    evidence_type = "event"

    def __init__(self, name: str = "event", weight: float = 1.0,
                 min_relevance: float = 0.3, min_importance: float = 0.3,
                 min_confidence: float = 0.3, ignore_llm_confidence: bool = False,
                 ignore_impact_horizon: bool = False,
                 use_evidence_coverage: bool = False,
                 evidence_coverage_weight: float = 0.5):
        super().__init__(name=name, weight=weight)
        self.min_relevance = float(min_relevance)
        self.min_importance = float(min_importance)
        self.min_confidence = float(min_confidence)
        self.ignore_llm_confidence = bool(ignore_llm_confidence)
        self.ignore_impact_horizon = bool(ignore_impact_horizon)
        self.use_evidence_coverage = bool(use_evidence_coverage)
        self.evidence_coverage_weight = float(evidence_coverage_weight)

    def analyse(self, sample_row: Dict[str, Any], context: Dict[str, Any]):
        events: pd.DataFrame = context.get("events_today", pd.DataFrame())
        if events is None or events.empty:
            return self._wrap(score=0.0, confidence=0.1, explanation="no events in window")

        df = events.copy()
        df = df[
            (df["relevance_score"].fillna(0) >= self.min_relevance)
            & (df["importance_score"].fillna(0) >= self.min_importance)
            & (df["confidence"].fillna(0) >= self.min_confidence)
        ]
        if df.empty:
            return self._wrap(score=0.0, confidence=0.15,
                              explanation="all events filtered by thresholds")

        df["dir_num"] = df["impact_direction"].map(_DIR_MAP).fillna(0.0)
        conf = np.where(self.ignore_llm_confidence, 1.0, df["confidence"].astype(float))
        coverage_factor = 1.0
        if self.use_evidence_coverage:
            coverage = df.get("evidence_coverage_score", pd.Series([0.0] * len(df), index=df.index))
            coverage = coverage.astype(float).fillna(0.0).clip(0.0, 1.0)
            coverage_factor = (1.0 - self.evidence_coverage_weight) + self.evidence_coverage_weight * coverage
        w = df["relevance_score"].astype(float) * df["importance_score"].astype(float) * conf * coverage_factor
        denom = float(w.sum())
        if denom < 1e-9:
            return self._wrap(score=0.0, confidence=0.1,
                              explanation="zero total event weight")
        signal = float((w * df["dir_num"]).sum() / denom)
        signal = float(np.clip(signal, -1.0, 1.0))
        confidence = float(np.clip(0.3 + 0.7 * (denom / max(len(df), 1)), 0.0, 1.0))
        evidence_ids = df["news_id"].astype(str).tolist()
        return self._wrap(
            score=signal, confidence=confidence, evidence_ids=evidence_ids,
            explanation=f"event_signal from {len(df)} events (filtered)",
            metadata={
                "n_events": int(len(df)),
                "pos_share": float((df["dir_num"] > 0).mean()),
                "neg_share": float((df["dir_num"] < 0).mean()),
            },
        )

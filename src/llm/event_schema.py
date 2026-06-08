"""
Module: src/llm/event_schema.py

Pydantic v2 model that validates LLM-structured events (spec §6.1).
The enums below are mandated by spec §6.1.3 / §6.1.4 / §6.1.5.

Reference: pydantic/pydantic (MIT) — standard public API.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


EVENT_TYPES: List[str] = [
    "earnings",
    "guidance",
    "analyst_rating",
    "product",
    "merger_acquisition",
    "regulation",
    "litigation",
    "management",
    "macro",
    "industry",
    "supply_chain",
    "market_sentiment",
    "risk_event",
    "other",
]

IMPACT_DIRECTIONS: List[str] = ["bullish", "bearish", "neutral", "uncertain"]
IMPACT_HORIZONS: List[str] = ["intraday", "short_1_3d", "mid_4_10d", "long_10d_plus", "unclear"]


EventType = Literal[
    "earnings", "guidance", "analyst_rating", "product", "merger_acquisition",
    "regulation", "litigation", "management", "macro", "industry",
    "supply_chain", "market_sentiment", "risk_event", "other",
]
ImpactDirection = Literal["bullish", "bearish", "neutral", "uncertain"]
ImpactHorizon = Literal["intraday", "short_1_3d", "mid_4_10d", "long_10d_plus", "unclear"]
Sentiment = Literal["positive", "negative", "neutral"]
EvidenceSupport = Literal[
    "event_type", "impact_direction", "impact_horizon", "relevance", "importance", "uncertainty"
]


class EvidenceItem(BaseModel):
    claim: str = Field(min_length=1, max_length=256)
    source_span: str = Field(min_length=1, max_length=256)
    supports: EvidenceSupport


class StructuredEvent(BaseModel):
    """Validated representation of a single LLM-structured financial event."""

    news_id: str
    stock_id: str
    publish_time: str               # ISO 8601 string; parsing handled downstream
    event_type: EventType
    event_summary: str = Field(min_length=1, max_length=512)
    sentiment: Sentiment
    impact_direction: ImpactDirection
    impact_horizon: ImpactHorizon
    relevance_score: float = Field(ge=0.0, le=1.0)
    importance_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    affected_entities: List[str] = Field(default_factory=list)
    evidence_span: str = ""
    uncertainty_reason: Optional[str] = None
    evidence_chain: List[EvidenceItem] = Field(default_factory=list)
    causal_rationale: str = Field(default="", max_length=512)
    evidence_coverage_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("affected_entities")
    @classmethod
    def _no_empty_entities(cls, v: List[str]) -> List[str]:
        return [x.strip() for x in v if isinstance(x, str) and x.strip()]

    @staticmethod
    def fallback(news_id: str, stock_id: str, publish_time: str, reason: str = "fallback") -> "StructuredEvent":
        """Conservative neutral event used when LLM is unavailable or invalid."""
        return StructuredEvent(
            news_id=news_id,
            stock_id=stock_id,
            publish_time=publish_time,
            event_type="other",
            event_summary="(fallback) unable to structure",
            sentiment="neutral",
            impact_direction="uncertain",
            impact_horizon="unclear",
            relevance_score=0.0,
            importance_score=0.0,
            confidence=0.0,
            affected_entities=[],
            evidence_span="",
            uncertainty_reason=reason,
            evidence_chain=[],
            causal_rationale="Insufficient structured evidence; conservative fallback.",
            evidence_coverage_score=0.0,
        )

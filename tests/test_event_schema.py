import pytest
from pydantic import ValidationError

from src.llm.event_schema import (
    EVENT_TYPES,
    IMPACT_DIRECTIONS,
    IMPACT_HORIZONS,
    StructuredEvent,
)


def _valid_payload(**overrides):
    payload = dict(
        news_id="N1", stock_id="600519", publish_time="2024-01-02T09:30:00",
        event_type="earnings", event_summary="季报盈利同比增长 20%",
        sentiment="positive", impact_direction="bullish",
        impact_horizon="short_1_3d",
        relevance_score=0.8, importance_score=0.7, confidence=0.9,
        affected_entities=["600519"], evidence_span="净利润同比增长 20%",
        uncertainty_reason=None,
    )
    payload.update(overrides)
    return payload


def test_enum_lists_match_spec():
    assert "earnings" in EVENT_TYPES
    assert "other" in EVENT_TYPES
    assert IMPACT_DIRECTIONS == ["bullish", "bearish", "neutral", "uncertain"]
    assert IMPACT_HORIZONS == [
        "intraday", "short_1_3d", "mid_4_10d", "long_10d_plus", "unclear"
    ]


def test_valid_payload_passes():
    ev = StructuredEvent.model_validate(_valid_payload())
    assert ev.event_type == "earnings"
    assert ev.impact_direction == "bullish"


@pytest.mark.parametrize("field,bad", [
    ("event_type", "not-a-type"),
    ("impact_direction", "moon"),
    ("impact_horizon", "forever"),
    ("relevance_score", 1.5),
    ("confidence", -0.1),
])
def test_invalid_payloads_rejected(field, bad):
    payload = _valid_payload(**{field: bad})
    with pytest.raises(ValidationError):
        StructuredEvent.model_validate(payload)


def test_fallback_returns_low_confidence():
    ev = StructuredEvent.fallback("N9", "000001", "2024-01-02T09:30:00", reason="test")
    assert ev.confidence == 0.0
    assert ev.impact_direction == "uncertain"

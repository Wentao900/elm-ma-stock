"""Announcement calibrator tests."""
from __future__ import annotations

import pandas as pd

from src.llm.announcement_calibrator import calibrate_event_table


def test_calibrator_fixes_other_and_boosts_scores():
    df = pd.DataFrame([{
        "news_id": "n1", "stock_id": "600519", "publish_time": "2024-04-01",
        "event_type": "other", "event_summary": "2023年度报告",
        "sentiment": "neutral", "impact_direction": "neutral",
        "impact_horizon": "short_1_3d",
        "relevance_score": 0.1, "importance_score": 0.1, "confidence": 0.1,
        "affected_entities": ["600519"], "evidence_span": "2023年度报告",
        "uncertainty_reason": "",
    }])
    news = pd.DataFrame([{"news_id": "n1", "title": "2023年年度报告"}])
    out = calibrate_event_table(df, news_raw=news)
    assert out.iloc[0]["event_type"] == "earnings"
    assert out.iloc[0]["confidence"] >= 0.75

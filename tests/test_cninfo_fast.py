"""Tests for cninfo fast structuring path."""
from __future__ import annotations

import pandas as pd

from src.llm.cninfo_fast_structurer import fast_structure_coverage, try_fast_structure


def test_fast_structure_earnings_title():
    row = pd.Series({
        "news_id": "a",
        "stock_id": "600519",
        "publish_time": "2024-04-01",
        "title": "2023年年度报告",
        "content": "2023年年度报告  定期报告",
    })
    ev = try_fast_structure(row)
    assert ev is not None
    assert ev.event_type == "earnings"
    assert ev.confidence >= 0.65
    assert ev.uncertainty_reason == "cninfo title rule (fast path)"


def test_fast_structure_procedural_skips_llm():
    row = pd.Series({
        "news_id": "b",
        "stock_id": "600519",
        "publish_time": "2024-04-01",
        "title": "北京市中伦律师事务所关于公司2023年年度报告的法律意见书",
        "content": "",
    })
    ev = try_fast_structure(row)
    assert ev is not None
    assert ev.event_type == "other"
    assert ev.confidence <= 0.2


def test_fast_structure_returns_none_for_ambiguous():
    row = pd.Series({
        "news_id": "c",
        "stock_id": "600519",
        "publish_time": "2024-01-01",
        "title": "公司办公地址搬迁的说明",
        "content": "",
    })
    assert try_fast_structure(row) is None


def test_fast_structure_generic_about_notice():
    row = pd.Series({
        "news_id": "d",
        "stock_id": "600519",
        "publish_time": "2024-01-01",
        "title": "关于子公司完成工商变更登记的公告",
        "content": "",
    })
    ev = try_fast_structure(row)
    assert ev is not None
    assert ev.event_type == "other"
    assert "fast path" in (ev.uncertainty_reason or "")


def test_coverage_on_sample_news():
    df = pd.DataFrame([
        {"news_id": "1", "stock_id": "x", "publish_time": "2024-01-01",
         "title": "2023年年度报告", "content": ""},
        {"news_id": "2", "stock_id": "x", "publish_time": "2024-01-02",
         "title": "关于子公司完成工商变更登记的公告", "content": ""},
    ])
    cov = fast_structure_coverage(df)
    assert cov == 1.0

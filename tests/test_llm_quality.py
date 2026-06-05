"""V3: LLM-structuring quality metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.llm_quality import llm_structuring_quality, per_class_report


def _make_frames():
    gold = pd.DataFrame({
        "news_id":          ["n1", "n2", "n3", "n4", "n5"],
        "event_type":       ["earnings", "merger", "regulation", "earnings", "merger"],
        "impact_direction": ["positive", "negative", "neutral", "positive", "negative"],
        "sentiment":        ["positive", "negative", "neutral", "positive", "negative"],
        "impact_horizon":   ["short", "long", "short", "short", "long"],
        "relevance_score":  [0.9, 0.8, 0.5, 0.95, 0.7],
        "importance_score": [0.8, 0.7, 0.3, 0.9, 0.6],
        "confidence":       [0.9, 0.8, 0.5, 0.95, 0.7],
    })
    pred = pd.DataFrame({
        "news_id":          ["n1", "n2", "n3", "n4"],  # coverage 4/5
        "event_type":       ["earnings", "merger", "regulation", "merger"],   # 1 wrong
        "impact_direction": ["positive", "negative", "neutral", "negative"],  # 1 wrong
        "sentiment":        ["positive", "negative", "neutral", "negative"],
        "impact_horizon":   ["short", "long", "short", "short"],
        "relevance_score":  [0.85, 0.85, 0.55, 0.90],
        "importance_score": [0.75, 0.65, 0.35, 0.95],
        "confidence":       [0.95, 0.75, 0.45, 0.85],
    })
    return pred, gold


def test_quality_metrics_basic():
    pred, gold = _make_frames()
    m = llm_structuring_quality(pred, gold)
    assert m["coverage"] == 4 / 5
    assert m["n_gold"] == 5
    assert m["n_covered"] == 4
    # event_type: 3/4 right
    assert m["event_type_acc"] == 0.75
    assert 0.0 <= m["event_type_macro_f1"] <= 1.0
    # kappa is well-defined
    assert -1.0 <= m["impact_direction_kappa"] <= 1.0
    # numeric MAE non-negative
    assert m["relevance_score_mae"] >= 0


def test_per_class_report_event_type():
    pred, gold = _make_frames()
    rep = per_class_report(pred, gold, field="event_type")
    assert set(rep["class"]) >= {"earnings", "merger", "regulation"}
    # precision / recall / f1 in [0,1]
    for col in ("precision", "recall", "f1"):
        assert rep[col].between(0, 1).all()


def test_empty_coverage():
    gold = pd.DataFrame({"news_id": ["x"], "event_type": ["a"], "impact_direction": ["positive"]})
    pred = pd.DataFrame({"news_id": ["y"], "event_type": ["b"], "impact_direction": ["negative"]})
    m = llm_structuring_quality(pred, gold)
    assert m["coverage"] == 0.0
    assert "event_type_acc" not in m  # no covered rows

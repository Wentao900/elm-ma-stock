"""
Module: src/eval/llm_quality.py  (V3, spec §16.3)

Evaluate the LLM event-structuring against a hand-labelled gold subset:
    - event_type            multi-class precision / recall / macro-F1 / accuracy
    - impact_direction      same metrics + Cohen's kappa
    - sentiment             accuracy
    - relevance / importance / confidence: MAE vs. gold scores
    - coverage              fraction of news_ids successfully structured

The gold subset must share the same schema as `event_table_llm.parquet`
(news_id, event_type, impact_direction, sentiment, relevance_score,
importance_score, confidence). Missing rows are treated as no-prediction.

Reference: scikit-learn (BSD-3) standard `classification_report`, `cohen_kappa_score`.
"""
from __future__ import annotations

import json
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
)


def _join_gold(pred: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    if "news_id" not in pred.columns or "news_id" not in gold.columns:
        raise ValueError("both frames need a `news_id` column")
    pred = pred.set_index("news_id")
    gold = gold.set_index("news_id")
    merged = gold.join(pred, lsuffix="_gold", rsuffix="_pred", how="left")
    merged["_covered"] = merged.filter(like="_pred").notna().any(axis=1)
    return merged.reset_index()


def llm_structuring_quality(predicted: pd.DataFrame,
                            gold: pd.DataFrame) -> Dict[str, float]:
    """Return per-field metrics + the `coverage` rate.

    All metrics are restricted to rows where the LLM produced a prediction
    (i.e. `coverage` rows). Coverage itself is reported separately.
    """
    merged = _join_gold(predicted, gold)
    n_total = len(merged)
    coverage = float(merged["_covered"].mean()) if n_total else 0.0
    sub = merged[merged["_covered"]]
    out: Dict[str, float] = {"coverage": coverage, "n_gold": int(n_total), "n_covered": int(len(sub))}

    if sub.empty:
        return out

    def _categorical(col: str):
        g = sub[f"{col}_gold"].astype(str).fillna("__missing__")
        p = sub[f"{col}_pred"].astype(str).fillna("__missing__")
        out[f"{col}_acc"]   = float(accuracy_score(g, p))
        out[f"{col}_macro_f1"] = float(f1_score(g, p, average="macro", zero_division=0))
        if len(np.unique(g)) > 1:
            out[f"{col}_kappa"] = float(cohen_kappa_score(g, p))
        else:
            out[f"{col}_kappa"] = 0.0

    def _numeric(col: str):
        g = sub[f"{col}_gold"].astype(float)
        p = sub[f"{col}_pred"].astype(float)
        m = g.notna() & p.notna()
        if m.sum() == 0:
            out[f"{col}_mae"] = float("nan")
            return
        out[f"{col}_mae"] = float(mean_absolute_error(g[m], p[m]))

    for col in ("event_type", "impact_direction", "sentiment", "impact_horizon"):
        if f"{col}_gold" in sub.columns and f"{col}_pred" in sub.columns:
            _categorical(col)
    for col in ("relevance_score", "importance_score", "confidence"):
        if f"{col}_gold" in sub.columns and f"{col}_pred" in sub.columns:
            _numeric(col)

    return out


def per_class_report(predicted: pd.DataFrame, gold: pd.DataFrame,
                     field: str = "event_type") -> pd.DataFrame:
    merged = _join_gold(predicted, gold)
    sub = merged[merged["_covered"]]
    if sub.empty:
        return pd.DataFrame()
    g = sub[f"{field}_gold"].astype(str)
    p = sub[f"{field}_pred"].astype(str)
    classes = sorted(set(g.tolist() + p.tolist()))
    prec, rec, f1, supp = precision_recall_fscore_support(
        g, p, labels=classes, average=None, zero_division=0)
    return pd.DataFrame({
        "class": classes,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "support": supp,
    })


def _parse_evidence_chain(value) -> list[dict]:
    if isinstance(value, list):
        return [x for x in value if isinstance(x, dict)]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return [x for x in parsed if isinstance(x, dict)] if isinstance(parsed, list) else []
    return []


def evidence_chain_quality(predicted: pd.DataFrame, raw_news: pd.DataFrame) -> Dict[str, float]:
    if predicted.empty:
        return {
            "evidence_chain_coverage": 0.0,
            "mean_evidence_items": 0.0,
            "mean_evidence_coverage_score": 0.0,
            "source_span_hit_rate": 0.0,
            "empty_rationale_rate": 0.0,
        }
    if "news_id" not in predicted.columns or "news_id" not in raw_news.columns:
        raise ValueError("both frames need a `news_id` column")
    raw = raw_news[["news_id", "title", "content"]].copy()
    merged = predicted.merge(raw, on="news_id", how="left")
    chains = merged.get("evidence_chain", pd.Series([[]] * len(merged))).map(_parse_evidence_chain)
    n_items = chains.map(len)
    spans = []
    hits = []
    for chain, (_, row) in zip(chains, merged.iterrows()):
        source = f"{row.get('title') or ''} {row.get('content') or ''}"
        for item in chain:
            span = str(item.get("source_span", "") or "").strip()
            if not span:
                continue
            spans.append(span)
            hits.append(span in source)
    coverage_score = pd.to_numeric(
        merged.get("evidence_coverage_score", pd.Series([0.0] * len(merged))),
        errors="coerce",
    ).fillna(0.0)
    rationale = merged.get("causal_rationale", pd.Series([""] * len(merged))).fillna("").astype(str)
    return {
        "evidence_chain_coverage": float((n_items > 0).mean()),
        "mean_evidence_items": float(n_items.mean()),
        "mean_evidence_coverage_score": float(coverage_score.mean()),
        "source_span_hit_rate": float(np.mean(hits)) if hits else 0.0,
        "empty_rationale_rate": float((rationale.str.strip() == "").mean()),
    }

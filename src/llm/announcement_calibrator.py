"""
Post-process LLM-structured events for 巨潮/cninfo-style announcements.

Problem: short disclosure titles yield low scores (conf≈0.1) and event_type=other,
so EventAgent filters everything (min thresholds default 0.3).

This module applies deterministic, title-keyword rules — no extra LLM calls.
Safe for official disclosures where the title IS the signal.
"""
from __future__ import annotations

import re
from typing import Tuple

import pandas as pd

# (keyword regex, event_type, relevance, importance, confidence floor)
_RULES: Tuple[Tuple[str, str, float, float, float], ...] = (
    (r"年度报告|年报\b",                    "earnings",           0.85, 0.80, 0.75),
    (r"半年度报告|半年报|中报",              "earnings",           0.80, 0.75, 0.70),
    (r"季度报告|一季报|三季报",              "earnings",           0.75, 0.70, 0.65),
    (r"业绩预告|业绩预增|业绩预减|盈利预告",    "guidance",           0.80, 0.75, 0.70),
    (r"业绩快报",                          "earnings",           0.75, 0.70, 0.65),
    (r"利润分配|分红|派息|送转",             "earnings",           0.70, 0.65, 0.65),
    (r"收购|并购|重组|资产注入",             "merger_acquisition", 0.85, 0.80, 0.75),
    (r"回购|增持|减持|举牌",                 "management",         0.75, 0.70, 0.65),
    (r"股东大会|董事会|监事会|决议|任职|辞职", "management",         0.55, 0.45, 0.50),
    (r"监管|处罚|警示|问询|证监会|交易所",    "regulation",         0.85, 0.80, 0.75),
    (r"诉讼|仲裁|判决",                      "litigation",         0.80, 0.75, 0.70),
    (r"产品|发布|上市|投产|新品",            "product",            0.70, 0.65, 0.60),
    (r"评级|目标价|研报",                    "analyst_rating",     0.65, 0.60, 0.55),
    (r"风险|ST\b|退市|暴雷",                 "risk_event",         0.80, 0.75, 0.70),
)


def _match_rule(text: str):
    for pat, etype, rel, imp, conf in _RULES:
        if re.search(pat, text, flags=re.IGNORECASE):
            return etype, rel, imp, conf
    return None


def calibrate_event_table(events: pd.DataFrame,
                          news_raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a copy with improved event_type / scores for disclosure titles."""
    df = events.copy()
    if news_raw is not None and "news_id" in news_raw.columns:
        titles = news_raw[["news_id", "title"]].drop_duplicates("news_id")
        df = df.merge(titles, on="news_id", how="left")
    if "event_summary" not in df.columns:
        df["event_summary"] = ""
    text = (
        df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
        + " "
        + df["event_summary"].fillna("").astype(str)
        + " "
        + df.get("evidence_span", pd.Series([""] * len(df))).fillna("").astype(str)
    )
    n_fixed_type = 0
    n_boosted = 0
    for i, t in enumerate(text):
        hit = _match_rule(t)
        if hit is None:
            continue
        etype, rel_f, imp_f, conf_f = hit
        if df.at[df.index[i], "event_type"] == "other":
            df.at[df.index[i], "event_type"] = etype
            n_fixed_type += 1
        for col, floor in (("relevance_score", rel_f),
                           ("importance_score", imp_f),
                           ("confidence", conf_f)):
            cur = float(df.at[df.index[i], col] or 0.0)
            if cur < floor:
                df.at[df.index[i], col] = floor
                n_boosted += 1
        if "evidence_coverage_score" not in df.columns:
            df["evidence_coverage_score"] = 0.0
        cur_cov = float(df.at[df.index[i], "evidence_coverage_score"] or 0.0)
        df.at[df.index[i], "evidence_coverage_score"] = max(cur_cov, min(conf_f, 0.9))
    df.attrs["calibrator_stats"] = {"n_fixed_type": n_fixed_type, "n_boosted": n_boosted}
    if "title" in df.columns:
        df = df.drop(columns=["title"])
    return df

"""
Fast title-based structuring for 巨潮/cninfo announcements.

Skips LLM when the disclosure title is unambiguous (same keyword rules as
announcement_calibrator) or purely procedural (legal opinions, H-share boilerplate).

Typical coverage on cninfo data: ~55–70% of rows, ~0 ms each vs ~2 s LLM.
"""
from __future__ import annotations

import re
from typing import Optional

import pandas as pd

from .announcement_calibrator import _match_rule
from .event_schema import StructuredEvent

_BULLISH_WORDS = ("增长", "利好", "突破", "上调", "盈利", "中标", "签约", "扩张")
_BEARISH_WORDS = ("下滑", "亏损", "下调", "处罚", "诉讼", "退市", "减持", "暴跌")


def _rule_direction(text: str) -> tuple[str, str]:
    bull = sum(text.count(w) for w in _BULLISH_WORDS)
    bear = sum(text.count(w) for w in _BEARISH_WORDS)
    if bull > bear:
        return "bullish", "positive"
    if bear > bull:
        return "bearish", "negative"
    return "neutral", "neutral"

# Low-signal procedural filings — structure as low-confidence `other`, no LLM.
_PROCEDURAL = re.compile(
    r"法律意见|律师见证|核查意见|专项说明|专项报告|鉴证报告|"
    r"独立财务顾问|持续督导|保荐总结|英文版|英文公告|"
    r"^H股公告$|H股公告\s*$|"
    r"募集资金.*存放|募集资金.*使用|"
    r"内部控制.*评价|内部控制.*审计|"
    r"投资者关系活动|路演|调研活动|"
    r"章程|制度$|管理办法$|工作细则$",
    flags=re.IGNORECASE,
)

# Extra title rules beyond calibrator (common cninfo patterns).
_EXTRA_RULES: tuple[tuple[str, str, float, float, float], ...] = (
    (r"减持|增持|质押|解除质押|股份变动|权益变动|持股\s*5%|股东.*股份", "management", 0.70, 0.65, 0.60),
    (r"关联交易|日常关联|对外担保", "management", 0.60, 0.50, 0.50),
    (r"中标|签约|合同|订单|项目中标", "product", 0.65, 0.60, 0.55),
    (r"停产|停工|事故|火灾", "risk_event", 0.75, 0.70, 0.65),
    (r"回购|可转债|公司债券|票面利率", "management", 0.65, 0.60, 0.55),
    (r"致歉|澄清|风险提示|异常波动", "risk_event", 0.70, 0.65, 0.60),
    (r"股东大会|董事会|监事会|职工代表大会", "management", 0.55, 0.45, 0.50),
    (r"聘任|解聘|选举.*董事|独立董事", "management", 0.55, 0.45, 0.50),
    (r"工商变更|变更登记|完成.*登记|换领.*执照", "management", 0.45, 0.35, 0.40),
    (r"批复|核准|备案|同意注册", "regulation", 0.60, 0.55, 0.50),
    (r"获得.*认定|高新技术企业|专利|证书", "product", 0.50, 0.45, 0.45),
)

# Generic boilerplate titles — skip LLM (low-confidence other).
_GENERIC_TITLE = re.compile(
    r"^关于.*的公告$|进展公告|实施进展|完成公告|结果公告|"
    r"制度$|管理办法$|工作细则$|议事规则$|"
    r"募集资金.*专项|前次募集资金|"
    r"审计报告|财务报告$",
    flags=re.IGNORECASE,
)


def _match_extended(text: str):
    hit = _match_rule(text)
    if hit is not None:
        return hit
    for pat, etype, rel, imp, conf in _EXTRA_RULES:
        if re.search(pat, text, flags=re.IGNORECASE):
            return etype, rel, imp, conf
    return None


def _horizon_for(etype: str) -> str:
    if etype in ("earnings", "guidance"):
        return "mid_4_10d"
    if etype in ("merger_acquisition", "regulation", "litigation"):
        return "short_1_3d"
    return "short_1_3d"


def try_fast_structure(row: pd.Series) -> Optional[StructuredEvent]:
    """
    Return a StructuredEvent without LLM when title rules apply.
    Returns None when the row should go through the LLM path.
    """
    title = str(row.get("title") or "")
    content = str(row.get("content") or "")
    text = f"{title} {content}".strip()
    news_id = str(row["news_id"])
    stock_id = str(row["stock_id"])
    pt = str(row["publish_time"])

    if _GENERIC_TITLE.search(title.strip()):
        return StructuredEvent(
            news_id=news_id,
            stock_id=stock_id,
            publish_time=pt,
            event_type="other",
            event_summary=title[:120] or "(generic notice)",
            sentiment="neutral",
            impact_direction="neutral",
            impact_horizon="unclear",
            relevance_score=0.15,
            importance_score=0.12,
            confidence=0.18,
            affected_entities=[stock_id] if stock_id else [],
            evidence_span=title[:120],
            uncertainty_reason="generic title (fast path)",
        )

    if _PROCEDURAL.search(title):
        return StructuredEvent(
            news_id=news_id,
            stock_id=stock_id,
            publish_time=pt,
            event_type="other",
            event_summary=title[:120] or "(procedural filing)",
            sentiment="neutral",
            impact_direction="neutral",
            impact_horizon="unclear",
            relevance_score=0.12,
            importance_score=0.10,
            confidence=0.15,
            affected_entities=[stock_id] if stock_id else [],
            evidence_span=title[:120],
            uncertainty_reason="procedural filing (fast path)",
        )

    hit = _match_extended(text)
    if hit is None:
        return None

    etype, rel, imp, conf = hit
    direction, sentiment = _rule_direction(text)
    return StructuredEvent(
        news_id=news_id,
        stock_id=stock_id,
        publish_time=pt,
        event_type=etype,  # type: ignore[arg-type]
        event_summary=title[:120] or text[:120],
        sentiment=sentiment,  # type: ignore[arg-type]
        impact_direction=direction,  # type: ignore[arg-type]
        impact_horizon=_horizon_for(etype),  # type: ignore[arg-type]
        relevance_score=rel,
        importance_score=imp,
        confidence=conf,
        affected_entities=[stock_id] if stock_id else [],
        evidence_span=title[:120],
        uncertainty_reason="cninfo title rule (fast path)",
    )


def fast_structure_coverage(news_df: pd.DataFrame) -> float:
    """Fraction of rows that would skip LLM (for planning)."""
    if news_df.empty:
        return 0.0
    n = 0
    for _, row in news_df.iterrows():
        if try_fast_structure(row) is not None:
            n += 1
    return n / len(news_df)

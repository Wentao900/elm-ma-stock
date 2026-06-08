"""
Module: src/llm/event_structurer.py

Orchestrates the LLM call, JSON repair, schema validation, caching and the
rule-based fallback. Produces a `StructuredEvent` per input news row, matching
the schema in `event_schema.py`.

References:
- openai/openai-python (Apache-2.0): used via LLMClient.
- pydantic/pydantic (MIT): used for schema validation.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

import pandas as pd
from pydantic import ValidationError
from tqdm import tqdm

from ..utils.logger import get_logger
from .cninfo_fast_structurer import try_fast_structure
from .event_prompt import build_messages
from .event_schema import EvidenceItem, StructuredEvent
from .json_repair import repair_json
from .llm_client import LLMClient

logger = get_logger("elm_ma.llm.structurer")


# Tiny Chinese keyword lexicon used for the offline fallback. This is
# intentionally conservative: it produces low-confidence events rather than
# trying to compete with the LLM.
_BULLISH_WORDS = ("增长", "利好", "突破", "上调", "盈利", "中标", "签约", "扩张")
_BEARISH_WORDS = ("下滑", "亏损", "下调", "处罚", "诉讼", "退市", "减持", "暴跌")
_EVENT_KEYWORDS = {
    "earnings":         ("财报", "净利润", "营收", "业绩"),
    "guidance":         ("指引", "预增", "预减", "预告"),
    "analyst_rating":   ("评级", "目标价", "研报", "推荐"),
    "product":          ("产品", "发布", "上市", "新车", "新机"),
    "merger_acquisition": ("收购", "并购", "重组"),
    "regulation":       ("监管", "处罚", "政策", "证监会"),
    "litigation":       ("诉讼", "起诉", "判决"),
    "management":       ("辞职", "任命", "董事", "高管"),
    "macro":            ("GDP", "CPI", "PMI", "央行", "降息", "加息"),
    "industry":         ("行业", "产业", "产业链"),
    "supply_chain":     ("供应链", "原材料", "缺货"),
    "market_sentiment": ("情绪", "热门", "炒作"),
    "risk_event":       ("风险", "黑天鹅", "暴雷", "ST"),
}


def _rule_event_type(text: str) -> str:
    for et, kws in _EVENT_KEYWORDS.items():
        if any(k in text for k in kws):
            return et
    return "other"


def _rule_direction(text: str) -> tuple[str, str]:
    bull = sum(text.count(w) for w in _BULLISH_WORDS)
    bear = sum(text.count(w) for w in _BEARISH_WORDS)
    if bull > bear:
        return "bullish", "positive"
    if bear > bull:
        return "bearish", "negative"
    return "neutral", "neutral"


def _rule_fallback(row: pd.Series) -> StructuredEvent:
    text = f"{row.get('title') or ''} {row.get('content') or ''}"
    direction, sentiment = _rule_direction(text)
    event_type = _rule_event_type(text)
    return StructuredEvent(
        news_id=str(row["news_id"]),
        stock_id=str(row["stock_id"]),
        publish_time=str(row["publish_time"]),
        event_type=event_type,
        event_summary=(row.get("title") or "")[:120] or "(no title)",
        sentiment=sentiment,
        impact_direction=direction,
        impact_horizon="short_1_3d",
        relevance_score=0.4,
        importance_score=0.3,
        confidence=0.2,
        affected_entities=[str(row["stock_id"])],
        evidence_span=(row.get("title") or "")[:120],
        uncertainty_reason="rule-based fallback",
        evidence_chain=[EvidenceItem(
            claim="keyword-based fallback classification",
            source_span=((row.get("title") or "")[:120] or "rule fallback"),
            supports="event_type",
        )],
        causal_rationale="Insufficient structured evidence; conservative keyword fallback.",
        evidence_coverage_score=0.2 if row.get("title") else 0.0,
    )


class EventStructurer:
    def __init__(self, llm_client: Optional[LLMClient], allow_rule_fallback: bool = True,
                 error_log_path: Optional[str] = None,
                 max_workers: int = 1,
                 hybrid_cninfo_rules: bool = False) -> None:
        self.llm = llm_client
        self.allow_rule_fallback = allow_rule_fallback
        self.hybrid_cninfo_rules = hybrid_cninfo_rules
        self.max_workers = max(1, int(max_workers))
        self.error_log_path = Path(error_log_path) if error_log_path else None
        self._err_lock = threading.Lock()
        if self.error_log_path:
            self.error_log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log_error(self, row: pd.Series, reason: str, raw_text: str = "") -> None:
        if not self.error_log_path:
            return
        rec = {
            "news_id": str(row.get("news_id")),
            "stock_id": str(row.get("stock_id")),
            "publish_time": str(row.get("publish_time")),
            "reason": reason,
            "raw_text": raw_text[:500],
        }
        with self._err_lock:
            with open(self.error_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _structure_one_llm(self, row: pd.Series) -> StructuredEvent:
        """LLM path only (hybrid fast path already applied)."""
        news_id = str(row["news_id"])
        stock_id = str(row["stock_id"])
        pt = str(row["publish_time"])

        if self.llm is None or self.llm.is_offline:
            if not self.allow_rule_fallback:
                raise RuntimeError("LLM offline and rule fallback disabled")
            return _rule_fallback(row)

        messages = build_messages(news_id, stock_id, pt,
                                  row.get("title") or "", row.get("content") or "")
        try:
            resp = self.llm.chat(messages)
        except Exception as exc:
            self._log_error(row, f"llm_call_failed: {exc}")
            if self.allow_rule_fallback:
                return _rule_fallback(row)
            raise

        parsed = repair_json(resp.text)
        if parsed is None:
            self._log_error(row, "json_repair_failed", resp.text)
            return _rule_fallback(row) if self.allow_rule_fallback else StructuredEvent.fallback(
                news_id, stock_id, pt, "json_repair_failed")

        parsed.setdefault("news_id", news_id)
        parsed.setdefault("stock_id", stock_id)
        parsed.setdefault("publish_time", pt)
        try:
            return StructuredEvent.model_validate(parsed)
        except ValidationError as ve:
            self._log_error(row, f"schema_invalid: {ve.errors()[:2]}", resp.text)
            return _rule_fallback(row) if self.allow_rule_fallback else StructuredEvent.fallback(
                news_id, stock_id, pt, "schema_invalid")

    def _structure_one(self, row: pd.Series) -> StructuredEvent:
        news_id = str(row["news_id"])
        stock_id = str(row["stock_id"])
        pt = str(row["publish_time"])

        if self.hybrid_cninfo_rules:
            fast = try_fast_structure(row)
            if fast is not None:
                return fast

        return self._structure_one_llm(row)

    def structure_frame(self, news_df: pd.DataFrame,
                        max_rows: Optional[int] = None) -> pd.DataFrame:
        required = ["news_id", "stock_id", "publish_time", "title", "content"]
        missing = [c for c in required if c not in news_df.columns]
        if missing:
            raise ValueError(f"news_df missing columns: {missing}")
        df = news_df.copy()
        if max_rows is not None:
            df = df.head(max_rows)
        rows = list(df.iterrows())
        n = len(rows)
        if n == 0:
            return pd.DataFrame()

        if self.hybrid_cninfo_rules and self.max_workers > 1:
            return self._structure_frame_hybrid(rows, n)

        if self.max_workers <= 1:
            events: List[dict] = []
            for _, row in tqdm(rows, total=n, desc="LLM structure"):
                events.append(self._structure_one(row).model_dump())
            return pd.DataFrame(events)

        # Concurrent path — preserve input order for reproducible parquet output.
        logger.info("structuring %d rows with max_workers=%d", n, self.max_workers)
        out: List[Optional[dict]] = [None] * n
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._structure_one, row): idx
                for idx, (_, row) in enumerate(rows)
            }
            with tqdm(total=n, desc=f"LLM structure x{self.max_workers}") as bar:
                for fut in as_completed(futures):
                    idx = futures[fut]
                    out[idx] = fut.result().model_dump()
                    bar.update(1)
        return pd.DataFrame(out)  # type: ignore[arg-type]

    def _structure_frame_hybrid(self, rows: list, n: int) -> pd.DataFrame:
        out: List[Optional[dict]] = [None] * n
        llm_jobs: list[tuple[int, pd.Series]] = []
        for idx, (_, row) in enumerate(rows):
            fast = try_fast_structure(row)
            if fast is not None:
                out[idx] = fast.model_dump()
            else:
                llm_jobs.append((idx, row))

        n_fast = n - len(llm_jobs)
        logger.info("hybrid batch: %d fast-path, %d LLM (workers=%d)",
                    n_fast, len(llm_jobs), self.max_workers)
        if not llm_jobs:
            return pd.DataFrame(out)  # type: ignore[arg-type]

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._structure_one_llm, row): idx
                for idx, row in llm_jobs
            }
            with tqdm(total=len(llm_jobs), desc=f"LLM x{self.max_workers}") as bar:
                for fut in as_completed(futures):
                    idx = futures[fut]
                    out[idx] = fut.result().model_dump()
                    bar.update(1)
        return pd.DataFrame(out)  # type: ignore[arg-type]

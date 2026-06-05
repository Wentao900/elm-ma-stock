"""
Module: src/agents/risk_agent.py

Risk Agent (spec §6.2.5). Computes a risk score from current volatility and
recent drawdown. NEVER decides the final trade — it only produces a risk
score, a risk level, and (optionally) a veto.

The risk score is in [0, 1]; the coordinator uses it as (1 - μ · Risk) in the
final position formula (spec §6.2.6).
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from .base_agent import BaseAgent


def _vol_percentile(current: float, history: pd.Series) -> float:
    h = history.dropna().astype(float)
    if h.empty:
        return 0.5
    return float((h <= current).mean())


def _max_drawdown(close: pd.Series, window: int = 60) -> float:
    if close is None or len(close) < 2:
        return 0.0
    series = close.tail(window).astype(float)
    cummax = series.cummax()
    dd = series / cummax - 1.0
    return float(abs(dd.min()))


class RiskAgent(BaseAgent):
    evidence_type = "risk"

    def __init__(self, name: str = "risk", weight: float = 1.0,
                 high_vol_pct: float = 0.8, extreme_vol_pct: float = 0.95,
                 veto_drawdown: float = 0.20):
        super().__init__(name=name, weight=weight)
        self.high_vol_pct = float(high_vol_pct)
        self.extreme_vol_pct = float(extreme_vol_pct)
        self.veto_drawdown = float(veto_drawdown)

    def analyse(self, sample_row: Dict[str, Any], context: Dict[str, Any]):
        history: pd.DataFrame = context.get("instrument_history", pd.DataFrame())
        current_vol = float(sample_row.get("vol_20", 0.0) or 0.0)
        vol_hist = history.get("vol_20", pd.Series(dtype=float)) if not history.empty else pd.Series(dtype=float)
        vol_pct = _vol_percentile(current_vol, vol_hist)
        mdd = _max_drawdown(history.get("close", pd.Series(dtype=float)) if not history.empty else pd.Series(dtype=float))

        risk_score = float(np.clip(0.5 * vol_pct + 0.5 * min(mdd / 0.3, 1.0), 0.0, 1.0))
        if vol_pct >= self.extreme_vol_pct or mdd >= self.veto_drawdown:
            level = "extreme"
            veto = mdd >= self.veto_drawdown
        elif vol_pct >= self.high_vol_pct:
            level = "high"
            veto = False
        elif vol_pct >= 0.5:
            level = "medium"
            veto = False
        else:
            level = "low"
            veto = False

        # Direction-wise neutral: risk does not pick up/down; score=0.
        return self._wrap(
            score=0.0, confidence=float(np.clip(0.5 + 0.5 * risk_score, 0.0, 1.0)),
            risk_level=level, risk_score=risk_score, veto=veto,
            explanation=f"vol_pct={vol_pct:.2f} mdd={mdd:.3f}",
            metadata={"vol_pct": vol_pct, "mdd": mdd},
        )

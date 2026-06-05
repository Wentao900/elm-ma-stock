"""
Module: src/agents/numerical_agent.py

Numerical Agent (spec §6.2.2). Loads a trained numerical model (LightGBM /
XGBoost) and emits a structured signal for the current sample.

Spec §6.2.2 forbids: claiming non-existent prediction models, reading future
prices as features, or treating the future return itself as an input.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..models.lightgbm_model import LightGBMModel
from ..models.xgb_model import XGBoostModel
from .base_agent import BaseAgent


_NUMERICAL_FEATURE_PREFIXES = (
    "ret_", "ma_", "close_over_ma_", "vol_", "rsi", "macd",
    "vol_ma_", "vol_ratio_", "high_low_range",
)


def select_numerical_features(columns: List[str]) -> List[str]:
    return [c for c in columns if c.startswith(_NUMERICAL_FEATURE_PREFIXES)]


class NumericalAgent(BaseAgent):
    evidence_type = "numerical"

    def __init__(self, name: str = "numerical",
                 model: Optional[LightGBMModel | XGBoostModel] = None,
                 weight: float = 1.0,
                 score_scale: float = 50.0,
                 fallback_to_naive: bool = True):
        super().__init__(name=name, weight=weight)
        self.model = model
        self.score_scale = float(score_scale)
        self.fallback_to_naive = fallback_to_naive

    @staticmethod
    def _scale_to_unit(raw: float, scale: float) -> float:
        return float(np.tanh(raw * scale))

    def _naive_signal(self, row: Dict[str, Any]) -> float:
        mom = float(row.get("ret_5d", 0.0) or 0.0)
        return self._scale_to_unit(mom, 5.0)

    def analyse(self, sample_row: Dict[str, Any], context: Dict[str, Any]):
        feats = context.get("feature_frame")           # pd.DataFrame, 1 row
        if self.model is None or feats is None or feats.empty:
            if not self.fallback_to_naive:
                return self._wrap(score=0.0, confidence=0.1,
                                  explanation="model unavailable; no fallback")
            score = self._naive_signal(sample_row)
            return self._wrap(score=score, confidence=0.3,
                              explanation="naive 5d momentum (no trained model)",
                              metadata={"naive": True})
        try:
            yhat = float(self.model.predict(feats)[0])
        except Exception as exc:
            score = self._naive_signal(sample_row) if self.fallback_to_naive else 0.0
            return self._wrap(score=score, confidence=0.2,
                              explanation=f"model predict failed: {exc}; naive fallback",
                              metadata={"error": str(exc)})
        score = self._scale_to_unit(yhat, self.score_scale)
        return self._wrap(
            score=score,
            confidence=float(np.clip(0.5 + 0.5 * abs(score), 0.0, 1.0)),
            explanation=f"model.predict={yhat:.4f}",
            metadata={"raw_pred": yhat},
        )

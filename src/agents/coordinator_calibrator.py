"""Lightweight calibration layer for conflict-aware coordinator outputs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import joblib
import numpy as np
import pandas as pd

from ..communication.message_schema import AgentMessage


@dataclass
class CoordinatorCalibratorConfig:
    model_type: str = "ridge"
    target_mode: str = "return"
    score_clip: float = 1.0
    random_state: int = 42
    alpha: float = 1.0


_FEATURE_COLUMNS = [
    "raw_score",
    "final_score",
    "conflict",
    "risk",
    "agreement",
    "abs_raw_score",
    "raw_x_no_conflict",
    "raw_x_no_risk",
    "numerical_score",
    "numerical_confidence",
    "event_score",
    "event_confidence",
    "memory_score",
    "memory_confidence",
    "memory_causal_validity",
    "memory_causal_confidence",
    "memory_causal_balance_after",
    "memory_causal_propensity_overlap",
    "memory_x_causal_validity",
    "risk_score",
    "n_agents",
]


def build_coordination_feature_dict(messages: Iterable[AgentMessage], decision) -> dict[str, float]:
    msg_list = list(messages)
    out = {
        "raw_score": float(decision.raw_score),
        "final_score": float(decision.final_score),
        "conflict": float(decision.conflict),
        "risk": float(decision.risk),
        "agreement": float(decision.agreement),
        "abs_raw_score": abs(float(decision.raw_score)),
        "raw_x_no_conflict": float(decision.raw_score) * (1.0 - float(decision.conflict)),
        "raw_x_no_risk": float(decision.raw_score) * (1.0 - float(decision.risk)),
        "numerical_score": 0.0,
        "numerical_confidence": 0.0,
        "event_score": 0.0,
        "event_confidence": 0.0,
        "memory_score": 0.0,
        "memory_confidence": 0.0,
        "memory_causal_validity": 0.0,
        "memory_causal_confidence": 0.0,
        "memory_causal_balance_after": 0.0,
        "memory_causal_propensity_overlap": 0.0,
        "memory_x_causal_validity": 0.0,
        "risk_score": float(decision.risk),
        "n_agents": float(len(msg_list)),
    }
    for msg in msg_list:
        if msg.evidence_type == "numerical":
            out["numerical_score"] = float(msg.score)
            out["numerical_confidence"] = float(msg.confidence)
        elif msg.evidence_type == "event":
            out["event_score"] = float(msg.score)
            out["event_confidence"] = float(msg.confidence)
        elif msg.evidence_type == "memory":
            out["memory_score"] = float(msg.score)
            out["memory_confidence"] = float(msg.confidence)
            meta = msg.metadata or {}
            out["memory_causal_validity"] = float(meta.get("memory_causal_column_mean_validity", 0.0) or 0.0)
            out["memory_causal_confidence"] = float(meta.get("memory_causal_column_mean_confidence", 0.0) or 0.0)
            out["memory_causal_balance_after"] = float(meta.get("memory_causal_column_mean_balance_after", 0.0) or 0.0)
            out["memory_causal_propensity_overlap"] = float(meta.get("memory_causal_column_mean_propensity_overlap", 0.0) or 0.0)
            out["memory_x_causal_validity"] = float(msg.score) * out["memory_causal_validity"]
        elif msg.evidence_type == "risk":
            out["risk_score"] = float(msg.risk_score)
    return out


def feature_frame(rows: Iterable[dict]) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    for col in _FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
    return df[_FEATURE_COLUMNS].astype(float).replace([np.inf, -np.inf], 0.0).fillna(0.0)


class CoordinatorCalibrator:
    def __init__(self, config: CoordinatorCalibratorConfig | None = None):
        self.config = config or CoordinatorCalibratorConfig()
        self._model = None
        self.feature_columns: List[str] = list(_FEATURE_COLUMNS)

    def _build(self):
        if self.config.model_type == "logistic":
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(random_state=self.config.random_state, max_iter=1000)
        from sklearn.linear_model import Ridge
        return Ridge(alpha=self.config.alpha, random_state=self.config.random_state)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "CoordinatorCalibrator":
        feats = feature_frame(X.to_dict("records"))
        target = np.asarray(y, dtype=float)
        if self.config.target_mode == "direction" or self.config.model_type == "logistic":
            target = (target > 0).astype(int)
        self._model = self._build()
        self._model.fit(feats, target)
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("coordinator calibrator is not fitted")
        feats = feature_frame(X.to_dict("records"))
        if self.config.model_type == "logistic":
            prob = self._model.predict_proba(feats)[:, 1]
            out = 2.0 * prob - 1.0
        else:
            out = np.asarray(self._model.predict(feats), dtype=float)
        return np.clip(out, -float(self.config.score_clip), float(self.config.score_clip))

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "config": asdict(self.config),
            "feature_columns": self.feature_columns,
            "model": self._model,
        }, p)

    @classmethod
    def load(cls, path: str) -> "CoordinatorCalibrator":
        obj = joblib.load(path)
        m = cls(CoordinatorCalibratorConfig(**obj["config"]))
        m.feature_columns = obj.get("feature_columns", list(_FEATURE_COLUMNS))
        m._model = obj["model"]
        return m

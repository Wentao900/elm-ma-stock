"""
Module: src/agents/lag_classifier.py

Lag classifier (V2, spec §16.2): predicts the LLM-style `impact_horizon` label
for an event, given its structured fields + market state at publish time.

Target labels (spec §6.1.5):
    intraday | short_1_3d | mid_4_10d | long_10d_plus | unclear

The classifier is trained on the memory bank built by
`src/memory/build_memory_bank.py`: each row records the event's structured
fields, the pre-event price-state vector, AND the realised forward returns at
multiple horizons. We treat the *realised dominant horizon* (the horizon at
which |return| is largest among 1d/3d/5d/10d) as the supervised label.

Reference:
- Repository: microsoft/LightGBM (MIT). Standard LGBMClassifier multiclass API.
- No source copied.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd


LAG_LABELS: List[str] = ["intraday", "short_1_3d", "mid_4_10d", "long_10d_plus", "unclear"]
LAG_TO_HORIZON_DAYS: Dict[str, float] = {
    "intraday":      1.0,
    "short_1_3d":    2.0,
    "mid_4_10d":     7.0,
    "long_10d_plus": 15.0,
    "unclear":       5.0,
}


def _horizon_to_label(h: int | float) -> str:
    if h <= 1:
        return "intraday"
    if h <= 3:
        return "short_1_3d"
    if h <= 10:
        return "mid_4_10d"
    return "long_10d_plus"


def derive_lag_label_from_realised(realised: Dict[str, float],
                                   noise_floor: float = 0.005,
                                   dominance_margin: float = 0.0,
                                   ambiguous_policy: str = "unclear") -> str:
    """Pick the dominant realised horizon, with optional ambiguity filtering."""
    if not realised:
        return "unclear"
    clean = [(h, float(r)) for h, r in realised.items() if pd.notna(r) and np.isfinite(float(r))]
    if not clean:
        return "unclear"
    by_abs = sorted(clean, key=lambda kv: abs(kv[1]), reverse=True)
    h, r = by_abs[0]
    top_abs = abs(r)
    if top_abs < noise_floor:
        return "unclear"
    if len(by_abs) > 1 and dominance_margin > 0:
        second_abs = abs(by_abs[1][1])
        dominance = (top_abs - second_abs) / max(top_abs, 1e-12)
        if dominance < dominance_margin:
            return ambiguous_policy if ambiguous_policy in LAG_LABELS else "unclear"
    return _horizon_to_label(h)


def derive_lag_label_from_effect_curve(effects: Dict[str, float],
                                       confidences: Optional[Dict[str, float]] = None,
                                       noise_floor: float = 0.005,
                                       dominance_margin: float = 0.0,
                                       ambiguous_policy: str = "unclear") -> str:
    weighted = []
    for h, effect in effects.items():
        if pd.isna(effect) or not np.isfinite(float(effect)):
            continue
        weighted.append((h, abs(float(effect))))
    if not weighted:
        return "unclear"
    by_abs = sorted(weighted, key=lambda kv: kv[1], reverse=True)
    h, top_abs = by_abs[0]
    if top_abs < noise_floor:
        return "unclear"
    if len(by_abs) > 1 and dominance_margin > 0:
        second_abs = by_abs[1][1]
        dominance = (top_abs - second_abs) / max(top_abs, 1e-12)
        if dominance < dominance_margin:
            return ambiguous_policy if ambiguous_policy in LAG_LABELS else "unclear"
    return _horizon_to_label(h)


def derive_lag_soft_label_from_realised(realised: Dict[str, float],
                                        noise_floor: float = 0.005,
                                        temperature: float = 0.01) -> Dict[str, float]:
    clean = [(h, abs(float(r))) for h, r in realised.items() if pd.notna(r) and np.isfinite(float(r))]
    probs = {label: 0.0 for label in LAG_LABELS}
    if not clean or max(v for _, v in clean) < noise_floor:
        probs["unclear"] = 1.0
        return probs
    temp = max(float(temperature), 1e-9)
    logits = np.array([v / temp for _, v in clean], dtype=float)
    logits -= logits.max()
    weights = np.exp(logits)
    weights /= max(float(weights.sum()), 1e-12)
    for (h, _), w in zip(clean, weights):
        probs[_horizon_to_label(h)] += float(w)
    return probs


_EVENT_TYPE_LIST = [
    "earnings", "guidance", "analyst_rating", "product", "merger_acquisition",
    "regulation", "litigation", "management", "macro", "industry",
    "supply_chain", "market_sentiment", "risk_event", "other",
]
_IMPACT_DIR_LIST = ["bullish", "bearish", "neutral", "uncertain"]


def featurise(events_with_state: pd.DataFrame) -> pd.DataFrame:
    """Turn a frame with rows {event_type, impact_direction, relevance_score,
    importance_score, confidence, state_vol, state_rsi, state_ret20} into a
    numeric feature matrix (one-hot for the two categorical fields)."""
    df = events_with_state.copy()
    feats: Dict[str, np.ndarray] = {}
    for et in _EVENT_TYPE_LIST:
        feats[f"et_{et}"] = (df.get("event_type", "") == et).astype(np.int8).to_numpy()
    for d in _IMPACT_DIR_LIST:
        feats[f"dir_{d}"] = (df.get("impact_direction", "") == d).astype(np.int8).to_numpy()
    for col, default in [
        ("relevance_score", 0.0), ("importance_score", 0.0), ("confidence", 0.0),
        ("state_vol", 0.0), ("state_rsi", 50.0), ("state_ret20", 0.0),
    ]:
        feats[col] = df.get(col, pd.Series([default] * len(df))).astype(float).fillna(default).to_numpy()
    return pd.DataFrame(feats)


def derive_lag_labels_from_memory_bank(memory_bank: pd.DataFrame, config: "LagClassifierConfig") -> List[str]:
    causal_cols = {h: f"causal_effect_{h}d" for h in config.horizons if f"causal_effect_{h}d" in memory_bank.columns}
    causal_conf_cols = {h: f"causal_confidence_{h}d" for h in config.horizons if f"causal_confidence_{h}d" in memory_bank.columns}
    has_valid_estimator = "causal_effect_estimator" in memory_bank.columns and memory_bank["causal_effect_estimator"].astype(str).isin({"doubly_robust", "doubly_robust_multiclass_propensity", "stabilized_ipw_multiclass_propensity"}).any()
    if causal_cols and has_valid_estimator:
        labels: List[str] = []
        for _, row in memory_bank.iterrows():
            effects = {h: float(row.get(c, np.nan)) for h, c in causal_cols.items()}
            confidences = {h: float(row.get(c, 1.0)) for h, c in causal_conf_cols.items()}
            labels.append(derive_lag_label_from_effect_curve(
                effects,
                confidences=confidences,
                noise_floor=config.noise_floor,
                dominance_margin=config.dominance_margin,
                ambiguous_policy=config.ambiguous_policy,
            ))
        return labels

    realised_cols = {h: f"realised_ret_{h}d" for h in config.horizons if f"realised_ret_{h}d" in memory_bank.columns}
    if not realised_cols:
        raise ValueError("memory_bank lacks causal_effect_<h>d and realised_ret_<h>d columns")
    labels = []
    for _, row in memory_bank.iterrows():
        realised = {h: float(row.get(c, np.nan)) for h, c in realised_cols.items()}
        labels.append(derive_lag_label_from_realised(
            realised,
            noise_floor=config.noise_floor,
            dominance_margin=config.dominance_margin,
            ambiguous_policy=config.ambiguous_policy,
        ))
    return labels


@dataclass
class LagClassifierConfig:
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 10
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    random_state: int = 42
    device_type: str = "cpu"
    horizons: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    noise_floor: float = 0.005
    dominance_margin: float = 0.0
    ambiguous_policy: str = "unclear"


class LagClassifier:
    """LightGBM multiclass classifier over `LAG_LABELS`."""

    def __init__(self, config: Optional[LagClassifierConfig] = None):
        self.config = config or LagClassifierConfig()
        self._model = None
        self._classes: List[str] = list(LAG_LABELS)
        self._feature_columns: List[str] = []

    def _build(self):
        from lightgbm import LGBMClassifier  # type: ignore
        cfg = self.config
        return LGBMClassifier(
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            num_leaves=cfg.num_leaves,
            min_child_samples=cfg.min_child_samples,
            subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree,
            random_state=cfg.random_state,
            device_type=cfg.device_type,
            objective="multiclass",
            num_class=len(self._classes),
            verbosity=-1,
        )

    def _label_index(self, labels: List[str]) -> np.ndarray:
        idx = np.array([self._classes.index(l) if l in self._classes else self._classes.index("unclear")
                        for l in labels], dtype=np.int32)
        return idx

    def fit_from_memory_bank(self, memory_bank: pd.DataFrame) -> "LagClassifier":
        if memory_bank.empty:
            raise ValueError("memory_bank is empty")
        labels = derive_lag_labels_from_memory_bank(memory_bank, self.config)

        observed_classes = [c for c in LAG_LABELS if c in set(labels)]
        self._classes = observed_classes or ["unclear"]
        feats = featurise(memory_bank)
        self._feature_columns = list(feats.columns)
        y = self._label_index(labels)
        self._model = self._build()
        self._model.fit(feats, y)
        return self

    def predict_proba(self, events_with_state: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("model is not fitted")
        feats = featurise(events_with_state)
        for c in self._feature_columns:
            if c not in feats.columns:
                feats[c] = 0
        feats = feats[self._feature_columns]
        return np.asarray(self._model.predict_proba(feats), dtype=np.float32)

    def predict_label(self, events_with_state: pd.DataFrame) -> List[str]:
        probs = self.predict_proba(events_with_state)
        idx = probs.argmax(axis=1)
        return [self._classes[i] for i in idx]

    def expected_horizon_days(self, events_with_state: pd.DataFrame) -> np.ndarray:
        """Probability-weighted expected horizon in trading days."""
        probs = self.predict_proba(events_with_state)
        weights = np.array([LAG_TO_HORIZON_DAYS[c] for c in self._classes], dtype=np.float32)
        return probs @ weights

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "config": asdict(self.config),
            "classes": self._classes,
            "feature_columns": self._feature_columns,
            "model": self._model,
        }, p)

    @classmethod
    def load(cls, path: str) -> "LagClassifier":
        obj = joblib.load(path)
        cfg = LagClassifierConfig(**obj["config"])
        m = cls(cfg)
        m._classes = obj["classes"]
        m._feature_columns = obj["feature_columns"]
        m._model = obj["model"]
        return m

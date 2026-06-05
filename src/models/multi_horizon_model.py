"""
Module: src/models/multi_horizon_model.py  (V3, spec §16.3)

Lightweight wrapper that trains ONE underlying regressor per horizon and
exposes a unified `predict_all_horizons(X)` API. Used by:
    - `scripts/13_run_multi_horizon.py`
    - the multi-horizon ablation variants

We deliberately train INDEPENDENT models per horizon (rather than a shared
multi-output regressor) so that the architecture remains LightGBM-compatible
and each horizon stays interpretable. The ablation runner can compare
horizon-1-only / horizon-5-only / joint-blend variants from these same models.

Reference: microsoft/LightGBM (MIT) and dmlc/xgboost (Apache-2.0); no source
copied. The horizon-blend formula is self-implemented.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .lightgbm_model import LightGBMModel
from .xgb_model import XGBoostModel


@dataclass
class MultiHorizonConfig:
    backbone: str = "lightgbm"               # "lightgbm" | "xgboost"
    horizons: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    params: Dict[str, Any] = field(default_factory=dict)
    feature_columns: List[str] = field(default_factory=list)
    # Horizon-blend weights for the unified scalar signal. Default = inverse-horizon
    # (short horizons dominate). Override via config.
    blend_weights: Optional[Dict[int, float]] = None


def _normalise_weights(raw: Dict[int, float]) -> Dict[int, float]:
    s = float(sum(raw.values()))
    if s <= 0:
        return {k: 1.0 / len(raw) for k in raw}
    return {k: float(v) / s for k, v in raw.items()}


def default_blend_weights(horizons: List[int]) -> Dict[int, float]:
    raw = {h: 1.0 / float(h) for h in horizons}
    return _normalise_weights(raw)


class MultiHorizonModel:
    """Train one regressor per horizon; emit aligned predictions."""

    def __init__(self, config: MultiHorizonConfig):
        self.config = config
        self._models: Dict[int, Any] = {}
        if self.config.blend_weights is None:
            self.config.blend_weights = default_blend_weights(self.config.horizons)
        else:
            self.config.blend_weights = _normalise_weights(self.config.blend_weights)

    def _make_one(self):
        if self.config.backbone == "lightgbm":
            return LightGBMModel(params=dict(self.config.params),
                                 feature_columns=list(self.config.feature_columns))
        if self.config.backbone == "xgboost":
            return XGBoostModel(params=dict(self.config.params),
                                feature_columns=list(self.config.feature_columns))
        raise ValueError(f"unknown backbone: {self.config.backbone}")

    def fit(self, train_df: pd.DataFrame,
            val_df: Optional[pd.DataFrame] = None) -> "MultiHorizonModel":
        """`train_df` must contain feature columns + target_ret_<h>d for each h."""
        for h in self.config.horizons:
            tgt = f"target_ret_{h}d"
            tr = train_df.dropna(subset=[tgt])
            if tr.empty:
                continue
            model = self._make_one()
            eval_set = None
            if val_df is not None:
                vl = val_df.dropna(subset=[tgt])
                if not vl.empty:
                    eval_set = (vl[self.config.feature_columns],
                                vl[tgt].to_numpy())
            model.fit(tr, tr[tgt].to_numpy(), eval_set=eval_set)
            self._models[h] = model
        return self

    def predict_all_horizons(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._models:
            raise RuntimeError("model is not fitted")
        out = pd.DataFrame(index=X.index)
        for h, m in self._models.items():
            out[f"y_pred_h{h}"] = m.predict(X)
        return out

    def predict_blended(self, X: pd.DataFrame) -> np.ndarray:
        preds = self.predict_all_horizons(X)
        w = self.config.blend_weights or {}
        total = np.zeros(len(X), dtype=np.float64)
        for h in self.config.horizons:
            col = f"y_pred_h{h}"
            if col not in preds:
                continue
            total += float(w.get(h, 0.0)) * preds[col].to_numpy()
        return total

    def save(self, dir_path: str) -> None:
        p = Path(dir_path)
        p.mkdir(parents=True, exist_ok=True)
        for h, m in self._models.items():
            m.save(str(p / f"horizon_{h}.joblib"))
        meta = {
            "backbone": self.config.backbone,
            "horizons": list(self._models.keys()),
            "params": self.config.params,
            "feature_columns": self.config.feature_columns,
            "blend_weights": {int(k): float(v) for k, v in (self.config.blend_weights or {}).items()},
        }
        (p / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                     encoding="utf-8")

    @classmethod
    def load(cls, dir_path: str) -> "MultiHorizonModel":
        p = Path(dir_path)
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        cfg = MultiHorizonConfig(
            backbone=meta["backbone"],
            horizons=list(meta["horizons"]),
            params=meta.get("params", {}),
            feature_columns=meta.get("feature_columns", []),
            blend_weights={int(k): float(v) for k, v in meta.get("blend_weights", {}).items()} or None,
        )
        m = cls(cfg)
        loader = LightGBMModel.load if cfg.backbone == "lightgbm" else XGBoostModel.load
        for h in cfg.horizons:
            m._models[h] = loader(str(p / f"horizon_{h}.joblib"))
        return m

"""
Module: src/models/xgb_model.py

Reference:
- Repository: dmlc/xgboost (Apache-2.0)
- URL: https://github.com/dmlc/xgboost
- Usage: standard `XGBRegressor` public API; no source copied.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd


@dataclass
class XGBoostModel:
    params: Dict[str, Any] = field(default_factory=dict)
    feature_columns: List[str] = field(default_factory=list)
    _model: Any = None

    def fit(self, X: pd.DataFrame, y: np.ndarray,
            eval_set: Optional[tuple] = None) -> "XGBoostModel":
        from xgboost import XGBRegressor  # type: ignore
        self._model = XGBRegressor(**self.params)
        fit_kwargs: dict = {}
        if eval_set is not None:
            fit_kwargs["eval_set"] = [eval_set]
            fit_kwargs["verbose"] = False
        self._model.fit(X[self.feature_columns], y, **fit_kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return self._model.predict(X[self.feature_columns])

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump({"params": self.params,
                     "feature_columns": self.feature_columns,
                     "model": self._model}, path)

    @classmethod
    def load(cls, path: str) -> "XGBoostModel":
        obj = joblib.load(path)
        m = cls(params=obj["params"], feature_columns=obj["feature_columns"])
        m._model = obj["model"]
        return m

"""
Module: src/models/lightgbm_model.py

Reference:
- Repository: microsoft/LightGBM (MIT)
- URL: https://github.com/microsoft/LightGBM
- Usage: standard `LGBMRegressor` public API; no source copied.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd


@dataclass
class LightGBMModel:
    params: Dict[str, Any] = field(default_factory=dict)
    feature_columns: List[str] = field(default_factory=list)
    _model: Any = None

    def fit(self, X: pd.DataFrame, y: np.ndarray,
            eval_set: Optional[tuple] = None,
            categorical_feature: Optional[Sequence[str]] = None) -> "LightGBMModel":
        from lightgbm import LGBMRegressor  # type: ignore
        from lightgbm.basic import LightGBMError  # type: ignore

        fit_kwargs: dict = {}
        if eval_set is not None:
            fit_kwargs["eval_set"] = [eval_set]
        if categorical_feature is not None:
            fit_kwargs["categorical_feature"] = list(categorical_feature)

        params = dict(self.params)
        self._model = LGBMRegressor(**params)
        try:
            self._model.fit(X[self.feature_columns], y, **fit_kwargs)
        except LightGBMError as exc:
            if "No OpenCL device found" not in str(exc) or params.get("device_type") != "gpu":
                raise
            warnings.warn("LightGBM GPU requested but no OpenCL device was found; retrying on CPU.", RuntimeWarning)
            params["device_type"] = "cpu"
            self.params = params
            self._model = LGBMRegressor(**params)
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
    def load(cls, path: str) -> "LightGBMModel":
        obj = joblib.load(path)
        m = cls(params=obj["params"], feature_columns=obj["feature_columns"])
        m._model = obj["model"]
        return m

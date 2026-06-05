"""
Module: src/eval/classification_metrics.py

Spec §7.1 direction metrics: Direction Accuracy, Macro-F1, MCC.

Reference: scikit-learn (BSD-3) public API.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    mask = ~np.isnan(yt.astype(float)) & ~np.isnan(yp.astype(float))
    yt, yp = yt[mask].astype(int), yp[mask].astype(int)
    if len(yt) == 0:
        return {k: float("nan") for k in ("direction_acc", "macro_f1", "mcc")}
    return {
        "direction_acc": float(accuracy_score(yt, yp)),
        "macro_f1":      float(f1_score(yt, yp, average="macro", zero_division=0)),
        "mcc":           float(matthews_corrcoef(yt, yp)) if len(np.unique(yt)) > 1 else 0.0,
    }

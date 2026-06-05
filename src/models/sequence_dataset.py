"""
Module: src/models/sequence_dataset.py

Build (X, y) sliding-window arrays from the long-format price-feature frame.
Used by both the LSTM and PatchTST baselines (V2, spec §16.2).

Each window is constructed PER instrument so that no information leaks across
stocks. The window's last bar is at date t; the label is the realised
return(t, t+h) — which is already pre-computed as `target_ret_{h}d` by
`src/data/build_targets.py`.

References:
- pandas / numpy standard public APIs (BSD-3 / BSD-3); no source copied.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class SequenceArrays:
    X: np.ndarray            # (n_samples, window, n_features)  float32
    y: np.ndarray            # (n_samples,)                      float32
    dates: np.ndarray        # (n_samples,) np.datetime64
    instruments: np.ndarray  # (n_samples,) str
    feature_names: List[str]


def _norm_per_window(x: np.ndarray) -> np.ndarray:
    """Per-window z-score along the time axis (channel-independent).
    Helps neural models learn scale-invariant patterns."""
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (x - mu) / sd


def build_sequence_arrays(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
    window: int = 30,
    normalise: bool = True,
) -> SequenceArrays:
    """Slide a length-`window` window per instrument; emit (X, y) tensors.

    The window ENDS at date t (inclusive); the label is `df.loc[t, target_column]`,
    which is already the future return(t, t+h). No future feature ever appears
    in X (spec §9.1).
    """
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    if target_column not in df.columns:
        raise ValueError(f"missing target column: {target_column}")

    df = df.sort_values(["instrument", "datetime"]).reset_index(drop=True)
    feat_arr_all: list[np.ndarray] = []
    y_all: list[float] = []
    dt_all: list[np.datetime64] = []
    inst_all: list[str] = []

    for inst, g in df.groupby("instrument", sort=False):
        g = g.sort_values("datetime").reset_index(drop=True)
        feats = g[list(feature_columns)].to_numpy(dtype=np.float32, copy=False)
        targets = g[target_column].to_numpy(dtype=np.float32, copy=False)
        dates = g["datetime"].to_numpy()
        n = len(g)
        if n < window:
            continue
        for end in range(window - 1, n):
            x = feats[end - window + 1 : end + 1]
            y = targets[end]
            if not np.isfinite(y) or not np.all(np.isfinite(x)):
                continue
            if normalise:
                x = _norm_per_window(x)
            feat_arr_all.append(x.astype(np.float32))
            y_all.append(float(y))
            dt_all.append(dates[end])
            inst_all.append(str(inst))

    if not feat_arr_all:
        return SequenceArrays(
            X=np.zeros((0, window, len(feature_columns)), dtype=np.float32),
            y=np.zeros((0,), dtype=np.float32),
            dates=np.array([], dtype="datetime64[ns]"),
            instruments=np.array([], dtype=object),
            feature_names=list(feature_columns),
        )
    return SequenceArrays(
        X=np.stack(feat_arr_all, axis=0),
        y=np.asarray(y_all, dtype=np.float32),
        dates=np.asarray(dt_all),
        instruments=np.asarray(inst_all, dtype=object),
        feature_names=list(feature_columns),
    )

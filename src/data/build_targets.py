"""
Module: src/data/build_targets.py

Spec §9.1: targets are future returns return(t, t+h). Horizons are instrument
trading bars/sessions, not calendar days. Future values are ONLY used as labels —
they MUST NOT be fed back as features. The build_samples step is responsible for
guaranteeing that.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def build_targets(price_features: pd.DataFrame,
                  horizons: Iterable[int] = (1, 3, 5, 10)) -> pd.DataFrame:
    df = price_features.copy().sort_values(["instrument", "datetime"])
    close = df["close"].astype(float).replace(0, np.nan)
    for h in horizons:
        df[f"target_ret_{h}d"] = (
            close.groupby(df["instrument"])
              .transform(lambda s: s.shift(-h) / s - 1.0)
              .replace([np.inf, -np.inf], np.nan)
        )
        df[f"target_dir_{h}d"] = (df[f"target_ret_{h}d"] > 0).astype("Int8")
    return df.reset_index(drop=True)

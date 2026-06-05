"""
Module: src/models/simple_fusion_model.py

Baseline that concatenates raw event features (count / signal / confidence) with
price features and feeds a LightGBM regressor. Used as the 'raw_news_fusion'
ablation control (spec §8.1).
"""
from __future__ import annotations

from typing import List

import pandas as pd

from .lightgbm_model import LightGBMModel


class SimpleFusionModel(LightGBMModel):
    """LightGBM trained on the union of price features + raw event aggregates."""

    @staticmethod
    def default_feature_columns(df: pd.DataFrame) -> List[str]:
        price_cols = [c for c in df.columns if c.startswith((
            "ret_", "ma_", "close_over_ma_", "vol_", "rsi", "macd",
            "vol_ma_", "vol_ratio_", "high_low_range",
        ))]
        event_cols = [c for c in [
            "event_count", "event_signal", "event_confidence",
            "event_pos_count", "event_neg_count", "event_avg_age",
        ] if c in df.columns]
        return price_cols + event_cols

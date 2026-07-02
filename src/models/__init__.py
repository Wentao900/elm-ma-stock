"""Numerical baseline models (spec §6.2.2 + §16.2 V2 + §16.3 V3 upgrades)."""
from .lightgbm_model import LightGBMModel
from .xgb_model import XGBoostModel
from .simple_fusion_model import SimpleFusionModel
from .sequence_dataset import SequenceArrays, build_sequence_arrays
from .lstm_model import LSTMConfig, LSTMModel
from .patchtst_model import PatchTSTConfig, PatchTSTModel
from .multi_horizon_model import MultiHorizonConfig, MultiHorizonModel, default_blend_weights
from .residual_rank_deep import (
    ResidualRankFit,
    add_rank_targets,
    apply_residual_rank_deep,
    fit_residual_rank_deep,
)

__all__ = [
    "LightGBMModel", "XGBoostModel", "SimpleFusionModel",
    "SequenceArrays", "build_sequence_arrays",
    "LSTMConfig", "LSTMModel",
    "PatchTSTConfig", "PatchTSTModel",
    "MultiHorizonConfig", "MultiHorizonModel", "default_blend_weights",
    "ResidualRankFit", "add_rank_targets", "apply_residual_rank_deep", "fit_residual_rank_deep",
]

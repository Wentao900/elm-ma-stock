from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.chart_pipeline import ChartRenderConfig, build_chart_manifest, encode_chart_manifest_clip_pipeline
from src.models.residual_rank_deep import run
from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.48_run_residual_rank_deep_experiments")


EXPERIMENTS = {
    "residual_rank_tcn_price_only": {
        "backbone": "tcn",
        "context_features": "price_only",
        "curriculum": "plain",
        "chart_enabled": False,
    },
    "residual_rank_tcn_event_memory": {
        "backbone": "tcn",
        "context_features": "event_memory",
        "curriculum": "plain",
        "chart_enabled": False,
    },
    "residual_rank_tcn_event_memory_curriculum": {
        "backbone": "tcn",
        "context_features": "event_memory",
        "curriculum": "curriculum",
        "chart_enabled": False,
    },
    "residual_rank_patchtst_price_only": {
        "backbone": "patchtst",
        "context_features": "price_only",
        "curriculum": "plain",
        "chart_enabled": False,
    },
    "residual_rank_patchtst_event_memory": {
        "backbone": "patchtst",
        "context_features": "event_memory",
        "curriculum": "plain",
        "chart_enabled": False,
    },
    "residual_rank_patchtst_event_memory_curriculum": {
        "backbone": "patchtst",
        "context_features": "event_memory",
        "curriculum": "curriculum",
        "chart_enabled": False,
    },
    "residual_rank_dynamic_patchtst_event_memory_compact_rankfusion_l200": {
        "backbone": "dynamic_patchtst",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "seq_len": 60,
            "patch_len": 6,
            "stride": 3,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "dynamic_min_seq_len": 8,
            "dynamic_seq_gate_temperature": 2.0,
            "dynamic_horizon_min": 1.0,
            "dynamic_horizon_max": 10.0,
            "auxiliary_horizons": [1, 10],
            "auxiliary_horizon_loss_weight": 0.2,
            "auxiliary_horizon_sigma": 2.0,
        },
    },
    "residual_rank_dynamic_patchtst_event_memory_compact_rankfusion_l200_noaux": {
        "backbone": "dynamic_patchtst",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "seq_len": 60,
            "patch_len": 6,
            "stride": 3,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "dynamic_min_seq_len": 8,
            "dynamic_seq_gate_temperature": 2.0,
            "dynamic_horizon_min": 1.0,
            "dynamic_horizon_max": 10.0,
            "auxiliary_horizons": [],
            "auxiliary_horizon_loss_weight": 0.0,
            "auxiliary_horizon_sigma": 2.0,
        },
    },
    "residual_rank_dynamic_patchtst_event_memory_compact_rankfusion_l200_aux005": {
        "backbone": "dynamic_patchtst",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "seq_len": 60,
            "patch_len": 6,
            "stride": 3,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "dynamic_min_seq_len": 8,
            "dynamic_seq_gate_temperature": 2.0,
            "dynamic_horizon_min": 1.0,
            "dynamic_horizon_max": 10.0,
            "auxiliary_horizons": [1, 10],
            "auxiliary_horizon_loss_weight": 0.05,
            "auxiliary_horizon_sigma": 2.0,
        },
    },
    "residual_rank_dynamic_patchtst_event_memory_compact_rankfusion_l200_aux010": {
        "backbone": "dynamic_patchtst",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "seq_len": 60,
            "patch_len": 6,
            "stride": 3,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "dynamic_min_seq_len": 8,
            "dynamic_seq_gate_temperature": 2.0,
            "dynamic_horizon_min": 1.0,
            "dynamic_horizon_max": 10.0,
            "auxiliary_horizons": [1, 10],
            "auxiliary_horizon_loss_weight": 0.10,
            "auxiliary_horizon_sigma": 2.0,
        },
    },
    "residual_rank_chart_event_memory_curriculum": {
        "backbone": "chart_encoder",
        "context_features": "event_memory",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "base", "context_recipe": "base", "include_event_meta": False, "quality_gate": {"enabled": False}},
    },
    "residual_rank_chart_event_memory_compact_curriculum": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
    },
    "residual_rank_chart_counterfactual_event_memory_compact_rankfusion_l200": {
        "backbone": "chart_encoder",
        "context_features": "counterfactual_event_memory",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "counterfactual_compact", "context_recipe": "counterfactual_event_memory", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
    },
    "residual_rank_chart_counterfactual_eventmeta_rankfusion_l200": {
        "backbone": "chart_encoder",
        "context_features": "counterfactual_event_memory_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "counterfactual_eventmeta", "context_recipe": "counterfactual_event_memory_eventmeta", "include_event_meta": True, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
    },
    "residual_rank_chart_counterfactual_eventmeta_rankfusion_l200_cfloss": {
        "backbone": "chart_encoder",
        "context_features": "counterfactual_event_memory_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "counterfactual_eventmeta", "context_recipe": "counterfactual_event_memory_eventmeta", "include_event_meta": True, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_margin_loss_weight": 0.05,
            "counterfactual_incremental_loss_weight": 0.05,
        },
    },
    "residual_rank_counterfactual_case_encoder_eventmeta_l200": {
        "backbone": "counterfactual_case_encoder",
        "context_features": "counterfactual_case_tokens_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "counterfactual_case_eventmeta", "context_recipe": "counterfactual_case_tokens_eventmeta", "include_event_meta": True, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_case_top_k": 16,
            "hidden_dim": 192,
            "dropout": 0.15,
            "batch_size": 1024,
            "counterfactual_margin_loss_weight": 0.05,
            "counterfactual_incremental_loss_weight": 0.05,
        },
    },
    "residual_rank_counterfactual_case_encoder_eventmeta_heavy_l200": {
        "backbone": "counterfactual_case_encoder",
        "context_features": "counterfactual_case_tokens_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "counterfactual_case_eventmeta_heavy", "context_recipe": "counterfactual_case_tokens_eventmeta", "include_event_meta": True, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_case_top_k": 24,
            "hidden_dim": 256,
            "dropout": 0.10,
            "batch_size": 1536,
            "compile": True,
            "counterfactual_margin_loss_weight": 0.05,
            "counterfactual_incremental_loss_weight": 0.05,
        },
    },
    "residual_rank_counterfactual_case_encoder_eventmeta_gate_l200": {
        "backbone": "counterfactual_case_encoder",
        "context_features": "counterfactual_case_tokens_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "counterfactual_case_eventmeta_gate", "context_recipe": "counterfactual_case_tokens_eventmeta", "include_event_meta": True, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_case_top_k": 24,
            "hidden_dim": 256,
            "dropout": 0.10,
            "batch_size": 1536,
            "compile": True,
            "retrieval_gate_enabled": True,
            "retrieval_gate_max_delta": 0.12,
            "retrieval_gate_aux_weight": 0.05,
            "retrieval_gate_entropy_weight": 0.01,
            "retrieval_gate_abstain_target": 0.25,
            "retrieval_gate_delta_l2_weight": 0.05,
            "learned_counterfactual_retrieval": True,
            "learned_counterfactual_max_queries": 1500,
            "learned_counterfactual_candidates_per_query": 32,
            "learned_counterfactual_model_type": "ranker",
            "counterfactual_margin_loss_weight": 0.05,
            "counterfactual_incremental_loss_weight": 0.05,
        },
    },
    "residual_rank_counterfactual_case_encoder_eventmeta_gate_full_l200": {
        "backbone": "counterfactual_case_encoder",
        "context_features": "counterfactual_case_tokens_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "counterfactual_case_eventmeta_gate_full", "context_recipe": "counterfactual_case_tokens_eventmeta", "include_event_meta": True, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_case_top_k": 24,
            "hidden_dim": 256,
            "dropout": 0.10,
            "batch_size": 2048,
            "compile": True,
            "max_epochs": 12,
            "patience": 4,
            "retrieval_gate_enabled": True,
            "retrieval_gate_max_delta": 0.12,
            "retrieval_gate_aux_weight": 0.05,
            "retrieval_gate_entropy_weight": 0.01,
            "retrieval_gate_abstain_target": 0.25,
            "retrieval_gate_delta_l2_weight": 0.05,
            "learned_counterfactual_retrieval": True,
            "learned_counterfactual_max_queries": 12000,
            "learned_counterfactual_candidates_per_query": 96,
            "learned_counterfactual_model_type": "ranker",
            "counterfactual_margin_loss_weight": 0.05,
            "counterfactual_incremental_loss_weight": 0.05,
        },
    },
    "residual_rank_counterfactual_case_proto_eventmeta_l200": {
        "backbone": "tcn",
        "context_features": "counterfactual_case_proto_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "counterfactual_case_proto_eventmeta", "context_recipe": "counterfactual_case_proto_eventmeta", "include_event_meta": True, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_case_top_k": 24,
            "hidden_dim": 192,
            "dropout": 0.10,
            "batch_size": 4096,
            "max_epochs": 12,
            "patience": 4,
            "counterfactual_margin_loss_weight": 0.0,
            "counterfactual_incremental_loss_weight": 0.0,
        },
    },
    "residual_rank_counterfactual_case_proto_eventmeta_qg_l200": {
        "backbone": "tcn",
        "context_features": "counterfactual_case_proto_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {
            "name": "counterfactual_case_proto_eventmeta_qg",
            "context_recipe": "counterfactual_case_proto_eventmeta",
            "include_event_meta": True,
            "quality_gate": {"enabled": True, "threshold": 0.45, "fallback_recipe": "event_memory_compact"},
        },
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_case_top_k": 24,
            "hidden_dim": 192,
            "dropout": 0.10,
            "batch_size": 4096,
            "max_epochs": 12,
            "patience": 4,
            "counterfactual_margin_loss_weight": 0.0,
            "counterfactual_incremental_loss_weight": 0.0,
        },
    },
    "residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200": {
        "backbone": "tcn",
        "context_features": "counterfactual_case_proto_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {
            "name": "counterfactual_case_proto_eventmeta_qg_plus",
            "context_recipe": "counterfactual_case_proto_eventmeta",
            "include_event_meta": True,
            "quality_gate": {"enabled": True, "threshold": 0.45, "fallback_recipe": "event_memory_compact"},
        },
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_case_top_k": 24,
            "hidden_dim": 192,
            "dropout": 0.10,
            "batch_size": 4096,
            "max_epochs": 12,
            "patience": 4,
            "counterfactual_margin_loss_weight": 0.0,
            "counterfactual_incremental_loss_weight": 0.0,
        },
    },
    "residual_rank_counterfactual_case_proto_eventmeta_qg_plus_eventscope_l200": {
        "backbone": "tcn",
        "context_features": "counterfactual_case_proto_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {
            "name": "counterfactual_case_proto_eventmeta_qg_plus_eventscope",
            "context_recipe": "counterfactual_case_proto_eventmeta",
            "include_event_meta": True,
            "quality_gate": {"enabled": True, "threshold": 0.45, "fallback_recipe": "event_memory_compact"},
        },
        "fixed_lambda": 2.0,
        "activation_scope": "scope_event",
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_case_top_k": 24,
            "hidden_dim": 192,
            "dropout": 0.10,
            "batch_size": 4096,
            "max_epochs": 12,
            "patience": 4,
            "counterfactual_margin_loss_weight": 0.0,
            "counterfactual_incremental_loss_weight": 0.0,
        },
    },
    "residual_rank_dynamic_patchtst_case_proto_eventmeta_l200": {
        "backbone": "dynamic_patchtst",
        "context_features": "counterfactual_case_proto_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": False,
        "data_recipe": {"name": "counterfactual_case_proto_eventmeta_dyn", "context_recipe": "counterfactual_case_proto_eventmeta", "include_event_meta": True, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "counterfactual_case_top_k": 24,
            "seq_len": 60,
            "patch_len": 6,
            "stride": 3,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "hidden_dim": 192,
            "dropout": 0.10,
            "batch_size": 2048,
            "dynamic_min_seq_len": 8,
            "dynamic_seq_gate_temperature": 2.0,
            "dynamic_horizon_min": 1.0,
            "dynamic_horizon_max": 10.0,
            "auxiliary_horizons": [1, 10],
            "auxiliary_horizon_loss_weight": 0.10,
            "auxiliary_horizon_sigma": 2.0,
            "counterfactual_margin_loss_weight": 0.0,
            "counterfactual_incremental_loss_weight": 0.0,
        },
    },
    "residual_rank_chart_eventmeta_curriculum": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_eventmeta",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "eventmeta", "context_recipe": "eventmeta", "include_event_meta": True, "quality_gate": {"enabled": False}},
    },
    "residual_rank_chart_quality_gated_curriculum": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_quality_gated",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "quality_gated", "context_recipe": "quality_gated", "include_event_meta": False, "quality_gate": {"enabled": True, "threshold": 0.35, "fallback_recipe": "event_memory_compact"}},
    },
    "residual_rank_chart_event_memory_compact_fixedlambda": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.1,
        "activation_scope": None,
    },
    "residual_rank_chart_event_memory_compact_eventscope": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.1,
        "activation_scope": "scope_event",
    },
    "residual_rank_chart_event_memory_compact_rankfusion": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 1.0,
        "activation_scope": None,
        "fusion_mode": "rank",
    },
    "residual_rank_chart_event_memory_compact_rankfusion_eventscope": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 1.0,
        "activation_scope": "scope_event",
        "fusion_mode": "rank",
    },
    "residual_rank_chart_event_memory_compact_rankfusion_l025": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.25,
        "activation_scope": None,
        "fusion_mode": "rank",
    },
    "residual_rank_chart_event_memory_compact_rankfusion_l050": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.5,
        "activation_scope": None,
        "fusion_mode": "rank",
    },
    "residual_rank_chart_event_memory_compact_rankfusion_l150": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 1.5,
        "activation_scope": None,
        "fusion_mode": "rank",
    },
    "residual_rank_chart_event_memory_compact_rankfusion_l200": {
        "backbone": "chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
    },
    "residual_rank_dynamic_chart_event_memory_compact_rankfusion_l200": {
        "backbone": "dynamic_chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
    },
    "residual_rank_dynamic_chart_event_memory_compact_rankfusion_l200_aux010": {
        "backbone": "dynamic_chart_encoder",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "auxiliary_horizons": [1, 10],
            "auxiliary_horizon_loss_weight": 0.10,
            "auxiliary_horizon_sigma": 2.0,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_aux010": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "auxiliary_horizons": [1, 10],
            "auxiliary_horizon_loss_weight": 0.10,
            "auxiliary_horizon_sigma": 2.0,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_scoremoe": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_score_blend_weight": 1.0,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_rankmoe": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_rank_moe_in_fusion": True,
            "multiscale_rank_moe_alpha": 0.35,
            "chart_expert_rank_loss_weight": 0.20,
            "multiscale_score_blend_weight": 0.0,
            "multiscale_expert_train_blend_weight": 0.15,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_rankmoe_a060": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_rank_moe_in_fusion": True,
            "multiscale_rank_moe_alpha": 0.60,
            "chart_expert_rank_loss_weight": 0.20,
            "multiscale_score_blend_weight": 0.0,
            "multiscale_expert_train_blend_weight": 0.15,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_gatefusion": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_rank_moe_in_fusion": True,
            "multiscale_rank_moe_alpha": 0.60,
            "chart_expert_rank_loss_weight": 0.20,
            "multiscale_score_blend_weight": 0.0,
            "multiscale_expert_train_blend_weight": 0.15,
            "samplewise_base_moe_gate_enabled": True,
            "samplewise_gate_router_weight": 0.45,
            "samplewise_gate_entropy_weight": 0.25,
            "samplewise_gate_conf_weight": 0.20,
            "samplewise_gate_event_weight": 0.10,
            "samplewise_gate_floor": 0.05,
            "samplewise_gate_cap": 0.95,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_rankscoregate": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_rank_moe_in_fusion": True,
            "multiscale_rank_moe_alpha": 0.60,
            "chart_expert_rank_loss_weight": 0.20,
            "multiscale_score_blend_weight": 0.0,
            "multiscale_expert_train_blend_weight": 0.15,
            "samplewise_rankscore_gate_enabled": True,
            "samplewise_gate_router_weight": 0.45,
            "samplewise_gate_entropy_weight": 0.25,
            "samplewise_gate_conf_weight": 0.20,
            "samplewise_gate_event_weight": 0.10,
            "samplewise_gate_floor": 0.05,
            "samplewise_gate_cap": 0.95,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_monogate": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_rank_moe_in_fusion": True,
            "multiscale_rank_moe_alpha": 0.60,
            "chart_expert_rank_loss_weight": 0.20,
            "multiscale_score_blend_weight": 0.0,
            "multiscale_expert_train_blend_weight": 0.15,
            "samplewise_rankscore_gate_enabled": True,
            "preference_gate_mode": "monotonic",
            "preference_train_blend_weight": 0.10,
            "samplewise_gate_floor": 0.05,
            "samplewise_gate_cap": 0.95,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_monogate_reg": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_rank_moe_in_fusion": True,
            "multiscale_rank_moe_alpha": 0.60,
            "chart_expert_rank_loss_weight": 0.20,
            "multiscale_score_blend_weight": 0.0,
            "multiscale_expert_train_blend_weight": 0.15,
            "samplewise_rankscore_gate_enabled": True,
            "preference_gate_mode": "monotonic",
            "preference_train_blend_weight": 0.10,
            "preference_gate_reg_weight": 0.20,
            "preference_gate_target": 0.10,
            "preference_gate_event_relief": 0.50,
            "samplewise_gate_floor": 0.05,
            "samplewise_gate_cap": 0.95,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_binaryswitch": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_rank_moe_in_fusion": True,
            "multiscale_rank_moe_alpha": 0.60,
            "chart_expert_rank_loss_weight": 0.20,
            "multiscale_score_blend_weight": 0.0,
            "multiscale_expert_train_blend_weight": 0.15,
            "samplewise_rankscore_gate_enabled": True,
            "binary_switch_gate_enabled": True,
            "preference_gate_mode": "monotonic",
            "preference_switch_train_blend_weight": 0.10,
            "preference_gate_reg_weight": 0.10,
            "preference_gate_target": 0.20,
            "preference_gate_event_relief": 0.60,
            "samplewise_gate_floor": 0.05,
            "samplewise_gate_cap": 0.95,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_defergate": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_rank_moe_in_fusion": True,
            "multiscale_rank_moe_alpha": 0.60,
            "chart_expert_rank_loss_weight": 0.20,
            "multiscale_score_blend_weight": 0.0,
            "multiscale_expert_train_blend_weight": 0.15,
            "samplewise_rankscore_gate_enabled": True,
            "defer_gate_enabled": True,
            "defer_gate_mode": "monotonic",
            "defer_train_blend_weight": 0.08,
            "defer_gate_reg_weight": 0.20,
            "defer_gate_target_scale": 1.0,
            "defer_gate_target_bias": 0.0,
            "defer_gate_threshold": 0.55,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_subpop": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 2.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "multiscale_rank_moe_in_fusion": True,
            "multiscale_rank_moe_alpha": 0.60,
            "chart_expert_rank_loss_weight": 0.20,
            "multiscale_score_blend_weight": 0.0,
            "multiscale_expert_train_blend_weight": 0.15,
            "samplewise_rankscore_gate_enabled": True,
            "subpopulation_moe_enabled": True,
            "subpop_conf_threshold": 0.45,
            "subpop_router_threshold": 0.34,
            "subpop_entropy_threshold": 0.00,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_basecorrector": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "basecorrector_enabled": True,
            "basecorrector_max_delta": 0.10,
            "basecorrector_alpha_cap": 0.20,
            "basecorrector_aux_weight": 0.05,
            "basecorrector_alpha_weight": 0.10,
            "basecorrector_delta_weight": 0.05,
            "basecorrector_base_deviation_weight": 0.10,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_basecorrector_localpair": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "basecorrector_enabled": True,
            "basecorrector_max_delta": 0.10,
            "basecorrector_alpha_cap": 0.20,
            "basecorrector_aux_weight": 0.05,
            "basecorrector_alpha_weight": 0.10,
            "basecorrector_delta_weight": 0.05,
            "basecorrector_base_deviation_weight": 0.10,
            "basecorrector_local_pair_gap": 24,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_localtopk_reranker": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "local_reranker_enabled": True,
            "local_reranker_max_delta": 0.10,
            "local_reranker_aux_weight": 0.05,
            "local_reranker_delta_weight": 0.01,
            "local_reranker_pair_gap": 24,
        },
    },
    "residual_rank_multiscale_chart_event_memory_compact_rankfusion_l200_localsoft_reranker": {
        "backbone": "multiscale_chart_encoder_3s",
        "context_features": "event_memory_compact",
        "curriculum": "curriculum",
        "chart_enabled": True,
        "data_recipe": {"name": "compact", "context_recipe": "compact", "include_event_meta": False, "quality_gate": {"enabled": False}},
        "fixed_lambda": 0.0,
        "activation_scope": None,
        "fusion_mode": "rank",
        "overrides": {
            "multiscale_chart_candles": [10, 30, 60],
            "multiscale_router_temperature": 0.7,
            "chart_router_entropy_weight": -0.01,
            "local_reranker_enabled": True,
            "local_reranker_selector_enabled": True,
            "local_reranker_max_delta": 0.10,
            "local_reranker_aux_weight": 0.05,
            "local_reranker_delta_weight": 0.01,
            "local_reranker_pair_gap": 24,
            "local_reranker_selector_weight": 0.05,
            "local_reranker_selector_target": 0.15,
            "local_reranker_selector_bandwidth": 48,
            "local_reranker_candidate_topk": 96,
            "local_reranker_candidate_margin": 48,
            "local_reranker_selector_threshold": 0.5,
        },
    },
}


def make_cfg(base_cfg: dict, experiment_name: str) -> dict:
    spec = EXPERIMENTS[experiment_name]
    cfg = copy.deepcopy(base_cfg)
    deep = cfg.setdefault("residual_rank_deep", {})
    deep["backbone"] = spec["backbone"]
    deep["context_features"] = spec["context_features"]
    deep["curriculum"] = spec["curriculum"]
    deep["output_prefix"] = experiment_name
    deep["variant_specs"] = [{"model_name": experiment_name, "selection_scope": None, "activation_scope": spec.get("activation_scope")}]
    if "data_recipe" in spec:
        deep["data_recipe"] = copy.deepcopy(spec["data_recipe"])
    if "fixed_lambda" in spec:
        deep["fixed_lambdas"] = {experiment_name: float(spec["fixed_lambda"])}
    if "fusion_mode" in spec:
        deep["fusion_mode"] = spec["fusion_mode"]
    for key, value in spec.get("overrides", {}).items():
        deep[key] = copy.deepcopy(value)
    deep.setdefault("throughput_mode", True)
    deep.setdefault("pin_memory_tensors", True)
    deep.setdefault("truncate_large_batches", False)
    deep.setdefault("float32_matmul_precision", "high")
    deep.setdefault("train_loader_workers", 4)
    deep.setdefault("train_loader_prefetch_factor", 4)
    deep.setdefault("train_loader_persistent_workers", True)
    if "chart" in str(spec["backbone"]) or "counterfactual" in str(spec.get("context_features", "")):
        deep.setdefault("compile", True)
    chart = deep.setdefault("chart_encoder", {})
    chart["enabled"] = bool(spec["chart_enabled"])
    return cfg


def collect_summary(results_dir: Path, experiments: list[str], horizons: list[int]) -> pd.DataFrame:
    rows = []
    for experiment in experiments:
        for horizon in horizons:
            path = results_dir / f"{experiment}_eval_h{horizon}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df["experiment"] = experiment
            df["horizon"] = horizon
            rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _truncate_parquet(src: str, dst: str, rows: int) -> None:
    table = pq.read_table(src)
    df = table.to_pandas()
    if "datetime" in df.columns and "instrument" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df["instrument"] = df["instrument"].astype(str)
        counts = (
            df.dropna(subset=["datetime"])
            .groupby("instrument", sort=False)
            .size()
            .sort_values(ascending=False)
        )
        chosen: list[str] = []
        total = 0
        for instrument, cnt in counts.items():
            chosen.append(str(instrument))
            total += int(cnt)
            if total >= rows:
                break
        df = (
            df[df["instrument"].isin(chosen)]
            .sort_values(["instrument", "datetime"])
            .groupby("instrument", sort=False)
            .head(max(1, rows // max(len(chosen), 1)) + 64)
            .reset_index(drop=True)
        )
        if len(df) > rows:
            df = df.head(rows).copy()
        table = pa.Table.from_pandas(df, preserve_index=False)
    elif "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df = df.sort_values(["datetime", "instrument"] if "instrument" in df.columns else ["datetime"]).copy()
        unique_dates = sorted(df["datetime"].dropna().dt.normalize().unique().tolist())
        if len(unique_dates) > 0:
            take_dates = min(len(unique_dates), max(30, int(rows ** 0.5)))
            date_idx = np.linspace(0, len(unique_dates) - 1, take_dates).round().astype(int)
            picked_dates = [unique_dates[i] for i in sorted(set(date_idx.tolist()))]
            per_date = max(1, rows // max(len(picked_dates), 1))
            buckets = [df[df["datetime"].dt.normalize().eq(pd.Timestamp(dt))].head(per_date) for dt in picked_dates]
            df = pd.concat(buckets, ignore_index=True).head(rows) if buckets else df.head(rows)
        table = pa.Table.from_pandas(df, preserve_index=False)
    else:
        table = table.slice(0, rows)
    out = Path(dst)
    ensure_dir(out)
    pq.write_table(table, out)
    return df if "df" in locals() else table.to_pandas()


def _build_smoke_splits(pred_path: str) -> dict:
    df = pd.read_parquet(pred_path, columns=["datetime"])
    dates = pd.to_datetime(df["datetime"], errors="coerce").dropna().sort_values().dt.normalize().drop_duplicates().to_list()
    if len(dates) < 30:
        raise ValueError(f"smoke run needs at least 30 unique dates, got {len(dates)}")
    train_end = dates[max(1, int(len(dates) * 0.60)) - 1]
    val_start = dates[max(1, int(len(dates) * 0.60))]
    val_end = dates[max(int(len(dates) * 0.80), int(len(dates) * 0.60) + 1) - 1]
    test_start = dates[max(int(len(dates) * 0.80), int(len(dates) * 0.60) + 1)]
    test_end = dates[-1]
    return {
        "splits": {
            "train_end": str(train_end.date()),
            "validation_start": str(val_start.date()),
            "validation_end": str(val_end.date()),
            "final_test_start": str(test_start.date()),
            "final_test_end": str(test_end.date()),
        },
        "walk_forward": {
            "purge_days": 0,
            "embargo_days": 0,
            "folds": [
                {
                    "name": "smoke_fold",
                    "train_end": str(train_end.date()),
                    "validation_start": str(val_start.date()),
                    "validation_end": str(val_end.date()),
                    "test_start": str(test_start.date()),
                    "test_end": str(test_end.date()),
                }
            ],
        },
    }


def _truncate_chart_embeddings(src: str, dst: str, keep_keys: pd.DataFrame) -> None:
    emb = pd.read_parquet(src)
    emb["datetime"] = pd.to_datetime(emb["datetime"], errors="coerce").dt.normalize()
    emb["instrument"] = emb["instrument"].astype(str)
    keys = keep_keys.copy()
    keys["datetime"] = pd.to_datetime(keys["datetime"], errors="coerce").dt.normalize()
    keys["instrument"] = keys["instrument"].astype(str)
    out_df = emb.merge(keys[["datetime", "instrument"]].drop_duplicates(), on=["datetime", "instrument"], how="inner")
    out = Path(dst)
    ensure_dir(out)
    out_df.to_parquet(out, index=False)


def _build_smoke_multiscale_chart_embeddings(
    *,
    chart_level: str,
    horizon: int,
    experiment: str,
    keep_keys: pd.DataFrame,
    candles_list: list[int],
) -> str:
    sample_path = Path(f"artifacts/universe_expansion/stock_day_samples_{chart_level}_h{horizon}.parquet")
    price_path = Path(f"artifacts/universe_expansion/price_panel_{chart_level}.parquet")
    if not sample_path.exists() or not price_path.exists():
        raise FileNotFoundError(f"missing smoke multiscale source files: sample={sample_path} price={price_path}")
    samples = pd.read_parquet(sample_path)
    samples["datetime"] = pd.to_datetime(samples["datetime"], errors="coerce").dt.normalize()
    samples["instrument"] = samples["instrument"].astype(str)
    keys = keep_keys.copy()
    keys["datetime"] = pd.to_datetime(keys["datetime"], errors="coerce").dt.normalize()
    keys["instrument"] = keys["instrument"].astype(str)
    samples = samples.merge(keys[["datetime", "instrument"]].drop_duplicates(), on=["datetime", "instrument"], how="inner")
    price_panel = pd.read_parquet(price_path)
    price_panel["datetime"] = pd.to_datetime(price_panel["datetime"], errors="coerce").dt.normalize()
    price_panel["instrument"] = price_panel["instrument"].astype(str)
    base_out = f"artifacts/smoke/{chart_level}_{experiment}_h{horizon}_chart_embeddings.parquet"
    for candles in candles_list:
        out_path = Path(base_out.replace(f"_h{horizon}", f"_c{candles}_h{horizon}"))
        manifest = build_chart_manifest(samples[["datetime", "instrument"]], horizon, out_path.parent / f"cache_c{candles}", candles=candles)
        render_cfg = ChartRenderConfig(image_size=64, candles=candles, include_volume=True, include_ma=True)
        embeddings = encode_chart_manifest_clip_pipeline(
            manifest,
            price_panel,
            render_cfg,
            encoder_name="/root/autodl-tmp/elm-ma-stock/clip-vit-base-patch32",
            embedding_dim=512,
            device="cuda",
            render_batch_size=1024,
            encode_batch_size=512,
            queue_size=8,
        )
        ensure_dir(out_path)
        embeddings.to_parquet(out_path, index=False)
    return base_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_revision_cross_universe.yaml")
    ap.add_argument("--universe", default="csi300", choices=["csi300", "csi500", "csi1000"])
    ap.add_argument("--chart-level", default=None)
    ap.add_argument("--horizons", default="5")
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS))
    ap.add_argument("--smoke-rows", type=int, default=None)
    args = ap.parse_args()
    base_cfg = load_yaml(args.config)
    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    experiments = [x.strip() for x in args.experiments.split(",") if x.strip()]
    for experiment in experiments:
        if experiment not in EXPERIMENTS:
            raise ValueError(f"unknown experiment: {experiment}")
        cfg = make_cfg(base_cfg, experiment)
        if args.chart_level:
            cfg.setdefault("paths", {})["chart_embeddings_template"] = f"artifacts/universe_expansion/chart_embeddings_{args.chart_level}_h{{h}}.parquet"
        if args.smoke_rows is not None and args.smoke_rows > 0:
            src_pred = cfg["paths"]["calibration_prediction_template"].format(h=horizons[0], universe=args.universe)
            smoke_pred = f"artifacts/smoke/{args.universe}_{experiment}_h{horizons[0]}_pred.parquet"
            smoke_df = _truncate_parquet(src_pred, smoke_pred, args.smoke_rows)
            cfg["paths"]["calibration_prediction_template"] = smoke_pred.replace(f"h{horizons[0]}", "h{h}")
            aux_horizons = [
                int(h)
                for h in cfg.get("residual_rank_deep", {}).get("auxiliary_horizons", [])
                if int(h) != int(horizons[0])
            ]
            for aux_h in aux_horizons:
                src_aux = cfg["paths"]["calibration_prediction_template"].replace(f"h{{h}}", f"h{aux_h}") if "h{h}" in cfg["paths"]["calibration_prediction_template"] else cfg["paths"]["calibration_prediction_template"].format(h=aux_h, universe=args.universe)
                src_aux = base_cfg["paths"]["calibration_prediction_template"].format(h=aux_h, universe=args.universe)
                smoke_aux = f"artifacts/smoke/{args.universe}_{experiment}_h{aux_h}_pred.parquet"
                _truncate_parquet(src_aux, smoke_aux, args.smoke_rows)
            smoke_split_cfg = _build_smoke_splits(smoke_pred)
            cfg["splits"] = smoke_split_cfg["splits"]
            cfg["walk_forward"] = smoke_split_cfg["walk_forward"]
            if args.chart_level:
                if str(cfg.get("residual_rank_deep", {}).get("backbone", "")).startswith("multiscale_chart"):
                    candles_list = [int(x) for x in cfg.get("residual_rank_deep", {}).get("multiscale_chart_candles", [10, 30, 60])]
                    smoke_emb = _build_smoke_multiscale_chart_embeddings(
                        chart_level=args.chart_level,
                        horizon=horizons[0],
                        experiment=experiment,
                        keep_keys=smoke_df[["datetime", "instrument"]],
                        candles_list=candles_list,
                    )
                    cfg["paths"]["chart_embeddings_template"] = smoke_emb.replace(f"h{horizons[0]}", "h{h}")
                else:
                    src_emb = cfg["paths"]["chart_embeddings_template"].format(h=horizons[0])
                    smoke_emb = f"artifacts/smoke/{args.chart_level}_{experiment}_h{horizons[0]}_chart_embeddings.parquet"
                    _truncate_chart_embeddings(src_emb, smoke_emb, smoke_df[["datetime", "instrument"]])
                    cfg["paths"]["chart_embeddings_template"] = smoke_emb.replace(f"h{horizons[0]}", "h{h}")
            smoke_seq_len = min(int(cfg.get("residual_rank_deep", {}).get("seq_len", 30)), 10)
            if str(cfg.get("residual_rank_deep", {}).get("backbone", "")).startswith("dynamic_patchtst"):
                smoke_seq_len = min(int(cfg.get("residual_rank_deep", {}).get("seq_len", 30)), 20)
            cfg.setdefault("residual_rank_deep", {})["seq_len"] = smoke_seq_len
            cfg["residual_rank_deep"]["max_epochs"] = min(int(cfg.get("residual_rank_deep", {}).get("max_epochs", 30)), 5)
            cfg["residual_rank_deep"]["patience"] = min(int(cfg.get("residual_rank_deep", {}).get("patience", 5)), 2)
            smoke_batch_cap = 4096
            backbone_name = str(cfg.get("residual_rank_deep", {}).get("backbone", ""))
            if "chart" in backbone_name:
                smoke_batch_cap = 16384
                cfg["residual_rank_deep"]["max_dates_per_batch"] = max(int(cfg.get("residual_rank_deep", {}).get("max_dates_per_batch", 4)), 32)
                cfg["residual_rank_deep"]["max_names_per_date"] = max(int(cfg.get("residual_rank_deep", {}).get("max_names_per_date", 1024)), 4096)
                cfg["residual_rank_deep"]["chart_inference_batch_size"] = max(int(cfg.get("residual_rank_deep", {}).get("chart_inference_batch_size", 4096)), 16384)
            cfg["residual_rank_deep"]["batch_size"] = min(int(cfg.get("residual_rank_deep", {}).get("batch_size", 4096)), smoke_batch_cap)
            cfg["residual_rank_deep"]["throughput_mode"] = True
            cfg["residual_rank_deep"]["pin_memory_tensors"] = True
            cfg["residual_rank_deep"]["truncate_large_batches"] = False
            cfg["residual_rank_deep"]["float32_matmul_precision"] = "high"
        for horizon in horizons:
            log.info("run experiment=%s universe=%s horizon=%s", experiment, args.universe, horizon)
            run(cfg, horizon, args.universe)
            log.info("finished experiment=%s universe=%s horizon=%s", experiment, args.universe, horizon)
    results_dir = Path(base_cfg["paths"].get("results_dir", "results").format(universe=args.universe))
    summary = collect_summary(results_dir, experiments, horizons)
    summary_path = results_dir / "residual_rank_deep_summary.csv"
    ensure_dir(summary_path)
    summary.to_csv(summary_path, index=False)
    log.info("summary_written path=%s rows=%s", summary_path, len(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

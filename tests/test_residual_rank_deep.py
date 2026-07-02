import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.data.chart_pipeline import (
    ChartRenderConfig,
    build_chart_manifest,
    deterministic_chart_embedding,
    encode_chart_manifest,
    merge_chart_embeddings,
    render_chart_array,
    render_manifest_images,
)
from src.models.residual_rank_deep import (
    CounterfactualCaseEncoder,
    DynamicChartBackbone,
    DynamicPatchTSTBackbone,
    MonotonicPreferenceGate,
    MultiScaleChartBackbone,
    ResidualRankPatchTSTBackbone,
    _add_counterfactual_memory_features,
    counterfactual_incremental_alignment_loss,
    counterfactual_margin_consistency_loss,
    _subpopulation_moe_mask,
    _samplewise_base_moe_gate,
    _multiscale_rank_moe_component,
    _predicted_horizon_weights,
    _add_event_meta_features,
    _infer_context_columns,
    derive_sample_quality,
    make_residual_rank_sequence_batch,
    sampled_pairwise_logistic_rank_loss,
)

torch = pytest.importorskip("torch", reason="Residual rank deep tests need torch")


def _price_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=8)
    rows = []
    for inst in ["A", "B"]:
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "datetime": dt,
                    "instrument": inst,
                    "open": 10 + i,
                    "high": 10.5 + i,
                    "low": 9.5 + i,
                    "close": 10.2 + i,
                    "volume": 1000 + 10 * i,
                    "ma_5": 10 + i * 0.8,
                    "ma_20": 10 + i * 0.7,
                    "target": 0.01 * (i + 1),
                    "base_pred": 0.02 * i,
                    "ret_1d": 0.001 * i,
                    "f1": float(i),
                    "f2": float(i + 1),
                }
            )
    return pd.DataFrame(rows)


def test_patchtst_residual_rank_backbone_shape():
    model = ResidualRankPatchTSTBackbone(
        input_dim=4,
        seq_len=12,
        patch_len=4,
        stride=2,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        dropout=0.1,
    )
    x = torch.randn(5, 12, 4)
    y = model(x)
    assert y.shape == (5, model.output_dim)


def test_dynamic_patchtst_backbone_shape_and_context_response():
    model = DynamicPatchTSTBackbone(
        input_dim=4,
        seq_len=12,
        patch_len=4,
        stride=2,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        dropout=0.1,
        context_dim=3,
        min_effective_len=3.0,
        gate_temperature=1.5,
        horizon_min=1.0,
        horizon_max=10.0,
    )
    x = torch.randn(5, 12, 4)
    c1 = torch.zeros(5, 3)
    c2 = torch.ones(5, 3)
    y1 = model(x, c1)
    y2 = model(x, c2)
    assert y1.shape == (5, model.output_dim)
    assert y2.shape == (5, model.output_dim)
    assert not torch.allclose(y1, y2)


def test_dynamic_patchtst_backbone_aux_outputs_are_valid():
    model = DynamicPatchTSTBackbone(
        input_dim=4,
        seq_len=12,
        patch_len=4,
        stride=2,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        dropout=0.1,
        context_dim=2,
        min_effective_len=3.0,
        gate_temperature=1.5,
        horizon_min=1.0,
        horizon_max=10.0,
    )
    x = torch.randn(4, 12, 4)
    c = torch.randn(4, 2)
    y, aux = model.forward_with_aux(x, c)
    assert y.shape == (4, model.output_dim)
    assert set(aux) == {"dynamic_effective_len", "dynamic_adjusted_len", "dynamic_gate_tau", "dynamic_gate_mean", "predicted_horizon"}
    assert aux["dynamic_effective_len"].shape == (4,)
    assert aux["dynamic_adjusted_len"].shape == (4,)
    assert aux["dynamic_gate_tau"].shape == (4,)
    assert aux["dynamic_gate_mean"].shape == (4,)
    assert aux["predicted_horizon"].shape == (4,)
    assert torch.all(aux["dynamic_effective_len"] >= 3.0)
    assert torch.all(aux["dynamic_effective_len"] <= 12.0)
    assert torch.all(aux["dynamic_adjusted_len"] >= 3.0)
    assert torch.all(aux["dynamic_adjusted_len"] <= 12.0)
    assert torch.all(aux["predicted_horizon"] >= 1.0)
    assert torch.all(aux["predicted_horizon"] <= 10.0)


def test_dynamic_chart_backbone_aux_outputs_are_valid():
    model = DynamicChartBackbone(
        input_dim=8,
        hidden_dim=16,
        dropout=0.1,
        context_dim=3,
        horizon_min=1.0,
        horizon_max=10.0,
    )
    chart_x = torch.randn(4, 8)
    context_x = torch.randn(4, 3)
    y, aux = model.forward_with_aux(chart_x, context_x)
    assert y.shape == (4, model.output_dim)
    assert set(aux) == {"chart_time_gate", "chart_gate_tau", "chart_predicted_horizon"}
    assert torch.all(aux["chart_time_gate"] >= 0.0)
    assert torch.all(aux["chart_time_gate"] <= 1.0)
    assert torch.all(aux["chart_predicted_horizon"] >= 1.0)
    assert torch.all(aux["chart_predicted_horizon"] <= 10.0)


def test_dynamic_chart_horizon_weights_follow_predicted_horizon():
    aux = {"chart_predicted_horizon": torch.tensor([1.2, 5.1, 9.4], dtype=torch.float32)}
    weights = _predicted_horizon_weights(aux, [1, 10], device="cpu", sigma=1.5)
    assert weights is not None
    assert weights.shape == (3, 2)
    assert weights[0, 0] > weights[0, 1]
    assert weights[2, 1] > weights[2, 0]


def test_multiscale_chart_backbone_router_outputs_are_valid():
    model = MultiScaleChartBackbone(
        input_dim=24,
        hidden_dim=16,
        dropout=0.1,
        context_dim=3,
        num_scales=3,
        router_temperature=0.7,
        horizon_min=1.0,
        horizon_max=10.0,
    )
    chart_x = torch.randn(4, 24)
    context_x = torch.randn(4, 3)
    y, aux = model.forward_with_aux(chart_x, context_x)
    assert y.shape == (4, model.output_dim)
    assert set(aux) == {
        "chart_router_entropy",
        "chart_router_max_weight",
        "chart_predicted_horizon",
        "chart_expert_score_mean",
        "chart_router_w0",
        "chart_router_w1",
        "chart_router_w2",
        "chart_scale_gate_0",
        "chart_scale_gate_1",
        "chart_scale_gate_2",
        "chart_expert_score_0",
        "chart_expert_score_1",
        "chart_expert_score_2",
    }
    weights = torch.stack([aux["chart_router_w0"], aux["chart_router_w1"], aux["chart_router_w2"]], dim=-1)
    gates = torch.stack([aux["chart_scale_gate_0"], aux["chart_scale_gate_1"], aux["chart_scale_gate_2"]], dim=-1)
    assert torch.all(weights >= 0.0)
    assert torch.all(weights <= 1.0)
    assert torch.all(gates >= 0.0)
    assert torch.all(gates <= 1.0)
    assert torch.all(aux["chart_predicted_horizon"] >= 1.0)
    assert torch.all(aux["chart_predicted_horizon"] <= 10.0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert aux["chart_expert_score_mean"].shape == (4,)


def test_counterfactual_case_encoder_shape():
    model = CounterfactualCaseEncoder(
        input_dim=240,
        hidden_dim=16,
        dropout=0.1,
        d_model=16,
        n_heads=4,
        n_layers=2,
        d_ff=32,
    )
    x = torch.randn(5, 240)
    context = torch.randn(5, 7)
    y, aux = model.forward_with_aux(x, context)
    assert y.shape == (5, model.output_dim)
    assert "cf_case_token_norm" in aux
    assert "cf_case_query_norm" in aux
    assert "cf_case_cls_norm" in aux
    assert "cf_case_latent_norm" in aux


def test_counterfactual_case_encoder_rejects_invalid_width():
    with pytest.raises(ValueError):
        CounterfactualCaseEncoder(
            input_dim=33,
            hidden_dim=16,
            dropout=0.1,
            d_model=16,
            n_heads=4,
            n_layers=2,
            d_ff=32,
        )


def test_multiscale_residual_model_exposes_score_gate():
    from src.models.residual_rank_deep import ResidualRankDeepModel

    model = ResidualRankDeepModel(
        backbone_name="multiscale_chart_encoder_3s",
        price_backbone=None,
        context_dim=3,
        chart_dim=24,
        hidden_dim=16,
        dropout=0.1,
        multiscale_router_temperature=0.7,
        multiscale_score_blend_weight=0.5,
        multiscale_expert_train_blend_weight=0.1,
    )
    pred, aux = model.forward_with_aux(
        price_x=None,
        context_x=torch.randn(4, 3),
        chart_x=torch.randn(4, 24),
    )
    assert pred.shape == (4,)
    assert "chart_score_router_output" in aux
    assert "chart_score_router_output_norm" in aux
    assert "chart_score_gate" in aux
    assert "preference_gate" in aux
    assert "preference_switch" in aux
    assert "defer_gate" in aux
    assert torch.all(aux["chart_score_gate"] >= 0.0)
    assert torch.all(aux["chart_score_gate"] <= 1.0)
    assert torch.all(aux["preference_gate"] >= 0.0)
    assert torch.all(aux["preference_gate"] <= 1.0)
    assert torch.all((aux["preference_switch"] == 0.0) | (aux["preference_switch"] == 1.0))


def test_retrieval_gate_model_exposes_gate_outputs():
    from src.models.residual_rank_deep import ResidualRankDeepModel

    model = ResidualRankDeepModel(
        backbone_name="counterfactual_case_encoder",
        price_backbone=None,
        context_dim=12,
        chart_dim=240,
        hidden_dim=32,
        dropout=0.1,
        retrieval_gate_enabled=True,
        retrieval_gate_max_delta=0.2,
    )
    pred, aux = model.forward_with_aux(
        price_x=None,
        context_x=torch.randn(4, 12),
        chart_x=torch.randn(4, 240),
        base_score_x=torch.randn(4),
    )
    assert pred.shape == (4,)
    assert "retrieval_gate_probs" in aux
    assert "retrieval_view_weights" in aux
    assert "retrieval_gate_final_score" in aux


def test_build_panel_prefers_cached_counterfactual_case_token_frame(tmp_path: Path):
    from src.models import residual_rank_deep as rrd

    pred = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "instrument": ["A", "B"],
            "target": [0.1, -0.2],
            "y_pred": [0.01, -0.02],
            "event_type": ["earnings", "regulation"],
            "impact_direction": ["positive", "negative"],
            "ret_1d": [0.05, -0.03],
        }
    )
    feat = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "instrument": ["A", "B"],
            "alpha_x": [1.0, 2.0],
        }
    )
    token = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "instrument": ["A", "B"],
            "cf_case_support_0_sim": [0.7, 0.8],
            "cf_case_support_0_ret": [0.1, -0.1],
            "cf_case_support_0_view": [1.0, 1.0],
        }
    )
    pred_path = tmp_path / "pred_h5.parquet"
    feat_path = tmp_path / "feat.parquet"
    token_path = tmp_path / "cf_token_h5.parquet"
    pred.to_parquet(pred_path, index=False)
    feat.to_parquet(feat_path, index=False)
    token.to_parquet(token_path, index=False)
    cfg = {
        "paths": {
            "calibration_prediction_template": str(pred_path).replace("h5", "h{h}"),
            "price_features": str(feat_path),
            "counterfactual_case_token_template": str(token_path).replace("h5", "h{h}"),
        },
        "residual_rank_deep": {
            "backbone": "counterfactual_case_encoder",
            "context_features": "counterfactual_case_tokens",
            "data_recipe": {"name": "cf_case", "context_recipe": "counterfactual_case_tokens", "include_event_meta": False, "quality_gate": {"enabled": False}},
        },
    }
    original = rrd.build_counterfactual_case_token_frame
    try:
        def _fail(*args, **kwargs):
            raise AssertionError("online token frame build should not run when cache exists")
        rrd.build_counterfactual_case_token_frame = _fail
        panel, feature_cols, context_cols, chart_cols = rrd.build_panel(cfg, 5, "csi300")
    finally:
        rrd.build_counterfactual_case_token_frame = original
    assert "alpha_x" in feature_cols
    assert "cf_case_support_0_sim" in context_cols
    assert "cf_case_support_0_sim" in chart_cols
    assert panel["cf_case_support_0_sim"].tolist() == [0.7, 0.8]


def test_build_panel_loads_counterfactual_case_token_shards_from_directory(tmp_path: Path):
    from src.models import residual_rank_deep as rrd

    pred = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "instrument": ["A", "B"],
            "target": [0.1, -0.2],
            "y_pred": [0.01, -0.02],
        }
    )
    feat = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "instrument": ["A", "B"],
            "alpha_x": [1.0, 2.0],
        }
    )
    shard_dir = tmp_path / "cf_token_dir_h5"
    shard_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"]),
            "instrument": ["A"],
            "cf_case_support_0_sim": [0.7],
            "cf_case_support_0_ret": [0.1],
            "cf_case_support_0_view": [1.0],
        }
    ).to_parquet(shard_dir / "part_a.parquet", index=False)
    pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-03"]),
            "instrument": ["B"],
            "cf_case_support_0_sim": [0.8],
            "cf_case_support_0_ret": [-0.1],
            "cf_case_support_0_view": [1.0],
        }
    ).to_parquet(shard_dir / "part_b.parquet", index=False)
    pred_path = tmp_path / "pred_h5.parquet"
    feat_path = tmp_path / "feat.parquet"
    pred.to_parquet(pred_path, index=False)
    feat.to_parquet(feat_path, index=False)
    cfg = {
        "paths": {
            "calibration_prediction_template": str(pred_path).replace("h5", "h{h}"),
            "price_features": str(feat_path),
            "counterfactual_case_token_template": str(shard_dir).replace("h5", "h{h}"),
        },
        "residual_rank_deep": {
            "backbone": "counterfactual_case_encoder",
            "context_features": "counterfactual_case_tokens",
            "data_recipe": {"name": "cf_case", "context_recipe": "counterfactual_case_tokens", "include_event_meta": False, "quality_gate": {"enabled": False}},
        },
    }
    panel, _, context_cols, chart_cols = rrd.build_panel(cfg, 5, "csi300")
    assert "cf_case_support_0_sim" in context_cols
    assert "cf_case_support_0_sim" in chart_cols
    assert panel["cf_case_support_0_sim"].tolist() == [0.7, 0.8]


def test_basecorrector_model_uses_base_score_and_exposes_final_score():
    from src.models.residual_rank_deep import ResidualRankDeepModel

    model = ResidualRankDeepModel(
        backbone_name="multiscale_chart_encoder_3s",
        price_backbone=None,
        context_dim=3,
        chart_dim=24,
        hidden_dim=16,
        dropout=0.1,
        basecorrector_enabled=True,
        basecorrector_max_delta=0.2,
        basecorrector_alpha_cap=0.2,
    )
    base = torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=torch.float32)
    pred, aux = model.forward_with_aux(
        price_x=None,
        context_x=torch.randn(4, 3),
        chart_x=torch.randn(4, 24),
        base_score_x=base,
    )
    assert pred.shape == (4,)
    assert set(["basecorrector_alpha", "basecorrector_alpha_raw", "basecorrector_delta_raw", "basecorrector_delta", "basecorrector_base_score", "basecorrector_final_score"]).issubset(aux)
    assert torch.allclose(pred, aux["basecorrector_final_score"])
    expected = aux["basecorrector_base_score"] + aux["basecorrector_alpha"] * aux["basecorrector_delta"]
    assert torch.allclose(pred, expected, atol=1e-6)
    assert torch.all(aux["basecorrector_alpha"] >= 0.0)
    assert torch.all(aux["basecorrector_alpha"] <= 0.2 + 1e-6)
    assert torch.all(aux["basecorrector_alpha_raw"] >= 0.0)
    assert torch.all(aux["basecorrector_alpha_raw"] <= 1.0)
    assert torch.all(aux["basecorrector_delta"].abs() <= 0.2 + 1e-6)


def test_local_reranker_model_uses_base_score_and_exposes_local_final_score():
    from src.models.residual_rank_deep import ResidualRankDeepModel

    model = ResidualRankDeepModel(
        backbone_name="multiscale_chart_encoder_3s",
        price_backbone=None,
        context_dim=3,
        chart_dim=24,
        hidden_dim=16,
        dropout=0.1,
        local_reranker_enabled=True,
        local_reranker_max_delta=0.1,
    )
    base = torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=torch.float32)
    pred, aux = model.forward_with_aux(
        price_x=None,
        context_x=torch.randn(4, 3),
        chart_x=torch.randn(4, 24),
        base_score_x=base,
    )
    assert pred.shape == (4,)
    assert set(["local_reranker_raw", "local_reranker_delta", "local_reranker_base_score", "local_reranker_final_score"]).issubset(aux)
    assert torch.allclose(pred, aux["local_reranker_final_score"])
    expected = aux["local_reranker_base_score"] + aux["local_reranker_delta"]
    assert torch.allclose(pred, expected, atol=1e-6)
    assert torch.all(aux["local_reranker_delta"].abs() <= 0.1 + 1e-6)


def test_local_soft_reranker_exposes_selector_prob():
    from src.models.residual_rank_deep import ResidualRankDeepModel

    model = ResidualRankDeepModel(
        backbone_name="multiscale_chart_encoder_3s",
        price_backbone=None,
        context_dim=3,
        chart_dim=24,
        hidden_dim=16,
        dropout=0.1,
        local_reranker_enabled=True,
        local_reranker_selector_enabled=True,
        local_reranker_max_delta=0.1,
    )
    base = torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=torch.float32)
    pred, aux = model.forward_with_aux(
        price_x=None,
        context_x=torch.randn(4, 3),
        chart_x=torch.randn(4, 24),
        base_score_x=base,
    )
    assert pred.shape == (4,)
    assert "local_reranker_selector_prob" in aux
    assert "local_reranker_selector_raw" in aux
    assert torch.all(aux["local_reranker_selector_prob"] >= 0.0)
    assert torch.all(aux["local_reranker_selector_prob"] <= 1.0)


def test_quality_tier_curriculum_reusable_across_backbones():
    df = _price_frame()
    df = derive_sample_quality(df.assign(memory_confidence=0.5, residual_tstat=2.0, n_matches=3, event_score=0.4))
    assert {"sample_quality_score", "quality_tier"}.issubset(df.columns)
    assert set(df["quality_tier"]).issubset({"low", "mid", "high"})


def test_multiscale_rank_moe_component_is_constructed():
    df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"] * 4 + ["2024-01-03"] * 4),
            "chart_expert_score_0": [0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1],
            "chart_expert_score_1": [0.4, 0.3, 0.2, 0.1, 0.1, 0.2, 0.3, 0.4],
            "chart_expert_score_2": [0.2, 0.4, 0.1, 0.3, 0.3, 0.1, 0.4, 0.2],
            "chart_router_w0": [0.6] * 8,
            "chart_router_w1": [0.3] * 8,
            "chart_router_w2": [0.1] * 8,
        }
    )
    comp = _multiscale_rank_moe_component(df)
    assert comp.shape == (8,)
    assert np.isfinite(comp).all()
    assert float(np.abs(comp).sum()) > 0.0


def test_samplewise_base_moe_gate_is_bounded():
    df = pd.DataFrame(
        {
            "chart_router_max_weight": [0.2, 0.8],
            "chart_router_entropy": [1.05, 0.2],
            "memory_confidence": [0.1, 0.9],
            "event_type": ["unknown", "earnings"],
        }
    )
    gate = _samplewise_base_moe_gate(df, {})
    assert gate.shape == (2,)
    assert np.isfinite(gate).all()
    assert ((gate >= 0.05) & (gate <= 0.95)).all()
    assert gate.iloc[1] > gate.iloc[0]


def test_monotonic_preference_gate_is_monotone():
    gate = MonotonicPreferenceGate(4)
    x1 = torch.tensor([[0.1, 0.1, 0.1, 0.1]], dtype=torch.float32)
    x2 = torch.tensor([[0.9, 0.9, 0.9, 0.9]], dtype=torch.float32)
    y1 = gate(x1)
    y2 = gate(x2)
    assert y1.shape == (1, 1)
    assert y2.shape == (1, 1)
    assert torch.all(y2 >= y1)


def test_subpopulation_moe_mask_prefers_event_confident_samples():
    df = pd.DataFrame(
        {
            "event_type": ["earnings", "unknown", "regulation"],
            "memory_confidence": [0.8, 0.9, 0.2],
            "chart_router_max_weight": [0.5, 0.5, 0.5],
            "chart_router_entropy": [0.2, 0.2, 0.2],
        }
    )
    mask = _subpopulation_moe_mask(df, {})
    assert mask.tolist() == [1.0, 0.0, 0.0]


def test_local_pair_rank_loss_accepts_base_neighbor_filter():
    pred = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
    target = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float32)
    date_code = torch.tensor([0, 0, 0, 0], dtype=torch.int64)
    base_score = torch.tensor([0.9, 0.1, -0.1, -0.9], dtype=torch.float32)
    loss = sampled_pairwise_logistic_rank_loss(
        pred,
        target,
        date_code,
        pair_sample_size=32,
        base_score=base_score,
        max_base_rank_gap=1,
    )
    assert torch.isfinite(loss)
    assert loss.ndim == 0


def test_chart_manifest_has_no_future_leakage(tmp_path):
    df = _price_frame()
    manifest = build_chart_manifest(df[["datetime", "instrument"]], 5, tmp_path, candles=3)
    assert (manifest["chart_window_end"] <= manifest["datetime"]).all()
    assert manifest["chart_id"].str.contains("_h5").all()


def test_chart_render_is_deterministic(tmp_path):
    df = _price_frame()
    manifest = build_chart_manifest(df[["datetime", "instrument"]].head(1), 5, tmp_path, candles=5)
    cfg = ChartRenderConfig(image_size=32, candles=5)
    rendered = render_manifest_images(manifest, df, cfg)
    emb1 = encode_chart_manifest(rendered, embedding_dim=16)
    emb2 = encode_chart_manifest(rendered, embedding_dim=16)
    pd.testing.assert_frame_equal(emb1, emb2)


def test_chart_embedding_merge_is_one_to_one(tmp_path):
    df = _price_frame()
    samples = df[["datetime", "instrument"]].drop_duplicates().head(3).copy()
    manifest = build_chart_manifest(samples, 5, tmp_path, candles=4)
    render_manifest_images(manifest, df, ChartRenderConfig(image_size=32, candles=4))
    emb = encode_chart_manifest(manifest, embedding_dim=8)
    merged = merge_chart_embeddings(samples, emb, horizon=5)
    assert len(merged) == len(samples)
    assert merged["chart_available"].all()
    assert merged[["datetime", "instrument"]].drop_duplicates().shape[0] == len(samples)


def test_multi_horizon_chart_manifest_generation(tmp_path):
    df = _price_frame()[["datetime", "instrument"]].drop_duplicates()
    for h in [1, 5, 10]:
        manifest = build_chart_manifest(df, h, tmp_path, candles=4)
        assert manifest["horizon"].eq(h).all()


def test_sequence_batch_supports_price_context_and_chart():
    df = _price_frame()
    df["target_rank"] = df.groupby("datetime")["target"].rank(method="average", pct=True) * 2.0 - 1.0
    df["qlib_rank_score"] = df.groupby("datetime")["base_pred"].rank(method="average", pct=True) * 2.0 - 1.0
    df["residual_rank_target"] = df["target_rank"] - df["qlib_rank_score"]
    df["sample_quality_score"] = 0.8
    df["quality_tier"] = "high"
    df["memory_confidence"] = 0.5
    df["chart_emb_000"] = 0.1
    feature_cols = ["f1", "f2"]
    arr = df[feature_cols].to_numpy(dtype=np.float32)
    median = np.nanmedian(arr, axis=0).astype(np.float32)
    mean = arr.mean(axis=0).astype(np.float32)
    std = np.where(arr.std(axis=0) < 1e-6, 1.0, arr.std(axis=0)).astype(np.float32)
    batch = make_residual_rank_sequence_batch(
        df,
        feature_cols,
        median,
        mean,
        std,
        seq_len=3,
        context_cols=["memory_confidence"],
        chart_cols=["chart_emb_000"],
        curriculum="plain",
    )
    assert batch.price.shape[1:] == (3, 2)
    assert batch.context.shape[1] == 1
    assert batch.chart.shape[1] == 1
    assert batch.base_score.shape == (len(batch.meta),)
    assert np.isfinite(batch.base_score).all()


def test_sequence_batch_supports_chart_only_without_history():
    df = _price_frame()
    df["target_rank"] = df.groupby("datetime")["target"].rank(method="average", pct=True) * 2.0 - 1.0
    df["qlib_rank_score"] = df.groupby("datetime")["base_pred"].rank(method="average", pct=True) * 2.0 - 1.0
    df["residual_rank_target"] = df["target_rank"] - df["qlib_rank_score"]
    df["sample_quality_score"] = 0.8
    df["quality_tier"] = "high"
    df["memory_confidence"] = 0.5
    df["chart_emb_000"] = 0.1
    batch = make_residual_rank_sequence_batch(
        df,
        feature_cols=[],
        median=np.empty((0,), dtype=np.float32),
        mean=np.empty((0,), dtype=np.float32),
        std=np.empty((0,), dtype=np.float32),
        seq_len=3,
        context_cols=["memory_confidence"],
        chart_cols=["chart_emb_000"],
        curriculum="plain",
        require_history=False,
    )
    assert batch.price.shape[0] == len(df)
    assert batch.price.shape[1:] == (0, 0)
    assert batch.context.shape == (len(df), 1)
    assert batch.chart.shape == (len(df), 1)


def test_context_recipe_variants():
    df = _price_frame()
    df["memory_residual"] = 0.1
    df["memory_confidence"] = 0.5
    df["mean_similarity"] = 0.2
    df["n_matches"] = 3
    df["residual_tstat"] = 2.0
    df["residual_effective_n"] = 4.0
    df["event_score"] = 0.4
    df["event_confidence"] = 0.6
    df["retrieval_quality"] = 0.7
    df["ranker_event_score"] = 0.8
    df["event_type"] = "earnings"
    df["impact_direction"] = "positive"
    df["impact_horizon"] = "mid_4_10d"
    df["sample_quality_score"] = 0.2
    df["cf_support_signal"] = 0.2
    df["cf_contradict_signal"] = -0.1
    df["cf_control_signal"] = 0.0
    df["cf_support_margin"] = 0.3
    df["cf_event_incremental"] = 0.02
    df["cf_combined_signal"] = 0.15
    df["cf_combined_confidence"] = 0.6
    df["cf_case_support_0_sim"] = 0.8
    df["cf_case_support_0_ret"] = 0.03
    df["cf_case_support_0_feat_align"] = 0.75
    df["cf_case_support_0_rank_decay"] = 1.0
    panel = _add_event_meta_features(df)
    base = _infer_context_columns(panel, "event_memory")
    compact = _infer_context_columns(panel, "event_memory_compact")
    counterfactual = _infer_context_columns(panel, "counterfactual_event_memory")
    eventmeta = _infer_context_columns(panel, "event_memory_eventmeta")
    counterfactual_eventmeta = _infer_context_columns(panel, "counterfactual_event_memory_eventmeta")
    counterfactual_case = _infer_context_columns(panel, "counterfactual_case_tokens")
    counterfactual_case_eventmeta = _infer_context_columns(panel, "counterfactual_case_tokens_eventmeta")
    gated = _infer_context_columns(panel, "event_memory_quality_gated")
    assert "memory_residual" in base
    assert "memory_residual" not in compact
    assert "ranker_event_score" in compact
    assert "cf_support_signal" in counterfactual
    assert "cf_event_incremental" in counterfactual
    assert "cf_case_support_0_sim" in counterfactual_case
    assert "cf_case_support_0_feat_align" in counterfactual_case
    assert any(col.startswith("event_type__") for col in eventmeta)
    assert any(col.startswith("event_type__") for col in counterfactual_eventmeta)
    assert any(col.startswith("event_type__") for col in counterfactual_case_eventmeta)
    assert "sample_quality_score" in gated


def test_counterfactual_memory_features_use_only_past_dates():
    df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-03", "2024-01-04"]),
            "target": [0.10, -0.10, 0.05, 0.04],
            "base_pred": [0.00, 0.00, 0.00, 0.00],
            "event_type": ["earnings", "earnings", "regulation", "earnings"],
            "impact_direction": ["positive", "negative", "positive", "positive"],
            "ret_1d": [0.1, -0.1, 0.05, 0.11],
            "ret_5d": [0.1, -0.1, 0.05, 0.10],
            "vol_20": [0.2, 0.2, 0.2, 0.2],
            "rsi": [60.0, 40.0, 55.0, 61.0],
        }
    )
    out = _add_counterfactual_memory_features(df, feature_cols=["ret_1d", "ret_5d", "vol_20", "rsi"], top_k=2)
    assert out.iloc[0]["cf_support_n"] == 0.0
    assert out.iloc[1]["cf_support_n"] == 0.0
    assert out.iloc[2]["cf_control_n"] == 1.0
    assert out.iloc[3]["cf_support_n"] == 1.0
    assert out.iloc[3]["cf_contradict_n"] == 1.0
    assert out.iloc[3]["cf_support_signal"] > 0.0


def test_counterfactual_margin_consistency_loss_prefers_aligned_predictions():
    pred_good = torch.tensor([0.5, -0.5], dtype=torch.float32)
    pred_bad = torch.tensor([-0.5, 0.5], dtype=torch.float32)
    target = torch.tensor([0.4, -0.4], dtype=torch.float32)
    cf_margin = torch.tensor([0.2, 0.2], dtype=torch.float32)
    cf_conf = torch.tensor([1.0, 1.0], dtype=torch.float32)
    event_mask = torch.tensor([True, True])
    good = counterfactual_margin_consistency_loss(pred_good, target, cf_margin, cf_conf, event_mask)
    bad = counterfactual_margin_consistency_loss(pred_bad, target, cf_margin, cf_conf, event_mask)
    assert good < bad


def test_counterfactual_incremental_alignment_loss_prefers_matching_delta():
    pred_good = torch.tensor([0.3, -0.2], dtype=torch.float32)
    pred_bad = torch.tensor([-0.3, 0.2], dtype=torch.float32)
    target = torch.tensor([0.2, -0.1], dtype=torch.float32)
    base = torch.tensor([0.1, -0.1], dtype=torch.float32)
    cf_inc = torch.tensor([0.2, -0.1], dtype=torch.float32)
    cf_conf = torch.tensor([1.0, 1.0], dtype=torch.float32)
    event_mask = torch.tensor([True, True])
    good = counterfactual_incremental_alignment_loss(pred_good, target, base, cf_inc, cf_conf, event_mask)
    bad = counterfactual_incremental_alignment_loss(pred_bad, target, base, cf_inc, cf_conf, event_mask)
    assert good < bad

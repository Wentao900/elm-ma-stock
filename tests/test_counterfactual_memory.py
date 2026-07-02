import numpy as np
import pandas as pd

from src.memory.counterfactual_memory import (
    _topk_cases,
    build_counterfactual_case_artifacts,
    build_counterfactual_case_prototype_features,
    build_counterfactual_case_token_frame,
    default_counterfactual_feature_columns,
    retrieve_counterfactual_case_views,
    train_panel_learned_retriever,
)


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
            "instrument": ["A", "A", "B", "A"],
            "event_type": ["earnings", "earnings", "regulation", "earnings"],
            "impact_direction": ["positive", "negative", "positive", "positive"],
            "target": [0.10, -0.08, 0.03, 0.06],
            "target_ret_5d": [0.10, -0.08, 0.03, 0.06],
            "base_pred": [0.00, 0.00, 0.00, 0.00],
            "ret_1d": [0.10, -0.08, 0.03, 0.09],
            "ret_5d": [0.10, -0.08, 0.03, 0.10],
            "ret_20d": [0.12, -0.05, 0.02, 0.11],
            "vol_20": [0.20, 0.21, 0.19, 0.20],
            "rsi": [60.0, 42.0, 55.0, 61.0],
        }
    )


def test_retrieve_counterfactual_case_views_returns_three_views():
    panel = _panel()
    key_cols = default_counterfactual_feature_columns(panel, None)
    query = panel.iloc[3]
    history = panel.iloc[:3].copy()
    views = retrieve_counterfactual_case_views(query, history, key_cols=key_cols, top_k=2, horizon=5)
    assert not views.support.empty
    assert not views.contradict.empty
    assert not views.control.empty
    assert "cf_event_incremental" in views.feature_summary


def test_build_counterfactual_case_artifacts_exports_query_and_case_rows():
    panel = _panel()
    key_cols = default_counterfactual_feature_columns(panel, None)
    feature_df, cases_df = build_counterfactual_case_artifacts(panel, key_cols=key_cols, horizon=5, top_k=2)
    assert not feature_df.empty
    assert "cf_combined_signal" in feature_df.columns
    assert not cases_df.empty
    assert set(cases_df["view"].unique()) <= {"support", "contradict", "control"}


def test_topk_cases_prefers_diverse_recent_cases():
    memory = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-03-01"]),
            "ret_1d": [1.0, 1.01, -1.0],
            "ret_5d": [0.5, 0.51, -0.6],
            "target": [0.1, 0.11, -0.2],
        }
    )
    out = _topk_cases(
        memory,
        np.array([1.0, 0.5], dtype=float),
        ["ret_1d", "ret_5d"],
        2,
        diversity_weight=0.9,
        recency_decay_days=120.0,
        query_datetime=pd.Timestamp("2024-03-15"),
    )
    assert len(out) == 2
    selected_dates = pd.to_datetime(out["datetime"]).tolist()
    assert pd.Timestamp("2024-03-01") in selected_dates


def test_counterfactual_case_token_frame_emits_regime_and_delta_features():
    panel = _panel()
    key_cols = default_counterfactual_feature_columns(panel, None)
    frame = build_counterfactual_case_token_frame(panel, key_cols=key_cols, horizon=5, top_k=2)
    assert "cf_case_support_0_feat_l1_gap" in frame.columns
    assert "cf_case_support_0_regime_gap" in frame.columns
    assert "cf_case_support_0_same_regime" in frame.columns


def test_counterfactual_case_prototype_features_emit_compact_aggregates():
    panel = _panel()
    key_cols = default_counterfactual_feature_columns(panel, None)
    frame = build_counterfactual_case_token_frame(panel, key_cols=key_cols, horizon=5, top_k=2)
    proto = build_counterfactual_case_prototype_features(frame, top_k=2)
    assert "cf_proto_support_ret_mean" in proto.columns
    assert "cf_proto_support_sim_max" in proto.columns
    assert "cf_proto_support_minus_contradict" in proto.columns
    assert "cf_proto_support_weight_entropy" in proto.columns
    assert "cf_proto_disagreement_abs" in proto.columns
    assert "cf_proto_net_edge" in proto.columns


def test_train_panel_learned_retriever_returns_model():
    panel = _panel()
    key_cols = default_counterfactual_feature_columns(panel, None)
    retriever = train_panel_learned_retriever(panel, key_cols=key_cols, horizon=5, max_queries=4, candidates_per_query=2, model_type="classifier")
    assert retriever is not None


def test_train_panel_learned_ranker_returns_model():
    panel = _panel()
    key_cols = default_counterfactual_feature_columns(panel, None)
    retriever = train_panel_learned_retriever(panel, key_cols=key_cols, horizon=5, max_queries=4, candidates_per_query=2, model_type="ranker")
    assert retriever is not None

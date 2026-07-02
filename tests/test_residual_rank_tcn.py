import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load_module():
    root = Path(__file__).resolve().parents[1]
    scripts_dir = root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    path = scripts_dir / "45_run_residual_rank_tcn.py"
    spec = importlib.util.spec_from_file_location("residual_rank_tcn_script", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


m = _load_module()
torch = pytest.importorskip("torch", reason="Residual Rank TCN tests need torch")


def test_residual_rank_target_uses_daily_rank_diff():
    df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"] * 3 + ["2024-01-03"] * 3),
            "instrument": ["A", "B", "C", "A", "B", "C"],
            "target": [0.03, 0.01, -0.02, -0.01, 0.02, 0.00],
            "base_pred": [0.2, 0.1, -0.1, 0.0, -0.2, 0.1],
        }
    )
    out = m.add_rank_targets(df)
    expected_target_rank = out.groupby("datetime")["target"].rank(method="average", pct=True) * 2.0 - 1.0
    expected_base_rank = out.groupby("datetime")["base_pred"].transform(m.daily_rank_score)
    assert np.allclose(out["target_rank"], expected_target_rank)
    assert np.allclose(out["qlib_rank_score"], expected_base_rank)
    assert np.allclose(out["residual_rank_target"], expected_target_rank - expected_base_rank)


def test_make_residual_rank_sequences_keeps_metadata():
    dates = pd.bdate_range("2024-01-02", periods=4)
    df = pd.DataFrame(
        {
            "datetime": list(dates) * 2,
            "instrument": ["A"] * 4 + ["B"] * 4,
            "target": [0.01, 0.02, 0.03, 0.04, -0.01, 0.00, 0.01, 0.02],
            "base_pred": [0.0, 0.1, 0.2, 0.3, -0.2, -0.1, 0.0, 0.1],
            "f1": np.arange(8, dtype=float),
            "f2": np.arange(8, dtype=float) * 2.0,
        }
    )
    df = m.add_rank_targets(df)
    feature_cols = ["f1", "f2"]
    median, mean, std = m._fit_feature_stats(df, feature_cols)
    x, y, meta = m.make_residual_rank_sequences(df, feature_cols, median, mean, std, seq_len=3)
    assert x.shape == (4, 3, 2)
    assert y.shape == (4,)
    assert len(meta) == 4
    assert set(["datetime", "instrument", "target", "target_rank", "qlib_rank_score", "residual_rank_target", "date_code"]).issubset(meta.columns)
    assert meta.iloc[0]["instrument"] == "A"
    assert meta.iloc[-1]["instrument"] == "B"


def test_make_residual_rank_sequences_supports_context_and_metadata():
    dates = pd.bdate_range("2024-01-02", periods=4)
    df = pd.DataFrame(
        {
            "datetime": list(dates) * 2,
            "instrument": ["A"] * 4 + ["B"] * 4,
            "target": [0.01, 0.02, 0.03, 0.04, -0.01, 0.00, 0.01, 0.02],
            "base_pred": [0.0, 0.1, 0.2, 0.3, -0.2, -0.1, 0.0, 0.1],
            "f1": np.arange(8, dtype=float),
            "f2": np.arange(8, dtype=float) * 2.0,
            "memory_confidence": np.linspace(0.1, 0.8, 8),
            "n_matches": np.arange(8),
            "sample_quality_score": np.linspace(0.2, 0.9, 8),
            "quality_tier": ["low", "mid", "high", "high"] * 2,
            "chart_emb_000": np.linspace(0.0, 0.7, 8),
        }
    )
    df = m.add_rank_targets(df)
    feature_cols = ["f1", "f2"]
    median, mean, std = m._fit_feature_stats(df, feature_cols)
    batch = m.make_residual_rank_sequences(
        df,
        feature_cols,
        median,
        mean,
        std,
        seq_len=3,
        context_cols=["memory_confidence", "n_matches"],
        chart_cols=["chart_emb_000"],
        curriculum="curriculum_reweighted",
    )
    x, y, meta = batch
    assert x.shape == (4, 3, 2)
    assert y.shape == (4,)
    assert set(["quality_tier", "sample_quality_score", "chart_available", "model_context_enabled"]).issubset(meta.columns)


def test_pairwise_rank_loss_prefers_correct_order():
    pred_good = torch.tensor([0.9, 0.1, -0.8], dtype=torch.float32)
    pred_bad = torch.tensor([-0.8, 0.1, 0.9], dtype=torch.float32)
    target = torch.tensor([1.0, 0.0, -1.0], dtype=torch.float32)
    date_code = torch.tensor([0, 0, 0], dtype=torch.int64)
    loss_good = m.sampled_pairwise_logistic_rank_loss(pred_good, target, date_code, pair_sample_size=0)
    loss_bad = m.sampled_pairwise_logistic_rank_loss(pred_bad, target, date_code, pair_sample_size=0)
    assert float(loss_good) < float(loss_bad)


def test_select_lambda_uses_validation_only_rankic():
    dates = pd.bdate_range("2024-01-02", periods=25)
    instruments = ["A", "B", "C", "D", "E"]
    q_scores = [-0.80, -0.06, 0.00, 0.04, 0.80]
    residual_scores = [0.00, 0.15, 0.75, -0.75, 0.00]
    target_values = [-2.0, -1.0, 1.0, 0.0, 2.0]
    rows = []
    for dt in dates:
        for inst, q, r, target in zip(instruments, q_scores, residual_scores, target_values):
            rows.append(
                {
                    "datetime": dt,
                    "instrument": inst,
                    "target": target,
                    "qlib_rank_score": q,
                    "residual_score": r,
                }
            )
    df = pd.DataFrame(rows)
    cfg = {"residual_rank_tcn": {"lambda_grid": [0.0, 0.1, 0.2], "default_lambda": 0.1, "min_validation_days": 20}}
    selected, table = m.select_lambda(df, cfg, "wf")
    assert selected == pytest.approx(0.1)
    assert table.loc[table["selected"], "lambda"].iloc[0] == pytest.approx(0.1)
    assert table.set_index("lambda").loc[0.1, "delta_rankic_mean"] > table.set_index("lambda").loc[0.0, "delta_rankic_mean"]
    assert table.set_index("lambda").loc[0.1, "delta_rankic_mean"] > table.set_index("lambda").loc[0.2, "delta_rankic_mean"]
    assert table["n_days"].min() >= 20


def test_residual_shrinkage_weight_decreases_low_quality_rows():
    df = pd.DataFrame(
        {
            "memory_confidence": [0.8, 0.1],
            "residual_tstat": [3.0, 0.2],
            "n_matches": [5.0, 0.0],
        }
    )
    cfg = {"residual_rank_tcn": {"residual_shrinkage": {"enabled": True, "confidence_power": 1.0, "tstat_scale": 2.5, "n_matches_scale": 3.0, "min_weight": 0.0}}}
    w = m.residual_shrinkage_weight(df, cfg)
    assert float(w.iloc[0]) > float(w.iloc[1])
    assert 0.0 <= float(w.iloc[1]) <= 1.0
    assert 0.0 <= float(w.iloc[0]) <= 1.0


def test_apply_lambda_masks_non_scope_rows():
    df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-02"]),
            "instrument": ["A", "B"],
            "target": [1.0, 0.0],
            "qlib_rank_score": [0.1, -0.1],
            "residual_score": [0.5, 0.5],
            "scope_event": [True, False],
            "scope_earnings": [False, False],
        }
    )
    out = m._apply_lambda(df, 0.2, "residual_rank_tcn_event_only", activation_scope="scope_event")
    assert out.loc[out["instrument"].eq("A"), "lambda"].iloc[0] == pytest.approx(0.2)
    assert out.loc[out["instrument"].eq("B"), "lambda"].iloc[0] == pytest.approx(0.0)
    assert out.loc[out["instrument"].eq("B"), "final_score"].iloc[0] == pytest.approx(-0.1)


def test_apply_residual_shrinkage_scales_residual_score():
    df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-02"]),
            "instrument": ["A", "B"],
            "raw_residual_score": [1.0, -1.0],
            "memory_confidence": [1.0, 0.0],
            "residual_tstat": [3.0, 0.0],
            "n_matches": [5.0, 0.0],
        }
    )
    cfg = {"residual_rank_tcn": {"residual_shrinkage": {"enabled": True, "confidence_power": 1.0, "tstat_scale": 2.5, "n_matches_scale": 3.0, "min_weight": 0.0}}}
    df["residual_score"] = df.groupby("datetime")["raw_residual_score"].transform(m.daily_rank_score)
    df["residual_shrinkage_weight"] = m.residual_shrinkage_weight(df, cfg)
    df["residual_score"] = df["residual_score"] * df["residual_shrinkage_weight"]
    assert abs(float(df.loc[df["instrument"].eq("A"), "residual_score"].iloc[0])) > abs(float(df.loc[df["instrument"].eq("B"), "residual_score"].iloc[0]))


def test_select_lambda_can_use_scoped_validation_only():
    dates = pd.bdate_range("2024-01-02", periods=25)
    rows = []
    for dt in dates:
        scoped = [
            ("A", -0.2, -1.0, True),
            ("B", 0.1, 1.0, True),
            ("C", -0.3, -1.0, False),
            ("D", 0.3, 1.0, False),
        ]
        for inst, q, target, is_event in scoped:
            rows.append(
                {
                    "datetime": dt,
                    "instrument": inst,
                    "target": target,
                    "qlib_rank_score": q,
                    "residual_score": 1.0 if inst == "B" else (-1.0 if inst == "A" else 0.0),
                    "scope_event": is_event,
                    "scope_earnings": False,
                }
            )
    df = pd.DataFrame(rows)
    cfg = {"residual_rank_tcn": {"lambda_grid": [0.0, 0.1, 0.2], "default_lambda": 0.1, "min_validation_days": 20}}
    selected, table = m.select_lambda(
        df,
        cfg,
        "wf",
        model_name="residual_rank_tcn_event_only",
        selection_scope="scope_event",
        activation_scope="scope_event",
    )
    assert selected == pytest.approx(0.1)
    assert set(["model", "selection_scope", "activation_scope", "selected"]).issubset(table.columns)
    assert table.loc[table["selected"], "selection_scope"].iloc[0] == "scope_event"


def test_cuda_required_helper_rejects_cpu_request():
    with pytest.raises(RuntimeError, match="CUDA-only"):
        m.require_cuda_device({"device": "cpu"})

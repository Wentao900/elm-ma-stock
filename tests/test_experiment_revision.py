from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.experiment_revision import (
    add_scope_columns,
    apply_rule_continuous_gate,
    daily_rankic_delta,
    no_test_tuning_audit,
    reliability_calibration_bins,
    validate_walk_forward_folds,
)


def _frame() -> pd.DataFrame:
    rows = []
    for dt in pd.to_datetime(["2023-01-02", "2023-01-03", "2024-01-02", "2024-01-03"]):
        for i in range(6):
            rows.append({
                "datetime": dt,
                "instrument": f"s{i}",
                "target": float(i - 2) / 10.0,
                "base_pred": float(i) / 10.0,
                "model_pred": float(5 - i) / 10.0 if i % 2 else float(i) / 10.0,
                "memory_residual": float((-1) ** i) / 20.0,
                "memory_confidence": 0.4 if i < 3 else 0.1,
                "mean_similarity": 0.6,
                "n_matches": 5 if i < 4 else 0,
                "residual_tstat": 3.0 if i < 2 else 1.0,
                "residual_effective_n": 6.0,
                "residual_significant": i < 2,
                "activated": i < 2,
                "high_quality": i < 4,
                "event_type": "earnings" if i < 3 else "unknown",
                "impact_direction": "positive" if i % 2 else "negative",
                "impact_horizon": "mid_4_10d" if i < 3 else "long_10d_plus",
            })
    return pd.DataFrame(rows)


def test_event_scopes_are_constructed():
    out = add_scope_columns(_frame())
    assert out["scope_all"].all()
    assert out["scope_event"].sum() > out["scope_activated"].sum()
    assert out["scope_reliable_event"].sum() == 8
    assert out["scope_earnings"].sum() == 12
    assert out["scope_event_not_activated"].sum() > 0


def test_rule_continuous_gate_is_bounded_and_scores():
    out = apply_rule_continuous_gate(_frame(), {"intercept": -1.0, "abs_tstat": 0.5, "memory_confidence": 1.0, "log_effective_n": 0.1})
    assert out["lambda"].between(0.0, 1.0).all()
    assert "model_pred" in out.columns
    assert out["model_pred"].notna().all()


def test_daily_rankic_delta_returns_daily_rows():
    out = daily_rankic_delta(_frame(), min_rows=3)
    assert set(out.columns) == {"datetime", "base_rankic", "model_rankic", "delta_rankic"}
    assert len(out) == 4


def test_reliability_bins_sum_to_rows_with_scores():
    frame = apply_rule_continuous_gate(_frame(), {"intercept": -1.0, "abs_tstat": 0.5, "memory_confidence": 1.0})
    bins = reliability_calibration_bins(frame, n_bins=5)
    assert int(bins["n_rows"].sum()) == len(frame)
    assert bins["avg_lambda"].between(0.0, 1.0).all()


def test_walk_forward_fold_audit_detects_bad_ordering():
    folds = [
        {"name": "ok", "train_end": "2022-12-31", "validation_start": "2023-01-01", "validation_end": "2023-06-30", "test_start": "2023-07-01", "test_end": "2023-12-31"},
        {"name": "bad", "train_end": "2023-08-01", "validation_start": "2023-01-01", "validation_end": "2023-06-30", "test_start": "2023-07-01", "test_end": "2023-12-31"},
    ]
    audit = validate_walk_forward_folds(folds)
    assert audit.loc[audit["fold"].eq("ok"), "status"].iloc[0] == "pass"
    assert audit.loc[audit["fold"].eq("bad"), "status"].iloc[0] == "fail"


def test_no_test_tuning_audit_detects_overlap():
    frame = _frame()
    train = frame[frame["datetime"] <= pd.Timestamp("2024-01-02")]
    test = frame[frame["datetime"] >= pd.Timestamp("2024-01-02")]
    audit = no_test_tuning_audit(train, test, train_end="2023-12-31", test_start="2024-01-01")
    assert audit.loc[audit["check_name"].eq("training_rows_end_before_cutoff"), "status"].iloc[0] == "fail"
    assert audit.loc[audit["check_name"].eq("train_test_key_overlap"), "status"].iloc[0] == "fail"

"""V2: LagClassifier unit tests + label-derivation tests."""
import numpy as np
import pandas as pd
import pytest

from src.agents.lag_classifier import (
    LAG_LABELS, LagClassifier, LagClassifierConfig,
    derive_lag_label_from_realised,
    derive_lag_soft_label_from_realised,
)


def test_label_derivation_picks_largest_horizon():
    assert derive_lag_label_from_realised({1: 0.001, 3: 0.02, 5: 0.005, 10: 0.001}) == "short_1_3d"
    # `mid_4_10d` covers 4..10 days inclusive; long_10d_plus requires h > 10.
    assert derive_lag_label_from_realised({1: 0.001, 3: 0.005, 5: 0.001, 10: 0.05}) == "mid_4_10d"
    assert derive_lag_label_from_realised({1: 0.001, 3: 0.001, 5: 0.001, 20: 0.04}) == "long_10d_plus"
    assert derive_lag_label_from_realised({1: 0.001, 3: 0.001, 5: 0.001, 10: 0.001},
                                          noise_floor=0.005) == "unclear"
    assert derive_lag_label_from_realised({1: 0.02, 3: 0.005, 5: 0.001, 10: 0.001}) == "intraday"


def test_margin_aware_label_marks_ambiguous_horizon_unclear():
    realised = {1: 0.010, 3: 0.009, 5: 0.002, 10: 0.001}
    assert derive_lag_label_from_realised(realised, dominance_margin=0.25) == "unclear"
    assert derive_lag_label_from_realised(realised, dominance_margin=0.05) == "intraday"


def test_soft_label_distribution_sums_to_one():
    probs = derive_lag_soft_label_from_realised({1: 0.01, 3: 0.03, 5: 0.005, 10: 0.001})
    assert set(probs) == set(LAG_LABELS)
    assert np.isclose(sum(probs.values()), 1.0)
    assert probs["short_1_3d"] > probs["intraday"]


def _toy_bank(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        et = rng.choice(["earnings", "guidance", "regulation"])
        dirn = rng.choice(["bullish", "bearish"])
        base = 0.03 if dirn == "bullish" else -0.03
        rows.append({
            "event_id": f"E{i}",
            "instrument": "X",
            "publish_date": pd.Timestamp("2022-01-01") + pd.Timedelta(days=i),
            "event_type": et,
            "impact_direction": dirn,
            "impact_horizon": "short_1_3d",
            "relevance_score": rng.uniform(0.4, 0.9),
            "importance_score": rng.uniform(0.4, 0.9),
            "confidence": rng.uniform(0.5, 0.95),
            "realised_ret_1d":  base * rng.uniform(0.1, 0.3) + rng.normal(0, 0.002),
            "realised_ret_3d":  base * rng.uniform(0.7, 1.2) + rng.normal(0, 0.003),
            "realised_ret_5d":  base * rng.uniform(0.4, 0.7) + rng.normal(0, 0.003),
            "realised_ret_10d": base * rng.uniform(0.1, 0.4) + rng.normal(0, 0.003),
            "pattern_vec": [0.0] * 10,
            "state_vol": rng.uniform(0.005, 0.02),
            "state_rsi": rng.uniform(30, 70),
            "state_ret20": rng.normal(0, 0.01),
        })
    return pd.DataFrame(rows)


def test_lag_classifier_fits_and_predicts():
    bank = _toy_bank()
    cfg = LagClassifierConfig(n_estimators=50, num_leaves=15)
    lc = LagClassifier(cfg).fit_from_memory_bank(bank)
    labels = lc.predict_label(bank)
    assert len(labels) == len(bank)
    assert set(labels).issubset(set(LAG_LABELS))
    probs = lc.predict_proba(bank)
    assert probs.shape == (len(bank), len(LAG_LABELS))
    # probabilities sum to ~1
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    # expected horizon is a positive float per sample
    eh = lc.expected_horizon_days(bank)
    assert eh.shape == (len(bank),)
    assert (eh > 0).all()


def test_lag_classifier_save_load_roundtrip(tmp_path):
    bank = _toy_bank()
    lc = LagClassifier(LagClassifierConfig(n_estimators=30)).fit_from_memory_bank(bank)
    pred1 = lc.predict_label(bank)
    p = tmp_path / "lag.joblib"
    lc.save(str(p))
    lc2 = LagClassifier.load(str(p))
    pred2 = lc2.predict_label(bank)
    assert pred1 == pred2

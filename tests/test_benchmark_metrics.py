"""Tests for ACT-style cross-sectional IC and mini-benchmark helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eval.benchmark_eval import direction_labels_from_returns, filter_test_split
from src.eval.prediction_metrics import (
    act_style_metrics,
    cross_sectional_ic_score,
    icir_from_series,
    prediction_metrics,
)
from src.eval.regime_metrics import build_market_proxy_returns, classify_regime


def test_cross_sectional_ic_perfect_rank():
    groups = np.array(["d1", "d1", "d2", "d2"])
    y_true = np.array([0.1, 0.2, -0.1, -0.2])
    y_pred = np.array([0.05, 0.15, -0.05, -0.15])
    ic = cross_sectional_ic_score(y_true, y_pred, groups)
    assert ic > 0.99


def test_act_style_metrics_icir_finite():
    rng = np.random.default_rng(0)
    n_days, n_stocks = 10, 5
    rows = []
    for d in range(n_days):
        for s in range(n_stocks):
            rows.append((f"day{d}", rng.normal(), rng.normal()))
    df = pd.DataFrame(rows, columns=["g", "y", "p"])
    m = act_style_metrics(df["y"].to_numpy(), df["p"].to_numpy(), df["g"].to_numpy())
    assert "ic_cs" in m and "icir" in m
    assert m["n_ic_days"] == n_days


def test_prediction_metrics_uses_cs_ic_when_grouped():
    groups = np.array(["a", "a", "b", "b"])
    y = np.array([1.0, 2.0, -1.0, -2.0])
    p = np.array([1.1, 2.1, -1.1, -2.1])
    m = prediction_metrics(y, p, groups=groups)
    assert m["ic"] == pytest.approx(m["ic_cs"], rel=1e-6)


def test_direction_labels_exclude_zeros():
    ytrue, ypred = direction_labels_from_returns(
        np.array([0.1, -0.2, 0.0]), np.array([0.05, -0.1, 0.01]),
    )
    assert len(ytrue) == 2


def test_filter_test_split():
    df = pd.DataFrame({
        "datetime": pd.to_datetime(["2023-01-01", "2024-06-01"]),
        "instrument": ["A", "A"],
        "y_pred": [0.1, 0.2],
    })
    test = filter_test_split(df, {
        "train_end": "2023-06-30",
        "val_end": "2023-12-31",
        "test_end": "2024-12-31",
    })
    assert len(test) == 1


def test_regime_classification():
    idx = pd.date_range("2024-01-01", periods=60, freq="B")
    rets = pd.Series(0.001, index=idx)
    rets.iloc[30:] = 0.01
    labels = classify_regime(rets, lookback=10, bull_threshold=0.05, bear_threshold=-0.05)
    assert "bull" in labels.values


def test_decile_spread_positive():
    from src.eval.decile_metrics import decile_alpha_metrics
    rng = np.random.default_rng(1)
    rows = []
    for d in range(20):
        for i in range(20):
            pred = rng.normal()
            ret = pred * 0.01 + rng.normal(0, 0.001)
            rows.append((f"day{d}", f"s{i}", ret, pred))
    df = pd.DataFrame(rows, columns=["datetime", "instrument", "target", "y_pred"])
    m = decile_alpha_metrics(df, "target", "y_pred", n_groups=5, transaction_cost_bps=0)
    assert m["decile_spread_mean"] > 0
    assert m["decile_monotonicity"] >= 0.5

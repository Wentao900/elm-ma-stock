"""V2: smoke tests for the PatchTST / LSTM baselines.

These tests are skipped automatically when torch is not installed, so the V1
test suite continues to pass in lightweight environments.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="V2 neural baselines need torch")

from src.models import (  # noqa: E402  — imported after the skip
    LSTMConfig, LSTMModel,
    PatchTSTConfig, PatchTSTModel,
    build_sequence_arrays,
)
import pandas as pd  # noqa: E402


def _toy_panel(n_dates: int = 80, n_features: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for inst in ["A", "B"]:
        x = rng.standard_normal((n_dates, n_features))
        target = 0.2 * x[:, 0] - 0.1 * x[:, 1] + 0.05 * rng.standard_normal(n_dates)
        df = pd.DataFrame(x, columns=[f"ret_{i}d" for i in range(1, n_features + 1)])
        df["datetime"] = pd.bdate_range("2022-01-03", periods=n_dates)
        df["instrument"] = inst
        df["target_ret_5d"] = target.astype(np.float32)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def test_sequence_dataset_basic_shape():
    df = _toy_panel()
    feat_cols = [c for c in df.columns if c.startswith("ret_")]
    seq = build_sequence_arrays(df, feat_cols, "target_ret_5d", window=20)
    assert seq.X.ndim == 3
    assert seq.X.shape[1] == 20
    assert seq.X.shape[2] == len(feat_cols)
    assert seq.y.shape[0] == seq.X.shape[0]


def test_lstm_fits_and_predicts_finite():
    df = _toy_panel()
    feat_cols = [c for c in df.columns if c.startswith("ret_")]
    seq = build_sequence_arrays(df, feat_cols, "target_ret_5d", window=15)
    n_train = int(0.7 * len(seq.y))
    model = LSTMModel(LSTMConfig(input_size=len(feat_cols), hidden_size=16,
                                 num_layers=1, max_epochs=2, batch_size=32))
    model.fit(seq.X[:n_train], seq.y[:n_train],
              X_val=seq.X[n_train:], y_val=seq.y[n_train:])
    pred = model.predict(seq.X[n_train:])
    assert pred.shape == (len(seq.y) - n_train,)
    assert np.all(np.isfinite(pred))


def test_patchtst_fits_and_predicts_finite():
    df = _toy_panel(n_dates=80, n_features=6)
    feat_cols = [c for c in df.columns if c.startswith("ret_")]
    seq = build_sequence_arrays(df, feat_cols, "target_ret_5d", window=24)
    n_train = int(0.7 * len(seq.y))
    model = PatchTSTModel(PatchTSTConfig(
        input_size=len(feat_cols), seq_len=24, patch_len=6, stride=3,
        d_model=32, n_heads=2, n_layers=1, d_ff=64,
        max_epochs=2, batch_size=32,
    ))
    model.fit(seq.X[:n_train], seq.y[:n_train],
              X_val=seq.X[n_train:], y_val=seq.y[n_train:])
    pred = model.predict(seq.X[n_train:])
    assert pred.shape == (len(seq.y) - n_train,)
    assert np.all(np.isfinite(pred))

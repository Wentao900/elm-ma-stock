"""V3: MultiHorizonModel train/predict/save/load."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import (
    MultiHorizonConfig, MultiHorizonModel, default_blend_weights,
)


def _toy_dataset(n: int = 240, n_feat: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_feat)).astype(np.float32)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_feat)])
    for h in (1, 3, 5, 10):
        coef = rng.normal(scale=0.5, size=n_feat)
        df[f"target_ret_{h}d"] = X @ coef + rng.normal(scale=0.05 * h, size=n)
    df["datetime"]   = pd.date_range("2020-01-01", periods=n, freq="B")
    df["instrument"] = "TEST"
    return df


def test_default_blend_weights_sum_to_one():
    w = default_blend_weights([1, 3, 5, 10])
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_multi_horizon_fit_predict():
    df = _toy_dataset()
    feats = [c for c in df.columns if c.startswith("f")]
    cfg = MultiHorizonConfig(
        backbone="lightgbm",
        horizons=[1, 5, 10],
        params={"n_estimators": 30, "num_leaves": 7, "min_data_in_leaf": 5, "verbose": -1},
        feature_columns=feats,
    )
    train, test = df.iloc[:180], df.iloc[180:]
    model = MultiHorizonModel(cfg).fit(train)
    preds = model.predict_all_horizons(test[feats])
    assert set(preds.columns) == {f"y_pred_h{h}" for h in (1, 5, 10)}
    blended = model.predict_blended(test[feats])
    assert blended.shape == (len(test),)


def test_multi_horizon_save_load(tmp_path):
    df = _toy_dataset(n=120)
    feats = [c for c in df.columns if c.startswith("f")]
    cfg = MultiHorizonConfig(
        backbone="lightgbm",
        horizons=[1, 3],
        params={"n_estimators": 20, "num_leaves": 5, "min_data_in_leaf": 3, "verbose": -1},
        feature_columns=feats,
    )
    model = MultiHorizonModel(cfg).fit(df.iloc[:80])
    out_dir = tmp_path / "mh_model"
    model.save(str(out_dir))
    assert (out_dir / "meta.json").exists()

    loaded = MultiHorizonModel.load(str(out_dir))
    p1 = model.predict_all_horizons(df.iloc[80:][feats])
    p2 = loaded.predict_all_horizons(df.iloc[80:][feats])
    for col in p1.columns:
        np.testing.assert_allclose(p1[col].to_numpy(), p2[col].to_numpy(), atol=1e-6)

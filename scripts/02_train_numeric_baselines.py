"""
scripts/02_train_numeric_baselines.py

Train LightGBM / XGBoost regressors on (price features → target_ret_<h>d).
Saves models to outputs/models/<name>_h<h>_s<seed>.joblib and per-sample
predictions to outputs/predictions/<name>_h<h>_s<seed>.parquet.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.numerical_agent import select_numerical_features
from src.data.split_dataset import time_based_split
from src.eval.prediction_metrics import prediction_metrics
from src.models import LightGBMModel, XGBoostModel
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet, set_global_seed

log = get_logger("scripts.02_train_numeric_baselines")


def _model_factory(name: str, params: dict, feature_columns: list[str]):
    if name == "lightgbm":
        return LightGBMModel(params=params, feature_columns=feature_columns)
    if name == "xgboost":
        return XGBoostModel(params=params, feature_columns=feature_columns)
    raise ValueError(f"unknown model name: {name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)

    feats = pd.read_parquet(Path(data_cfg["paths"]["processed_dir"]) / "price_features.parquet")
    feat_cols = select_numerical_features(list(feats.columns))
    log.info("using %d numerical features", len(feat_cols))

    split = time_based_split(
        feats,
        train_end=data_cfg["train_val_test_split"]["train_end"],
        val_end=data_cfg["train_val_test_split"]["val_end"],
        test_end=data_cfg["train_val_test_split"]["test_end"],
    )

    model_dir = Path(cfg["paths"]["model_dir"])
    pred_dir = Path(cfg["paths"]["predictions"])

    horizons = data_cfg["target_horizons"]
    seeds = cfg.get("seeds", [42])
    results = []
    for mdef in cfg["numerical_models"]:
        for h in horizons:
            target_col = f"target_ret_{h}d"
            for seed in seeds:
                set_global_seed(seed)
                params = dict(mdef["params"])
                if "random_state" in params:
                    params["random_state"] = seed
                model = _model_factory(mdef["name"], params, feat_cols)
                train = split.train.dropna(subset=[target_col])
                val   = split.val.dropna(subset=[target_col])
                test  = split.test.dropna(subset=[target_col])
                if train.empty or test.empty:
                    log.warning("skip %s h=%d seed=%d (empty split)", mdef["name"], h, seed)
                    continue
                try:
                    model.fit(train, train[target_col].to_numpy(),
                              eval_set=(val[feat_cols], val[target_col].to_numpy()))
                except Exception as exc:
                    log.error("fit failed: %s", exc)
                    continue
                yhat = model.predict(test)
                metrics = prediction_metrics(test[target_col].to_numpy(), yhat,
                                             groups=test["datetime"].to_numpy())
                metrics.update({"model": mdef["name"], "horizon": h, "seed": seed})
                results.append(metrics)
                model_path = model_dir / f"{mdef['name']}_h{h}_s{seed}.joblib"
                ensure_dir(model_path)
                model.save(str(model_path))
                pred_df = test[["datetime", "instrument", target_col]].copy()
                pred_df["y_pred"] = yhat
                save_parquet(pred_df, pred_dir / f"{mdef['name']}_h{h}_s{seed}.parquet")
                log.info("%s h=%d seed=%d  MAE=%.4f IC=%.3f",
                         mdef["name"], h, seed, metrics["mae"], metrics["ic"])

    if results:
        out = Path("outputs/metrics") / "numerical_baselines.csv"
        ensure_dir(out)
        pd.DataFrame(results).to_csv(out, index=False)
        log.info("metrics written to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

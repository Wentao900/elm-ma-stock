"""
scripts/11_train_neural_baselines.py  (V2, spec §16.2)

Train PatchTST and/or LSTM regressors per horizon. Saves models to
outputs/models/<name>_h<H>_s<seed>.pt + .json and predictions to
outputs/predictions/<name>_h<H>_s<seed>.parquet.

Requires the V2 extras (`pip install -e .[v2]`); a clear RuntimeError is
raised if torch is missing.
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
from src.models import (
    LSTMConfig, LSTMModel,
    PatchTSTConfig, PatchTSTModel,
    build_sequence_arrays,
)
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet, set_global_seed

log = get_logger("scripts.11_train_neural_baselines")


def _make_model(name: str, params: dict, n_features: int, seq_len: int):
    if name == "lstm":
        cfg = LSTMConfig(input_size=n_features, **params)
        return LSTMModel(config=cfg)
    if name == "patchtst":
        cfg = PatchTSTConfig(input_size=n_features, seq_len=seq_len, **params)
        return PatchTSTModel(config=cfg)
    raise ValueError(f"unknown neural model: {name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)

    if "neural_models" not in cfg:
        log.error("model.yaml lacks 'neural_models' block")
        return 2

    feats = pd.read_parquet(Path(data_cfg["paths"]["processed_dir"]) / "price_features.parquet")
    feat_cols = select_numerical_features(list(feats.columns))
    window = cfg.get("sequence", {}).get("window", 30)
    log.info("using %d features, window=%d", len(feat_cols), window)

    split = time_based_split(
        feats,
        train_end=data_cfg["train_val_test_split"]["train_end"],
        val_end=data_cfg["train_val_test_split"]["val_end"],
        test_end=data_cfg["train_val_test_split"]["test_end"],
    )

    horizons = data_cfg["target_horizons"]
    seeds = cfg.get("seeds", [42])
    model_dir = Path(cfg["paths"]["model_dir"])
    pred_dir = Path(cfg["paths"]["predictions"])

    rows = []
    for mdef in cfg["neural_models"]:
        if not mdef.get("enable", True):
            log.info("skipping disabled model %s", mdef["name"])
            continue
        for h in horizons:
            tgt = f"target_ret_{h}d"
            train_seq = build_sequence_arrays(split.train.dropna(subset=[tgt]),
                                              feat_cols, tgt, window=window)
            val_seq   = build_sequence_arrays(split.val.dropna(subset=[tgt]),
                                              feat_cols, tgt, window=window)
            test_seq  = build_sequence_arrays(split.test.dropna(subset=[tgt]),
                                              feat_cols, tgt, window=window)
            if len(train_seq.y) == 0 or len(test_seq.y) == 0:
                log.warning("skip %s h=%d (empty sequences)", mdef["name"], h)
                continue
            for seed in seeds:
                set_global_seed(seed)
                params = dict(mdef["params"])
                params["seed"] = seed
                try:
                    model = _make_model(mdef["name"], params, n_features=len(feat_cols), seq_len=window)
                    model.feature_columns = list(feat_cols)
                    model.fit(train_seq.X, train_seq.y,
                              X_val=val_seq.X if len(val_seq.y) else None,
                              y_val=val_seq.y if len(val_seq.y) else None)
                    yhat = model.predict(test_seq.X)
                except Exception as exc:
                    log.error("%s h=%d seed=%d failed: %s", mdef["name"], h, seed, exc)
                    continue
                metrics = prediction_metrics(test_seq.y, yhat, groups=test_seq.dates)
                metrics.update({"model": mdef["name"], "horizon": h, "seed": seed,
                                "n_test": int(len(test_seq.y))})
                rows.append(metrics)
                model_path = model_dir / f"{mdef['name']}_h{h}_s{seed}.pt"
                ensure_dir(model_path)
                model.save(str(model_path))
                pred_df = pd.DataFrame({
                    "datetime":   test_seq.dates,
                    "instrument": test_seq.instruments,
                    tgt: test_seq.y,
                    "y_pred":     yhat,
                })
                save_parquet(pred_df, pred_dir / f"{mdef['name']}_h{h}_s{seed}.parquet")
                log.info("%s h=%d seed=%d  MAE=%.4f IC=%.3f",
                         mdef["name"], h, seed, metrics["mae"], metrics["ic"])

    if rows:
        out = Path("outputs/metrics") / "neural_baselines.csv"
        ensure_dir(out)
        pd.DataFrame(rows).to_csv(out, index=False)
        log.info("metrics → %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

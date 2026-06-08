"""
scripts/13_run_multi_horizon.py  (V3, spec §16.3)

Train a `MultiHorizonModel` (one LightGBM per horizon) and write per-horizon
predictions plus a blended scalar signal.

Outputs:
    outputs/models/multi_horizon_{backbone}/horizon_{h}.joblib
    outputs/models/multi_horizon_{backbone}/meta.json
    outputs/predictions/multi_horizon_{backbone}.parquet
    outputs/metrics/multi_horizon_{backbone}.json
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.numerical_agent import select_numerical_features
from src.data.split_dataset import time_based_split
from src.eval.prediction_metrics import prediction_metrics
from src.models import MultiHorizonConfig, MultiHorizonModel
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet, set_global_seed

log = get_logger("scripts.13_run_multi_horizon")


def _parse_horizons(value: str | None) -> list[int]:
    if value is None:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def _price_features_path(data_cfg: dict) -> Path:
    paths = data_cfg["paths"]
    return Path(paths.get("price_features", Path(paths["processed_dir"]) / "price_features.parquet"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--backbone", default="lightgbm", choices=["lightgbm", "xgboost"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--horizons", default=None, help="comma-separated horizons")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)
    set_global_seed(args.seed)

    pred_path = Path(cfg["paths"]["predictions"]) / f"multi_horizon_{args.backbone}.parquet"
    model_dir = Path(cfg["paths"]["model_dir"]) / f"multi_horizon_{args.backbone}"
    if args.skip_existing and pred_path.exists() and model_dir.exists():
        log.info("skip existing multi-horizon %s", args.backbone)
        return 0

    feats_path = _price_features_path(data_cfg)
    feats = pd.read_parquet(feats_path)
    feat_cols = select_numerical_features(list(feats.columns))
    horizons = _parse_horizons(args.horizons) or list(data_cfg["target_horizons"])
    log.info("using %d features from %s", len(feat_cols), feats_path)

    # locate the per-horizon params for the chosen backbone
    base_params = {}
    for m in cfg.get("numerical_models", []):
        if m["name"] == args.backbone:
            base_params = dict(m["params"])
            break
    base_params["random_state"] = args.seed

    split = time_based_split(
        feats,
        train_end=data_cfg["train_val_test_split"]["train_end"],
        val_end=data_cfg["train_val_test_split"]["val_end"],
        test_end=data_cfg["train_val_test_split"]["test_end"],
    )

    mh = MultiHorizonModel(MultiHorizonConfig(
        backbone=args.backbone,
        horizons=list(horizons),
        params=base_params,
        feature_columns=feat_cols,
    )).fit(split.train, val_df=split.val)

    test_pred = mh.predict_all_horizons(split.test[feat_cols])
    test_pred["y_pred_blended"] = mh.predict_blended(split.test[feat_cols])
    test_pred["datetime"]   = split.test["datetime"].values
    test_pred["instrument"] = split.test["instrument"].astype(str).values
    for h in horizons:
        tgt = f"target_ret_{h}d"
        test_pred[tgt] = split.test[tgt].values

    save_parquet(test_pred, pred_path)
    log.info("wrote %d × %d predictions → %s", *test_pred.shape, pred_path)

    metrics = {"backbone": args.backbone, "horizons": list(horizons),
               "blend_weights": mh.config.blend_weights}
    for h in horizons:
        tgt = f"target_ret_{h}d"
        col = f"y_pred_h{h}"
        if col in test_pred.columns:
            sub = test_pred.dropna(subset=[tgt, col])
            if not sub.empty:
                m = prediction_metrics(sub[tgt].to_numpy(), sub[col].to_numpy(),
                                       groups=sub["datetime"].to_numpy())
                metrics[f"h{h}"] = m
    out_metrics = Path("outputs/metrics") / f"multi_horizon_{args.backbone}.json"
    ensure_dir(out_metrics)
    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=float)
    log.info("metrics → %s", out_metrics)

    mh.save(str(model_dir))
    log.info("saved models → %s", model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

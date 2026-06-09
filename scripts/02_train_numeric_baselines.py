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


def _parse_csv_arg(value: str | None, cast=str) -> list:
    if value is None:
        return []
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def _price_features_path(data_cfg: dict) -> Path:
    paths = data_cfg["paths"]
    return Path(paths.get("price_features", Path(paths["processed_dir"]) / "price_features.parquet"))


def _finite_frame(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> pd.DataFrame:
    cols = feature_cols + [target_col]
    out = df.replace([np.inf, -np.inf], np.nan).dropna(subset=cols).copy()
    return out


def _finite_predictions(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask], np.asarray(groups)[mask]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--models", default=None, help="comma-separated model names")
    ap.add_argument("--horizons", default=None, help="comma-separated horizons")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--target-mode", choices=["raw", "abnormal"], default="raw")
    ap.add_argument("--output-suffix", default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)

    feats_path = _price_features_path(data_cfg)
    feats = pd.read_parquet(feats_path)
    feat_cols = select_numerical_features(list(feats.columns))
    log.info("using %d numerical features from %s", len(feat_cols), feats_path)

    split = time_based_split(
        feats,
        train_end=data_cfg["train_val_test_split"]["train_end"],
        val_end=data_cfg["train_val_test_split"]["val_end"],
        test_end=data_cfg["train_val_test_split"]["test_end"],
    )

    model_dir = Path(cfg["paths"]["model_dir"])
    pred_dir = Path(cfg["paths"]["predictions"])

    selected_models = set(_parse_csv_arg(args.models))
    horizons = _parse_csv_arg(args.horizons, int) or list(data_cfg["target_horizons"])
    seeds = _parse_csv_arg(args.seeds, int) or list(cfg.get("seeds", [42]))
    suffix = args.output_suffix if args.output_suffix is not None else ("_abnormal" if args.target_mode == "abnormal" else "")
    results = []
    for mdef in cfg["numerical_models"]:
        if selected_models and mdef["name"] not in selected_models:
            continue
        for h in horizons:
            raw_target_col = f"target_ret_{h}d"
            target_col = f"target_abnormal_ret_{h}d" if args.target_mode == "abnormal" else raw_target_col
            for seed in seeds:
                model_path = model_dir / f"{mdef['name']}_h{h}_s{seed}{suffix}.joblib"
                pred_path = pred_dir / f"{mdef['name']}_h{h}_s{seed}{suffix}.parquet"
                if args.skip_existing and model_path.exists() and pred_path.exists():
                    log.info("skip existing %s h=%d seed=%d", mdef["name"], h, seed)
                    continue
                set_global_seed(seed)
                params = dict(mdef["params"])
                if "random_state" in params:
                    params["random_state"] = seed
                model = _model_factory(mdef["name"], params, feat_cols)
                train = _finite_frame(split.train, feat_cols, target_col)
                val   = _finite_frame(split.val, feat_cols, target_col)
                test  = _finite_frame(split.test, feat_cols, target_col)
                if train.empty or test.empty:
                    log.warning("skip %s h=%d seed=%d (empty split)", mdef["name"], h, seed)
                    continue
                try:
                    eval_set = (val[feat_cols], val[target_col].to_numpy()) if not val.empty else None
                    model.fit(train, train[target_col].to_numpy(), eval_set=eval_set)
                except Exception as exc:
                    log.error("fit failed: %s", exc)
                    continue
                yhat = model.predict(test)
                y_true, y_pred, groups = _finite_predictions(
                    test[target_col].to_numpy(), yhat, test["datetime"].to_numpy()
                )
                if len(y_true) == 0:
                    log.error("skip %s h=%d seed=%d (no finite predictions)", mdef["name"], h, seed)
                    continue
                metrics = prediction_metrics(y_true, y_pred, groups=groups)
                metrics.update({"model": mdef["name"], "horizon": h, "seed": seed, "target_mode": args.target_mode})
                results.append(metrics)
                ensure_dir(model_path)
                model.save(str(model_path))
                pred_cols = ["datetime", "instrument", target_col]
                if raw_target_col in test.columns and raw_target_col not in pred_cols:
                    pred_cols.append(raw_target_col)
                pred_df = test[pred_cols].copy()
                pred_df = pred_df.rename(columns={target_col: "target"})
                if raw_target_col in pred_df.columns:
                    pred_df = pred_df.rename(columns={raw_target_col: f"raw_target_ret_{h}d"})
                pred_df["target_mode"] = args.target_mode
                pred_df["y_pred"] = yhat
                finite_mask = np.isfinite(pred_df["target"].to_numpy(dtype=float)) & np.isfinite(pred_df["y_pred"].to_numpy(dtype=float))
                pred_df = pred_df.loc[finite_mask].reset_index(drop=True)
                save_parquet(pred_df, pred_path)
                log.info("%s h=%d seed=%d  MAE=%.4f IC=%.3f",
                         mdef["name"], h, seed, metrics["mae"], metrics["ic"])

    if results:
        out = Path("outputs/metrics") / "numerical_baselines.csv"
        ensure_dir(out)
        new_df = pd.DataFrame(results)
        if out.exists():
            old_df = pd.read_csv(out)
            new_df = pd.concat([old_df, new_df], ignore_index=True)
            new_df = new_df.drop_duplicates(subset=["model", "horizon", "seed", "target_mode"], keep="last")
        new_df.to_csv(out, index=False)
        log.info("metrics written to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

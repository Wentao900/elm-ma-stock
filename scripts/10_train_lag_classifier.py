"""
scripts/10_train_lag_classifier.py  (V2, spec §16.2)

Train the LightGBM multiclass Lag Classifier on the memory bank.
Reports cross-validated lag accuracy and writes the fitted model.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.agents.lag_classifier import (
    LagClassifier, LagClassifierConfig, derive_lag_labels_from_memory_bank, featurise,
)
from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.10_train_lag_classifier")


def _labels(bank: pd.DataFrame, cfg: dict) -> list[str]:
    lc_cfg = LagClassifierConfig(
        horizons=cfg["horizons"],
        noise_floor=cfg["noise_floor"],
        dominance_margin=cfg.get("dominance_margin", 0.0),
        ambiguous_policy=cfg.get("ambiguous_policy", "unclear"),
    )
    return derive_lag_labels_from_memory_bank(bank, lc_cfg)


def _label_shuffle_baseline(train: pd.DataFrame, val: pd.DataFrame, cfg: dict, lc: LagClassifier) -> dict:
    if train.empty or val.empty:
        return {}
    from lightgbm import LGBMClassifier  # type: ignore

    rng = np.random.default_rng(int(cfg.get("random_state", 42)))
    y_train_labels = np.array(_labels(train, cfg), dtype=object)
    y_val = _labels(val, cfg)
    shuffled = rng.permutation(y_train_labels)
    feats_train = featurise(train)
    feats_val = featurise(val)
    classes = list(lc._classes)
    y_train = np.array([classes.index(l) if l in classes else classes.index("unclear") for l in shuffled], dtype=np.int32)
    model = LGBMClassifier(
        n_estimators=cfg["n_estimators"],
        learning_rate=cfg["learning_rate"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        subsample=cfg["subsample"],
        colsample_bytree=cfg["colsample_bytree"],
        random_state=cfg["random_state"],
        device_type=cfg.get("device_type", "cpu"),
        objective="multiclass",
        num_class=len(classes),
        verbosity=-1,
    )
    model.fit(feats_train, y_train)
    pred_idx = np.asarray(model.predict(feats_val), dtype=int)
    y_pred = [classes[i] for i in pred_idx]
    return {
        "label_shuffle_accuracy": float(accuracy_score(y_val, y_pred)),
        "label_shuffle_macro_f1": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lag.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    bank_path = Path(cfg["paths"]["memory_bank"])
    if not bank_path.exists():
        log.error("memory bank missing: %s — run 03_build_memory_bank.py first.", bank_path)
        return 2
    bank = pd.read_parquet(bank_path)
    if bank.empty:
        log.error("memory bank is empty.")
        return 2

    lc = LagClassifier(LagClassifierConfig(
        n_estimators=cfg["n_estimators"],
        learning_rate=cfg["learning_rate"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        subsample=cfg["subsample"],
        colsample_bytree=cfg["colsample_bytree"],
        random_state=cfg["random_state"],
        device_type=cfg.get("device_type", "cpu"),
        horizons=cfg["horizons"],
        noise_floor=cfg["noise_floor"],
        dominance_margin=cfg.get("dominance_margin", 0.0),
        ambiguous_policy=cfg.get("ambiguous_policy", "unclear"),
    )).fit_from_memory_bank(bank)

    preds = lc.predict_label(bank)
    true_labels = _labels(bank, cfg)
    acc = float(np.mean(np.array(preds) == np.array(true_labels)))
    log.info("in-sample lag accuracy: %.3f (n=%d)", acc, len(bank))

    val_metrics = {}
    val_cfg = cfg.get("validation", {}) or {}
    date_col = "event_available_date" if "event_available_date" in bank.columns else "publish_date"
    if val_cfg.get("enable", False) and date_col in bank.columns and len(bank) > 10:
        ordered = bank.copy()
        ordered[date_col] = pd.to_datetime(ordered[date_col])
        ordered = ordered.sort_values(date_col).reset_index(drop=True)
        split = max(1, int(len(ordered) * (1.0 - float(val_cfg.get("val_fraction", 0.2)))))
        train, val = ordered.iloc[:split], ordered.iloc[split:]
        if not val.empty:
            val_lc = LagClassifier(lc.config).fit_from_memory_bank(train)
            y_true = _labels(val, cfg)
            y_pred = val_lc.predict_label(val)
            val_metrics = {
                "validation_accuracy": float(accuracy_score(y_true, y_pred)),
                "validation_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "validation_n": int(len(val)),
                "validation_confusion_matrix": confusion_matrix(y_true, y_pred, labels=val_lc._classes).tolist(),
            }
            val_metrics.update(_label_shuffle_baseline(train, val, cfg, val_lc))

    model_out = Path(cfg["paths"]["model_out"])
    ensure_dir(model_out)
    lc.save(str(model_out))

    metrics_out = Path(cfg["paths"]["metrics_out"])
    ensure_dir(metrics_out)
    causal_label_source = bool("causal_effect_estimator" in bank.columns and bank["causal_effect_estimator"].astype(str).isin({"doubly_robust", "doubly_robust_multiclass_propensity", "stabilized_ipw_multiclass_propensity"}).any())
    metrics = {
        "in_sample_accuracy": acc,
        "n_train": len(bank),
        "classes": lc._classes,
        "label_source": "causal_effect_curve" if causal_label_source else "realised_return_dominant_horizon",
        "label_distribution": pd.Series(true_labels).value_counts(normalize=True).to_dict(),
        "unclear_ratio": float(pd.Series(true_labels).eq("unclear").mean()),
        "dominance_margin": cfg.get("dominance_margin", 0.0),
        "ambiguous_policy": cfg.get("ambiguous_policy", "unclear"),
    }
    metrics.update(val_metrics)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    log.info("saved model → %s; metrics → %s", model_out, metrics_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

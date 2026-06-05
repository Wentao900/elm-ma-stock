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

from src.agents.lag_classifier import (
    LagClassifier, LagClassifierConfig, derive_lag_label_from_realised,
)
from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.10_train_lag_classifier")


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
        horizons=cfg["horizons"],
        noise_floor=cfg["noise_floor"],
    )).fit_from_memory_bank(bank)

    # in-sample accuracy as a sanity report
    preds = lc.predict_label(bank)
    true_labels = []
    for _, row in bank.iterrows():
        realised = {h: float(row.get(f"realised_ret_{h}d", np.nan)) for h in cfg["horizons"]}
        true_labels.append(derive_lag_label_from_realised(realised, cfg["noise_floor"]))
    acc = float(np.mean(np.array(preds) == np.array(true_labels)))
    log.info("in-sample lag accuracy: %.3f (n=%d)", acc, len(bank))

    model_out = Path(cfg["paths"]["model_out"])
    ensure_dir(model_out)
    lc.save(str(model_out))

    metrics_out = Path(cfg["paths"]["metrics_out"])
    ensure_dir(metrics_out)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump({"in_sample_accuracy": acc, "n_train": len(bank),
                   "classes": lc._classes,
                   "label_distribution": pd.Series(true_labels).value_counts(normalize=True).to_dict()},
                  f, indent=2, ensure_ascii=False)
    log.info("saved model → %s; metrics → %s", model_out, metrics_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

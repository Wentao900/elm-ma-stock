"""
scripts/28_build_baseline_ensemble.py

Build simple seed ensembles for existing baseline predictions.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import ensure_dir, get_logger

log = get_logger("scripts.28_build_baseline_ensemble")


def _target_col(horizon: int) -> str:
    return f"target_ret_{horizon}d"


def _load_seed(path: Path, horizon: int, pred_col: str) -> pd.DataFrame | None:
    if not path.exists():
        log.warning("missing seed prediction: %s", path)
        return None
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    tgt = _target_col(horizon)
    if "target" not in df.columns:
        df = df.rename(columns={tgt: "target"})
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df[pred_col] = pd.to_numeric(df["y_pred"], errors="coerce")
    return df[["datetime", "instrument", "target", pred_col]].dropna().drop_duplicates(["datetime", "instrument"], keep="last")


def build_ensemble(model: str, horizon: int, seeds: list[int], input_dir: Path, output_dir: Path) -> pd.DataFrame:
    frames = []
    for seed in seeds:
        df = _load_seed(input_dir / f"{model}_h{horizon}_s{seed}.parquet", horizon, f"pred_s{seed}")
        if df is not None:
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no predictions found for {model} h{horizon}")
    out = frames[0]
    for df in frames[1:]:
        out = out.merge(df, on=["datetime", "instrument", "target"], how="inner")
    pred_cols = [c for c in out.columns if c.startswith("pred_s")]
    out["y_pred"] = out[pred_cols].mean(axis=1)
    out = out[["datetime", "instrument", "target", "y_pred"]].copy()
    out_path = output_dir / f"{model}_h{horizon}_ensemble.parquet"
    ensure_dir(out_path)
    out.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows, %d seeds)", out_path, len(out), len(pred_cols))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lightgbm,xgboost")
    ap.add_argument("--horizons", default="3,10")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--input-dir", default="outputs/predictions/csi300/baselines")
    ap.add_argument("--output-dir", default="outputs/predictions/csi300/baselines")
    args = ap.parse_args()

    models = [v.strip() for v in args.models.split(",") if v.strip()]
    horizons = [int(v.strip()) for v in args.horizons.split(",") if v.strip()]
    seeds = [int(v.strip()) for v in args.seeds.split(",") if v.strip()]
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    for model in models:
        for horizon in horizons:
            build_ensemble(model, horizon, seeds, input_dir, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build abnormal-return targets for price features."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.causal.abnormal_targets import add_abnormal_targets
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.24_build_abnormal_targets")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--metrics-out", default=None)
    args = ap.parse_args()

    data_cfg = load_yaml(args.data_config)
    paths = data_cfg["paths"]
    in_path = Path(args.input or paths.get("price_features", Path(paths["processed_dir"]) / "price_features.parquet"))
    if not in_path.exists():
        log.error("price features missing: %s", in_path)
        return 2
    feats = pd.read_parquet(in_path)
    horizons = tuple(int(h) for h in data_cfg.get("target_horizons", [1, 3, 5, 10]))
    out = add_abnormal_targets(feats, horizons=horizons)
    out_path = Path(args.output)
    ensure_dir(out_path)
    save_parquet(out, out_path)

    metrics = {"n_rows": int(len(out)), "horizons": {}}
    for h in horizons:
        col = f"target_abnormal_ret_{int(h)}d"
        peer_col = f"target_counterfactual_n_peers_{int(h)}d"
        if col in out.columns:
            s = pd.to_numeric(out[col], errors="coerce")
            metrics["horizons"][str(h)] = {
                "coverage": float(s.notna().mean()),
                "mean": float(s.mean()),
                "std": float(s.std()),
                "mean_peers": float(pd.to_numeric(out[peer_col], errors="coerce").mean()) if peer_col in out.columns else 0.0,
            }
    metrics_path = Path(args.metrics_out) if args.metrics_out else out_path.with_suffix(".metrics.json")
    ensure_dir(metrics_path)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("abnormal targets → %s", out_path)
    log.info("metrics → %s", metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

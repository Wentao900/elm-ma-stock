"""
Estimate horizon-wise event lag effects for the memory bank using a fixed
causal-learning procedure and write causal provenance diagnostics.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.causal.estimators import CausalEstimatorConfig
from src.causal.memory_effects import annotate_memory_bank_with_causal_effects, annotate_memory_bank_with_ipw_effects
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.21_estimate_causal_lag_effects")


def _load_horizons(agent_cfg: dict, lag_cfg: dict | None) -> tuple[int, ...]:
    if lag_cfg and "horizons" in lag_cfg:
        return tuple(int(h) for h in lag_cfg["horizons"])
    return tuple(int(h) for h in agent_cfg.get("memory_bank", {}).get("horizons", [1, 3, 5, 10]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-config", default="configs/agent.yaml")
    ap.add_argument("--lag-config", default="configs/lag.yaml")
    ap.add_argument("--memory-bank", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--diagnostics-out", default="outputs/metrics/causal_lag_effects.json")
    ap.add_argument("--estimator", choices=["dr", "ipw"], default="dr")
    args = ap.parse_args()

    agent_cfg = load_yaml(args.agent_config)
    lag_cfg = load_yaml(args.lag_config) if Path(args.lag_config).exists() else None
    memory_path = Path(args.memory_bank or agent_cfg["paths"]["memory_bank"])
    if not memory_path.exists():
        log.error("memory bank missing: %s", memory_path)
        return 2
    bank = pd.read_parquet(memory_path)
    horizons = _load_horizons(agent_cfg, lag_cfg)
    cfg = CausalEstimatorConfig(horizons=horizons)
    if args.estimator == "ipw":
        annotated, diagnostics = annotate_memory_bank_with_ipw_effects(bank, cfg)
    else:
        annotated, diagnostics = annotate_memory_bank_with_causal_effects(bank, cfg)

    out_path = Path(args.output or memory_path)
    ensure_dir(out_path)
    save_parquet(annotated, out_path)

    diag_path = Path(args.diagnostics_out)
    ensure_dir(diag_path)
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2, ensure_ascii=False, default=str)

    log.info("causal lag effects estimated: %d rows, %d groups → %s", len(annotated), len(diagnostics.get("groups", [])), out_path)
    log.info("diagnostics → %s", diag_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

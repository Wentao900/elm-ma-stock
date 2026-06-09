"""Run causal placebo, event-shuffle and pre-trend diagnostics."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.causal.estimators import CausalEstimatorConfig
from src.causal.placebo import run_causal_placebos
from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.22_run_causal_placebo")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-config", default="configs/agent.yaml")
    ap.add_argument("--lag-config", default="configs/lag.yaml")
    ap.add_argument("--memory-bank", default=None)
    ap.add_argument("--output", default="outputs/metrics/causal_placebo.json")
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    agent_cfg = load_yaml(args.agent_config)
    lag_cfg = load_yaml(args.lag_config) if Path(args.lag_config).exists() else {}
    memory_path = Path(args.memory_bank or agent_cfg["paths"]["memory_bank"])
    if not memory_path.exists():
        log.error("memory bank missing: %s", memory_path)
        return 2
    bank = pd.read_parquet(memory_path)
    if args.max_rows is not None and len(bank) > int(args.max_rows):
        bank = bank.sample(n=int(args.max_rows), random_state=int(lag_cfg.get("random_state", 42))).reset_index(drop=True)
        log.info("sampled memory bank for placebo: n=%d", len(bank))
    horizons = tuple(int(h) for h in lag_cfg.get("horizons", agent_cfg.get("memory_bank", {}).get("horizons", [1, 3, 5, 10])))
    cfg = CausalEstimatorConfig(horizons=horizons)
    diagnostics = run_causal_placebos(bank, cfg=cfg, random_state=int(lag_cfg.get("random_state", 42)))

    out = Path(args.output)
    ensure_dir(out)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2, ensure_ascii=False, default=str)
    log.info("causal placebo diagnostics → %s", out)
    log.info("summary: %s", diagnostics.get("summary", {}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

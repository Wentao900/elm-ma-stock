"""Build memory-bank abnormal returns using leave-one-out market/sector counterfactuals."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.causal.counterfactual_returns import add_abnormal_returns
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.23_build_abnormal_memory_bank")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-config", default="configs/agent.yaml")
    ap.add_argument("--lag-config", default="configs/lag.yaml")
    ap.add_argument("--memory-bank", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--metrics-out", default=None)
    args = ap.parse_args()

    agent_cfg = load_yaml(args.agent_config)
    lag_cfg = load_yaml(args.lag_config) if Path(args.lag_config).exists() else {}
    memory_path = Path(args.memory_bank or agent_cfg["paths"]["memory_bank"])
    if not memory_path.exists():
        log.error("memory bank missing: %s", memory_path)
        return 2
    bank = pd.read_parquet(memory_path)
    horizons = tuple(int(h) for h in lag_cfg.get("horizons", agent_cfg.get("memory_bank", {}).get("horizons", [1, 3, 5, 10])))
    out = add_abnormal_returns(bank, horizons=horizons)
    out_path = Path(args.output)
    ensure_dir(out_path)
    save_parquet(out, out_path)

    metrics = {"n_rows": int(len(out)), "horizons": {}}
    for h in horizons:
        col = f"abnormal_ret_{int(h)}d"
        cf_col = f"counterfactual_ret_{int(h)}d"
        peer_col = f"counterfactual_n_peers_{int(h)}d"
        if col in out.columns:
            s = pd.to_numeric(out[col], errors="coerce")
            metrics["horizons"][str(h)] = {
                "abnormal_coverage": float(s.notna().mean()),
                "mean_abnormal_return": float(s.mean()),
                "std_abnormal_return": float(s.std()),
                "counterfactual_coverage": float(pd.to_numeric(out[cf_col], errors="coerce").notna().mean()) if cf_col in out.columns else 0.0,
                "mean_peers": float(pd.to_numeric(out[peer_col], errors="coerce").mean()) if peer_col in out.columns else 0.0,
            }
    metrics_path = Path(args.metrics_out) if args.metrics_out else out_path.with_suffix(".metrics.json")
    ensure_dir(metrics_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    log.info("abnormal memory bank: %d rows → %s", len(out), out_path)
    log.info("metrics → %s", metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

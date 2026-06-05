"""
scripts/04_run_single_agent.py

'Single ELM agent' control (spec §8.1). Runs the same evidence pipeline but
with the coordinator in "single" mode (average of normalised scores).
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import copy

from src.utils import get_logger, load_yaml

# delegate to the multi-agent runner but force coordinator mode = single
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_ma_runner", ROOT / "05_run_multi_agent.py")
_ma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_ma)   # type: ignore[arg-type]

log = get_logger("scripts.04_run_single_agent")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    agent_cfg = copy.deepcopy(load_yaml(args.config))
    data_cfg = load_yaml(args.data_config)
    agent_cfg["paths"]["predictions"] = agent_cfg["paths"]["predictions"]
    agent_cfg["paths"]["agent_logs"]  = agent_cfg["paths"]["agent_logs"]
    # Single mode = average of normalised scores; no conflict / risk gating.
    agent_cfg["agents"]["coordinator"]["lambda_conflict"] = 0.0
    agent_cfg["agents"]["coordinator"]["mu_risk"] = 0.0
    out = _ma._run_for_horizon(args.horizon, agent_cfg, data_cfg, seed=args.seed)
    log.info("single-agent variant done: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

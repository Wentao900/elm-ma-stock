"""
scripts/18_run_full_validation.py

Orchestrate post-optimization validation:
  07 backtest → 16 mini-benchmark → 06 ablation (subset) →
  00d extended universe → 17 rolling → 08 tables
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import subprocess
import sys
from pathlib import Path

from src.utils import get_logger, load_yaml

log = get_logger("scripts.18_run_full_validation")
ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> int:
    log.info("→ %s", " ".join(cmd))
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_ablation", action="store_true")
    ap.add_argument("--skip_extended", action="store_true")
    args = ap.parse_args()
    py = sys.executable

    steps = [
        [py, str(ROOT / "07_run_backtest.py")],
        [py, str(ROOT / "16_run_mini_benchmark.py")],
    ]
    if not args.skip_ablation:
        bench = load_yaml("configs/benchmark.yaml")
        variants = bench["ablation"]["variants"]
        steps.append([
            py, str(ROOT / "06_run_ablation.py"),
            "--horizons", str(bench["ablation"]["horizons"][0]),
            "--seeds", str(bench["ablation"]["seeds"][0]),
            "--variants", *variants,
            "--backtest",
        ])
        steps.append([py, str(ROOT / "16_run_mini_benchmark.py")])
    if not args.skip_extended:
        if load_yaml("configs/benchmark_universe.yaml").get("use_csi300_full"):
            steps.append([py, str(ROOT / "00e_prepare_csi300_universe.py")])
        else:
            steps.append([py, str(ROOT / "00d_prepare_extended_universe.py")])
        steps.append([py, str(ROOT / "17_run_rolling_benchmark.py")])
    steps.append([py, str(ROOT / "19_run_method_c_report.py")])
    steps.append([py, str(ROOT / "08_make_tables.py"), "--latex"])

    rc = 0
    for cmd in steps:
        if _run(cmd) != 0:
            log.error("step failed: %s", cmd)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("reviewer_runner", ROOT / "scripts/27_run_reviewer_residual_memory_suite.py")
reviewer_runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reviewer_runner)  # type: ignore[union-attr]


def test_runner_dry_run_command_list_contains_core_steps():
    args = reviewer_runner.argparse.Namespace(
        horizon=5,
        qlib_prediction="missing_pred.parquet",
        qlib_history="missing_hist.parquet",
        device="cpu",
        tag="unit",
        seed=1,
        memory_mode="expanding",
        memory_cutoff="2023-12-31",
        limit_days=2,
        holdout_start="2024-01-01",
        holdout_end="2024-12-31",
        tables=True,
        figures=True,
    )
    commands = reviewer_runner.build_commands(args)
    flat = [" ".join(cmd) for cmd in commands]
    assert any("23_run_residual_memory_overlay.py" in c for c in flat)
    assert any("28_audit_residual_memory_leakage.py" in c for c in flat)
    assert any("31_run_residual_memory_cost_sweep.py" in c for c in flat)

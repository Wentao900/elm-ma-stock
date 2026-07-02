"""One-command reviewer-response suite for residual event-memory experiments."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, get_logger

log = get_logger("scripts.27_run_reviewer_residual_memory_suite")

MVP_VARIANTS = [
    "residual_memory_rank_reliable",
    "residual_memory_rank_no_gate",
    "residual_memory_rank_stat_gate_only",
    "residual_memory_rank_semantic_gate_only",
    "residual_memory_event_type_mean",
    "residual_memory_random_embedding",
    "residual_memory_significant",
]


def build_commands(args: argparse.Namespace) -> list[list[str]]:
    variant_arg = ",".join(MVP_VARIANTS)
    base = [sys.executable]
    overlay = base + [
        "scripts/23_run_residual_memory_overlay.py",
        "--horizon", str(args.horizon),
        "--qlib-prediction", args.qlib_prediction,
        "--qlib-history", args.qlib_history,
        "--device", args.device,
        "--output-tag", args.tag,
        "--variants", variant_arg,
        "--seed", str(args.seed),
        "--memory-mode", args.memory_mode,
        "--memory-cutoff", args.memory_cutoff,
    ]
    if args.limit_days is not None:
        overlay += ["--limit-days", str(args.limit_days)]
    commands = [overlay]
    commands.append(base + [
        "scripts/28_audit_residual_memory_leakage.py",
        "--horizon", str(args.horizon),
        "--tag", args.tag,
        "--memory-mode", args.memory_mode,
        "--memory-cutoff", args.memory_cutoff,
    ])
    commands.append(base + ["scripts/29_audit_residual_memory_gate.py", "--horizon", str(args.horizon), "--tag", args.tag])
    commands.append(base + [
        "scripts/30_run_residual_memory_statistics.py",
        "--horizon", str(args.horizon),
        "--tag", args.tag,
        "--qlib-prediction", args.qlib_prediction,
        "--models", variant_arg,
        "--seed", str(args.seed),
    ])
    commands.append(base + [
        "scripts/30_run_residual_memory_statistics.py",
        "--horizon", str(args.horizon),
        "--tag", args.tag,
        "--qlib-prediction", args.qlib_prediction,
        "--models", variant_arg,
        "--seed", str(args.seed),
        "--start-date", args.holdout_start,
        "--end-date", args.holdout_end,
    ])
    commands.append(base + [
        "scripts/31_run_residual_memory_cost_sweep.py",
        "--horizon", str(args.horizon),
        "--tag", args.tag,
        "--qlib-prediction", args.qlib_prediction,
        "--models", "qlib_backbone," + variant_arg,
    ])
    if args.tables:
        commands.append(base + ["scripts/08_make_tables.py", "--metrics_dir", "outputs/metrics", "--output_dir", "outputs/tables", "--latex"])
    if args.figures:
        commands.append(base + ["scripts/32_make_reviewer_figures.py", "--metrics-dir", "outputs/metrics", "--output-dir", "outputs/figures", "--tag", args.tag])
    return commands


def _write_dry_run(commands: list[list[str]], tag: str) -> Path:
    path = Path("outputs/metrics") / f"reviewer_suite_dry_run_{tag}.txt"
    ensure_dir(path)
    path.write_text("\n".join(" ".join(cmd) for cmd in commands) + "\n", encoding="utf-8")
    return path


def _write_availability(args: argparse.Namespace) -> None:
    rows = [
        {"artifact": "qlib_prediction", "path": args.qlib_prediction, "available": Path(args.qlib_prediction).exists()},
        {"artifact": "qlib_history", "path": args.qlib_history, "available": Path(args.qlib_history).exists()},
    ]
    out = Path("outputs/metrics") / f"reviewer_suite_availability_h{args.horizon}_{args.tag}.csv"
    ensure_dir(out)
    pd.DataFrame(rows).to_csv(out, index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["mvp", "full"], default="mvp")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--tag", default="reviewer")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20260612)
    ap.add_argument("--limit-days", type=int, default=None)
    ap.add_argument("--memory-mode", choices=["expanding", "frozen"], default="expanding")
    ap.add_argument("--memory-cutoff", default="2023-12-31")
    ap.add_argument("--holdout-start", default="2024-01-01")
    ap.add_argument("--holdout-end", default="2024-12-31")
    ap.add_argument("--qlib-prediction", default="outputs/predictions/csi300/baselines/qlib_alpha158_h5_s1.parquet")
    ap.add_argument("--qlib-history", default="outputs/predictions/csi300/multiyear/qlib_alpha158_h5_s1_2021_2024.parquet")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()

    _write_availability(args)
    commands = build_commands(args)
    if args.dry_run:
        path = _write_dry_run(commands, args.tag)
        log.info("wrote dry-run commands to %s", path)
        return 0
    for cmd in commands:
        log.info("running: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

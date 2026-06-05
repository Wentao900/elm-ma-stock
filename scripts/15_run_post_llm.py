"""
scripts/15_run_post_llm.py

Run pipeline steps that depend on event_table_llm.parquet:
    03_build_memory_bank → 05_run_multi_agent → 07_run_backtest → 08_make_tables

Usage (after 01_llm_structure_events completes):
    python scripts/15_run_post_llm.py --horizon 5
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        raise SystemExit(rc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--latex", action="store_true")
    args = ap.parse_args()

    ev = ROOT / "data/processed/event_table_llm.parquet"
    if not ev.exists():
        print(f"ERROR: missing {ev}", file=sys.stderr)
        return 2

    _run([sys.executable, "scripts/03_build_memory_bank.py"])
    _run([sys.executable, "scripts/05_run_multi_agent.py",
          "--config", "configs/agent.yaml", "--horizon", str(args.horizon)])
    _run([sys.executable, "scripts/07_run_backtest.py", "--config", "configs/backtest.yaml"])
    tbl = [sys.executable, "scripts/08_make_tables.py",
           "--metrics_dir", "outputs/metrics", "--output_dir", "outputs/tables"]
    if args.latex:
        tbl.append("--latex")
    _run(tbl)
    print("post-LLM pipeline complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

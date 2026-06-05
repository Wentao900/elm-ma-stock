"""
scripts/20_run_csi300_llm_pipeline.py

Full CSI300 LLM event pipeline (resumable at each phase):

    fetch → LLM structure → calibrate → embeddings → memory → lag → multi-agent

Usage:
    python scripts/20_run_csi300_llm_pipeline.py --phase all
    python scripts/20_run_csi300_llm_pipeline.py --phase fetch
    python scripts/20_run_csi300_llm_pipeline.py --phase llm --workers 12 --batch-size 2000
    python scripts/20_run_csi300_llm_pipeline.py --phase calibrate,memory --horizon 5
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NEWS_CFG = "configs/news_csi300.yaml"
LLM_CFG_DEFAULT = "configs/llm_csi300.yaml"
LLM_CFG_FAST = "configs/llm_csi300_fast.yaml"
DATA_CFG = "configs/data_csi300.yaml"
AGENT_CFG = "configs/agent_csi300.yaml"
EMB_CFG = "configs/embedding_csi300.yaml"
LAG_CFG = "configs/lag_csi300.yaml"

NEWS_RAW = ROOT / "data/raw/news_csi300/news_raw.parquet"
EVENT_OUT = ROOT / "data/processed/csi300/event_table_llm.parquet"
EVENT_RAW = ROOT / "data/processed/csi300/event_table_llm_raw.parquet"
LLM_CACHE = ROOT / "data/cache/csi300/llm_event_structured.jsonl"


def _run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        raise SystemExit(rc)


def _phase_fetch(args: argparse.Namespace) -> None:
    cmd = [sys.executable, "scripts/00f_fetch_csi300_news.py", "--config", NEWS_CFG]
    if args.max_symbols:
        cmd.extend(["--max_symbols", str(args.max_symbols)])
    _run(cmd)


def _phase_llm(args: argparse.Namespace) -> None:
    if not NEWS_RAW.exists():
        print(f"ERROR: missing {NEWS_RAW} — run --phase fetch first", file=sys.stderr)
        raise SystemExit(2)
    EVENT_OUT.parent.mkdir(parents=True, exist_ok=True)
    llm_cfg = LLM_CFG_FAST if getattr(args, "fast", False) else getattr(
        args, "llm_config", None) or LLM_CFG_DEFAULT
    cmd = [
        sys.executable, "scripts/01_llm_structure_events.py",
        "--input", str(NEWS_RAW),
        "--output", str(EVENT_OUT),
        "--config", llm_cfg,
        "--cache", str(LLM_CACHE),
        "--resume",
        "--hybrid-rules",
    ]
    workers = args.workers if args.workers is not None else 12
    cmd.extend(["--workers", str(workers)])
    if args.batch_size:
        cmd.extend(["--batch-size", str(args.batch_size)])
    if args.max_rows:
        cmd.extend(["--max_rows", str(args.max_rows)])
    _run(cmd)


def _phase_calibrate(_args: argparse.Namespace) -> None:
    if not EVENT_OUT.exists():
        print(f"ERROR: missing {EVENT_OUT}", file=sys.stderr)
        raise SystemExit(2)
    _run([
        sys.executable, "scripts/01b_calibrate_events.py",
        "--input", str(EVENT_OUT),
        "--output", str(EVENT_OUT),
        "--backup", str(EVENT_RAW),
        "--news", str(NEWS_RAW),
    ])


def _phase_embed(_args: argparse.Namespace) -> None:
    _run([sys.executable, "scripts/09_build_embeddings.py", "--config", EMB_CFG])


def _phase_memory(_args: argparse.Namespace) -> None:
    _run([
        sys.executable, "scripts/03_build_memory_bank.py",
        "--config", AGENT_CFG, "--data_config", DATA_CFG,
    ])


def _phase_lag(_args: argparse.Namespace) -> None:
    _run([sys.executable, "scripts/10_train_lag_classifier.py", "--config", LAG_CFG])


def _phase_multi(args: argparse.Namespace) -> None:
    _run([
        sys.executable, "scripts/05_run_multi_agent.py",
        "--config", AGENT_CFG, "--data_config", DATA_CFG,
        "--horizon", str(args.horizon),
    ])


PHASES = {
    "fetch": _phase_fetch,
    "llm": _phase_llm,
    "calibrate": _phase_calibrate,
    "embed": _phase_embed,
    "memory": _phase_memory,
    "lag": _phase_lag,
    "multi": _phase_multi,
}

ALL_PHASES = ["fetch", "llm", "calibrate", "embed", "memory", "lag", "multi"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    help="comma-separated phase names or 'all'")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--config", dest="llm_config", default=None,
                    help="LLM yaml (default llm_csi300.yaml)")
    ap.add_argument("--fast", action="store_true",
                    help="use llm_csi300_fast.yaml (deepseek-chat, 12 workers)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=2000,
                    help="LLM batch size for checkpointing")
    ap.add_argument("--max-rows", type=int, default=None, help="LLM row cap (debug)")
    ap.add_argument("--max-symbols", type=int, default=None, help="fetch cap (debug)")
    args = ap.parse_args()

    if args.phase == "all":
        selected = ALL_PHASES
    else:
        selected = [p.strip() for p in args.phase.split(",") if p.strip()]
        bad = [p for p in selected if p not in PHASES]
        if bad:
            print(f"unknown phases: {bad}; valid: {list(PHASES)}", file=sys.stderr)
            return 2

    for name in selected:
        print(f"\n=== phase: {name} ===", flush=True)
        PHASES[name](args)

    print("\nCSI300 LLM pipeline complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

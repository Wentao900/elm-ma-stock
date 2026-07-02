"""Leakage audit for residual-memory overlay prediction artifacts."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, get_logger

log = get_logger("scripts.28_audit_residual_memory_leakage")


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    for col in ["activated", "n_matches"]:
        if col not in df.columns:
            df[col] = False if col == "activated" else 0
    for col in ["min_memory_outcome_available_date", "max_memory_outcome_available_date"]:
        if col not in df.columns:
            df[col] = pd.NaT
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.normalize()
    return df


def audit_prediction(
    df: pd.DataFrame,
    *,
    memory_mode: str = "expanding",
    memory_cutoff: str = "2023-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    checks = []
    failures = []
    matched = df[pd.to_numeric(df["n_matches"], errors="coerce").fillna(0) > 0].copy()
    causal_bad = matched[
        matched["max_memory_outcome_available_date"].notna()
        & (matched["max_memory_outcome_available_date"] >= matched["datetime"])
    ].copy()
    checks.append({
        "check_name": "memory_outcome_before_prediction",
        "status": "pass" if causal_bad.empty else "fail",
        "n_checked": len(matched),
        "n_failed": len(causal_bad),
        "max_violation_days": float(((causal_bad["max_memory_outcome_available_date"] - causal_bad["datetime"]).dt.days.max())) if not causal_bad.empty else 0.0,
        "note": "requires max_memory_outcome_available_date < datetime",
    })
    if not causal_bad.empty:
        tmp = causal_bad.copy()
        tmp["failure_check"] = "memory_outcome_before_prediction"
        failures.append(tmp)

    if memory_mode == "frozen":
        cutoff = pd.Timestamp(memory_cutoff).normalize()
        frozen_bad = matched[
            matched["max_memory_outcome_available_date"].notna()
            & (matched["max_memory_outcome_available_date"] > cutoff)
        ].copy()
        checks.append({
            "check_name": "memory_outcome_before_cutoff",
            "status": "pass" if frozen_bad.empty else "fail",
            "n_checked": len(matched),
            "n_failed": len(frozen_bad),
            "max_violation_days": float(((frozen_bad["max_memory_outcome_available_date"] - cutoff).dt.days.max())) if not frozen_bad.empty else 0.0,
            "note": f"frozen mode requires max outcome <= {cutoff.date()}",
        })
        if not frozen_bad.empty:
            tmp = frozen_bad.copy()
            tmp["failure_check"] = "memory_outcome_before_cutoff"
            failures.append(tmp)

    active = df[df["activated"].eq(True)].copy() if "activated" in df.columns else pd.DataFrame()
    active_without_memory = active[pd.to_numeric(active.get("n_matches", 0), errors="coerce").fillna(0) <= 0].copy()
    checks.append({
        "check_name": "activated_rows_have_memory_matches",
        "status": "pass" if active_without_memory.empty else "fail",
        "n_checked": len(active),
        "n_failed": len(active_without_memory),
        "max_violation_days": 0.0,
        "note": "activated overlays should have at least one historical memory match",
    })
    if not active_without_memory.empty:
        tmp = active_without_memory.copy()
        tmp["failure_check"] = "activated_rows_have_memory_matches"
        failures.append(tmp)

    failure_df = pd.concat(failures, ignore_index=True) if failures else pd.DataFrame(columns=list(df.columns) + ["failure_check"])
    return pd.DataFrame(checks), failure_df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--prediction", default=None)
    ap.add_argument("--memory-mode", choices=["expanding", "frozen"], default="expanding")
    ap.add_argument("--memory-cutoff", default="2023-12-31")
    ap.add_argument("--allow-fail", action="store_true")
    args = ap.parse_args()

    tag = f"_{args.tag}" if args.tag else ""
    path = Path(args.prediction) if args.prediction else Path(f"outputs/predictions/csi300/residual_memory_rank_reliable_h{args.horizon}{tag}.parquet")
    df = _load(path)
    summary, failures = audit_prediction(df, memory_mode=args.memory_mode, memory_cutoff=args.memory_cutoff)
    out_dir = Path("outputs/metrics")
    p1 = out_dir / f"residual_memory_leakage_audit_h{args.horizon}{tag}.csv"
    p2 = out_dir / f"residual_memory_leakage_failures_h{args.horizon}{tag}.csv"
    ensure_dir(p1)
    summary.to_csv(p1, index=False)
    failures.to_csv(p2, index=False)
    log.info("wrote %s and %s", p1, p2)
    failed = summary[summary["status"] != "pass"]
    return 0 if failed.empty or args.allow_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())

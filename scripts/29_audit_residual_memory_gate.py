"""Audit residual-memory reliable-gate consistency and activation composition."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import importlib.util
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, get_logger

ROOT = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("_residual_overlay", ROOT / "23_run_residual_memory_overlay.py")
_RES = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RES)  # type: ignore[union-attr]

log = get_logger("scripts.29_audit_residual_memory_gate")

EXCLUDED_EVENT_TYPES = {"risk_event", "other", "unknown"}
EXCLUDED_HORIZONS = {"long_10d_plus", "unknown"}


def _load_prediction(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    for col in ["event_type", "impact_horizon"]:
        if col not in df.columns:
            df[col] = "unknown"
        df[col] = df[col].fillna("unknown").astype(str)
    for col in ["activated", "high_quality", "residual_significant"]:
        if col not in df.columns:
            df[col] = False
        df[col] = df[col].eq(True)
    for col in ["memory_confidence", "residual_tstat"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def audit_gate(df: pd.DataFrame, *, allow_inconsistency: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    expected = _RES.reliable_activation_rule(df)
    actual = df["activated"].eq(True)
    mismatches = df.loc[expected.ne(actual)].copy()
    excluded_active = df.loc[
        actual & (df["event_type"].isin(EXCLUDED_EVENT_TYPES) | df["impact_horizon"].isin(EXCLUDED_HORIZONS))
    ].copy()
    summary = pd.DataFrame([
        {"check_name": "activation_rule_match", "status": "pass" if mismatches.empty else "fail", "n_checked": len(df), "n_failed": len(mismatches)},
        {"check_name": "excluded_semantics_not_activated", "status": "pass" if excluded_active.empty else "fail", "n_checked": int(actual.sum()), "n_failed": len(excluded_active)},
    ])
    if not allow_inconsistency and (not mismatches.empty or not excluded_active.empty):
        log.error("gate consistency failed: mismatches=%d excluded_active=%d", len(mismatches), len(excluded_active))
    breakdowns = []
    work = df.copy()
    work["year"] = work["datetime"].dt.year
    for dim in ["event_type", "impact_horizon", "year"]:
        g = work.groupby(dim, dropna=False)
        part = g.agg(
            n=("instrument", "size"),
            activated_n=("activated", "sum"),
            mean_confidence=("memory_confidence", "mean"),
            mean_abs_tstat=("residual_tstat", lambda s: float(pd.to_numeric(s, errors="coerce").abs().mean())),
        ).reset_index().rename(columns={dim: "bucket_value"})
        part.insert(0, "dimension", dim)
        part["activation_rate"] = part["activated_n"] / part["n"].where(part["n"] != 0, pd.NA)
        breakdowns.append(part)
    return summary, pd.concat(breakdowns, ignore_index=True) if breakdowns else pd.DataFrame()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--prediction", default=None)
    ap.add_argument("--allow-inconsistency", action="store_true")
    args = ap.parse_args()

    tag = f"_{args.tag}" if args.tag else ""
    pred_path = Path(args.prediction) if args.prediction else Path(f"outputs/predictions/csi300/residual_memory_rank_reliable_h{args.horizon}{tag}.parquet")
    df = _load_prediction(pred_path)
    summary, breakdown = audit_gate(df, allow_inconsistency=args.allow_inconsistency)
    out_dir = Path("outputs/metrics")
    p1 = out_dir / f"residual_memory_gate_consistency_h{args.horizon}{tag}.csv"
    p2 = out_dir / f"residual_memory_activation_breakdown_h{args.horizon}{tag}.csv"
    ensure_dir(p1)
    summary.to_csv(p1, index=False)
    breakdown.to_csv(p2, index=False)
    log.info("wrote %s and %s", p1, p2)
    failed = summary[summary["status"] != "pass"]
    return 0 if failed.empty or args.allow_inconsistency else 1


if __name__ == "__main__":
    raise SystemExit(main())

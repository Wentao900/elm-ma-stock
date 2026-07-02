"""
scripts/30_summarize_method_boundaries.py

Summarize where the reliable Event-Lag Memory rank overlay is supported.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, get_logger

log = get_logger("scripts.30_summarize_method_boundaries")


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        log.warning("missing input: %s", path)
        return pd.DataFrame()
    return pd.read_csv(path)


def _merge_qlib_reliable(metrics_dir: Path) -> pd.DataFrame:
    rank = _read_csv(metrics_dir / "time_series_rank_ic_newey_west_h5_rank_reliable_2021_2024.csv")
    alpha = _read_csv(metrics_dir / "time_series_alpha_newey_west_h5_rank_reliable_2021_2024.csv")
    if rank.empty or alpha.empty:
        return pd.DataFrame()

    rank = rank.rename(columns={
        "mean_daily_rank_ic_improvement": "rank_ic_improvement",
        "newey_west_t": "rank_ic_nw_t",
        "p_value": "rank_ic_p_value",
        "win_rate": "rank_ic_win_rate",
    })
    alpha = alpha.rename(columns={
        "mean_daily_ls_alpha_improvement": "ls_alpha_improvement",
        "newey_west_t": "ls_alpha_nw_t",
        "p_value": "ls_alpha_p_value",
        "win_rate": "ls_alpha_win_rate",
    })
    out = rank[[
        "horizon", "bucket", "n", "n_days", "rank_ic_improvement",
        "rank_ic_nw_t", "rank_ic_p_value", "rank_ic_win_rate",
    ]].merge(
        alpha[[
            "horizon", "bucket", "ls_alpha_improvement", "ls_alpha_nw_t",
            "ls_alpha_p_value", "ls_alpha_win_rate",
        ]],
        on=["horizon", "bucket"],
        how="outer",
    )
    out.insert(0, "experiment", "reliable_qlib_alpha158")
    out.insert(1, "backbone", "qlib_alpha158")
    out.insert(3, "overlay", "reliable_rank_overlay")
    return out


def _lightgbm_reliable(metrics_dir: Path) -> pd.DataFrame:
    df = _read_csv(metrics_dir / "horizon_reliable_lightgbm_summary.csv")
    if df.empty:
        return pd.DataFrame()
    out = df.copy()
    out["backbone"] = "lightgbm"
    out["overlay"] = "reliable_rank_overlay"
    cols = [
        "experiment", "backbone", "horizon", "overlay", "bucket", "n", "n_days",
        "rank_ic_improvement", "rank_ic_nw_t", "rank_ic_p_value", "rank_ic_win_rate",
        "ls_alpha_improvement", "ls_alpha_nw_t", "ls_alpha_p_value", "ls_alpha_win_rate",
    ]
    return out[[c for c in cols if c in out.columns]].copy()


def _evidence_status(row: pd.Series) -> str:
    rank = row.get("rank_ic_improvement")
    rank_p = row.get("rank_ic_p_value")
    alpha = row.get("ls_alpha_improvement")
    alpha_p = row.get("ls_alpha_p_value")

    rank_sig_pos = pd.notna(rank) and pd.notna(rank_p) and rank > 0 and rank_p < 0.05
    alpha_sig_pos = pd.notna(alpha) and pd.notna(alpha_p) and alpha > 0 and alpha_p < 0.05
    rank_weak_neg = pd.notna(rank) and pd.notna(rank_p) and rank < 0 and rank_p < 0.10
    alpha_weak_neg = pd.notna(alpha) and pd.notna(alpha_p) and alpha < 0 and alpha_p < 0.10

    if rank_sig_pos and alpha_sig_pos:
        return "rank_and_alpha_supported"
    if rank_sig_pos:
        return "rank_supported_alpha_inconclusive"
    if rank_weak_neg or alpha_weak_neg:
        return "negative_or_harmful"
    return "not_supported"


def _interpretation(row: pd.Series) -> str:
    backbone = row.get("backbone")
    status = row.get("evidence_status")
    bucket = row.get("bucket")
    horizon = row.get("horizon")
    if backbone == "qlib_alpha158" and status == "rank_and_alpha_supported":
        return "supported in qlib h5 residual ranking space"
    if backbone == "qlib_alpha158" and status == "rank_supported_alpha_inconclusive":
        return "rank benefit only; alpha not significant"
    if backbone == "lightgbm" and status == "negative_or_harmful":
        return "boundary case: reliable overlay does not transfer"
    if backbone == "lightgbm":
        return f"no reliable positive transfer for lightgbm h{horizon} {bucket}"
    return "not enough evidence for a positive claim"


def build_summary(metrics_dir: Path) -> pd.DataFrame:
    frames = [_merge_qlib_reliable(metrics_dir), _lightgbm_reliable(metrics_dir)]
    out = pd.concat([f for f in frames if not f.empty], ignore_index=True) if any(not f.empty for f in frames) else pd.DataFrame()
    if out.empty:
        return out
    out["evidence_status"] = out.apply(_evidence_status, axis=1)
    out["interpretation"] = out.apply(_interpretation, axis=1)
    cols = [
        "experiment", "backbone", "horizon", "overlay", "bucket", "n", "n_days",
        "rank_ic_improvement", "rank_ic_nw_t", "rank_ic_p_value",
        "ls_alpha_improvement", "ls_alpha_nw_t", "ls_alpha_p_value",
        "evidence_status", "interpretation",
    ]
    return out[[c for c in cols if c in out.columns]].sort_values(["backbone", "horizon", "bucket"]).reset_index(drop=True)


def build_availability(pred_dir: Path, metrics_dir: Path) -> pd.DataFrame:
    rows = []
    qlib_patterns = {
        3: ["**/qlib_alpha158_h3*.parquet"],
        5: ["**/qlib_alpha158_h5*.parquet"],
        10: ["**/qlib_alpha158_h10*.parquet"],
    }
    for horizon, patterns in qlib_patterns.items():
        matches = []
        for pattern in patterns:
            matches.extend(pred_dir.glob(pattern))
        rows.append({
            "backbone": "qlib_alpha158",
            "horizon": horizon,
            "prediction_available": bool(matches),
            "metric_available": (metrics_dir / f"time_series_rank_ic_newey_west_h{horizon}_rank_reliable_2021_2024.csv").exists(),
            "status": "tested" if horizon == 5 and matches else "future_work",
            "note": "h5 predictions exist" if matches else "no qlib multi-horizon prediction file found in repo",
        })
    for horizon in (3, 5, 10):
        pred_path = pred_dir / "csi300" / "baselines" / f"lightgbm_h{horizon}_ensemble.parquet"
        metric_path = metrics_dir / f"time_series_rank_ic_newey_west_h{horizon}_reliable_lightgbm_h{horizon}.csv"
        rows.append({
            "backbone": "lightgbm",
            "horizon": horizon,
            "prediction_available": pred_path.exists(),
            "metric_available": metric_path.exists(),
            "status": "tested" if pred_path.exists() and metric_path.exists() else "missing",
            "note": "reliable overlay test exists" if metric_path.exists() else "no reliable overlay metric found",
        })
    return pd.DataFrame(rows)


def main() -> int:
    metrics_dir = Path("outputs/metrics")
    pred_dir = Path("outputs/predictions")

    summary = build_summary(metrics_dir)
    availability = build_availability(pred_dir, metrics_dir)

    summary_path = metrics_dir / "method_boundary_summary.csv"
    availability_path = metrics_dir / "method_boundary_availability.csv"
    ensure_dir(summary_path)
    summary.to_csv(summary_path, index=False)
    availability.to_csv(availability_path, index=False)
    log.info("wrote %s (%d rows)", summary_path, len(summary))
    log.info("wrote %s (%d rows)", availability_path, len(availability))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

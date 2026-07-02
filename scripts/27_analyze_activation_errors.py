"""
scripts/27_analyze_activation_errors.py

Activation error analysis for ranking-oriented residual Event-Lag Memory.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import ensure_dir, get_logger, load_yaml

ROOT = Path(__file__).resolve().parent
_OV_SPEC = importlib.util.spec_from_file_location("_qlib_memory_overlay", ROOT / "22_run_qlib_memory_overlay.py")
_OV = importlib.util.module_from_spec(_OV_SPEC)
_OV_SPEC.loader.exec_module(_OV)  # type: ignore[union-attr]

log = get_logger("scripts.27_analyze_activation_errors")


def _normalise_pred(path: Path, horizon: int) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    tgt = f"target_ret_{horizon}d"
    if "target" not in df.columns:
        df = df.rename(columns={tgt: "target"})
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df["y_pred"] = pd.to_numeric(df["y_pred"], errors="coerce")
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=["target", "y_pred"]).drop_duplicates(["datetime", "instrument"], keep="last")


def _safe_qcut(s: pd.Series, q: int, prefix: str) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    if vals.nunique(dropna=True) < 2:
        return pd.Series(f"{prefix}_all", index=s.index)
    try:
        bins = pd.qcut(vals.rank(method="first"), q=min(q, vals.nunique()), labels=False, duplicates="drop")
        return prefix + "_q" + bins.astype("Int64").astype(str)
    except ValueError:
        return pd.Series(f"{prefix}_all", index=s.index)


def _build_query_metadata(qlib: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    data_cfg = load_yaml(args.data_config)
    agent_cfg = load_yaml(args.agent_config)
    events = _OV._prepare_events(Path(agent_cfg["paths"]["event_table"]), qlib["datetime"])
    price_features = pd.read_parquet(data_cfg["paths"]["price_features"])
    _, query = _OV._build_overlay_panel_and_query(
        qlib,
        events,
        event_window_days=int(data_cfg.get("event_window_days", 7)),
        high_conf_threshold=args.high_conf_threshold,
        directional_threshold=args.directional_threshold,
        abnormal_z=args.abnormal_z,
        directional_only=False,
        price_features=price_features,
    )
    meta_cols = ["news_id", "event_type", "impact_direction", "impact_horizon", "event_quality"]
    meta = events[[c for c in meta_cols if c in events.columns]].drop_duplicates("news_id", keep="last")
    out = query.merge(meta, on="news_id", how="left")
    return out.rename(columns={"event_quality": "matched_event_quality"})


def _activation_frame(qlib: pd.DataFrame, overlay: pd.DataFrame, query_meta: pd.DataFrame) -> pd.DataFrame:
    q = qlib[["datetime", "instrument", "target", "y_pred"]].rename(columns={"y_pred": "qlib_pred_raw"})
    keep = [
        "datetime", "instrument", "y_pred", "memory_residual", "memory_confidence", "mean_similarity",
        "n_matches", "residual_tstat", "residual_effective_n", "residual_significant", "activated",
    ]
    df = overlay[keep].merge(q, on=["datetime", "instrument"], how="inner")
    df = df.merge(query_meta, on=["datetime", "instrument"], how="left")
    df = df[df["activated"].eq(True)].copy()
    df["year"] = df["datetime"].dt.year
    df["target_residual"] = df["target"] - df["qlib_pred_raw"]
    df["residual_direction_hit"] = np.sign(df["memory_residual"]) == np.sign(df["target_residual"])
    df["target_direction_hit"] = np.sign(df["y_pred"]) == np.sign(df["target"])
    df["abs_target_residual"] = df["target_residual"].abs()
    df["abs_memory_residual"] = df["memory_residual"].abs()

    df["qlib_rank_pct"] = df.groupby("datetime")["qlib_pred_raw"].rank(pct=True)
    df["overlay_rank_pct"] = df.groupby("datetime")["y_pred"].rank(pct=True)
    df["target_rank_pct"] = df.groupby("datetime")["target"].rank(pct=True)
    df["rank_move"] = df["overlay_rank_pct"] - df["qlib_rank_pct"]
    df["rank_move_helped"] = np.sign(df["rank_move"]) == np.sign(df["target_rank_pct"] - 0.5)

    df["tstat_bin"] = _safe_qcut(df["residual_tstat"].abs(), 5, "abs_tstat")
    df["similarity_bin"] = _safe_qcut(df["mean_similarity"], 5, "sim")
    df["confidence_bin"] = _safe_qcut(df["memory_confidence"], 5, "conf")
    df["event_type"] = df["event_type"].fillna("unknown").astype(str)
    df["impact_direction"] = df["impact_direction"].fillna("unknown").astype(str)
    df["impact_horizon"] = df["impact_horizon"].fillna("unknown").astype(str)
    return df


def _group_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    out = df.groupby(group_cols, dropna=False).agg(
        activated_n=("activated", "size"),
        residual_direction_hit_rate=("residual_direction_hit", "mean"),
        rank_move_help_rate=("rank_move_helped", "mean"),
        target_direction_hit_rate=("target_direction_hit", "mean"),
        mean_target_residual=("target_residual", "mean"),
        mean_memory_residual=("memory_residual", "mean"),
        mean_abs_target_residual=("abs_target_residual", "mean"),
        mean_abs_memory_residual=("abs_memory_residual", "mean"),
        mean_tstat=("residual_tstat", "mean"),
        mean_similarity=("mean_similarity", "mean"),
        mean_confidence=("memory_confidence", "mean"),
    ).reset_index()
    return out.sort_values(["activated_n", "rank_move_help_rate"], ascending=[False, False])


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path)
    df.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(df))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--data-config", default="configs/data_csi300.yaml")
    ap.add_argument("--agent-config", default="configs/agent_csi300.yaml")
    ap.add_argument("--qlib-prediction", default="outputs/predictions/csi300/multiyear/qlib_alpha158_h5_s1_2021_2024.parquet")
    ap.add_argument("--overlay-prediction", default="outputs/predictions/csi300/residual_memory_rank_overlay_h5_rank_overlay_2021_2024.parquet")
    ap.add_argument("--high-conf-threshold", type=float, default=0.42)
    ap.add_argument("--directional-threshold", type=float, default=0.12)
    ap.add_argument("--abnormal-z", type=float, default=1.5)
    ap.add_argument("--output-tag", default="rank_overlay_2021_2024")
    args = ap.parse_args()

    qlib = _normalise_pred(Path(args.qlib_prediction), args.horizon)
    overlay = _normalise_pred(Path(args.overlay_prediction), args.horizon)
    query_meta = _build_query_metadata(qlib, args)
    activated = _activation_frame(qlib, overlay, query_meta)

    suffix = f"h{args.horizon}_{args.output_tag}"
    out_dir = Path("outputs/metrics")
    _write_csv(activated, out_dir / f"activation_error_samples_{suffix}.csv")
    _write_csv(_group_summary(activated, ["year"]), out_dir / f"activation_error_by_year_{suffix}.csv")
    _write_csv(_group_summary(activated, ["event_type"]), out_dir / f"activation_error_by_event_type_{suffix}.csv")
    _write_csv(_group_summary(activated, ["impact_direction"]), out_dir / f"activation_error_by_direction_{suffix}.csv")
    _write_csv(_group_summary(activated, ["impact_horizon"]), out_dir / f"activation_error_by_horizon_{suffix}.csv")
    _write_csv(_group_summary(activated, ["year", "event_type"]), out_dir / f"activation_error_by_year_event_type_{suffix}.csv")
    _write_csv(_group_summary(activated, ["tstat_bin"]), out_dir / f"activation_error_by_tstat_{suffix}.csv")
    _write_csv(_group_summary(activated, ["similarity_bin"]), out_dir / f"activation_error_by_similarity_{suffix}.csv")
    _write_csv(_group_summary(activated, ["confidence_bin"]), out_dir / f"activation_error_by_confidence_{suffix}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

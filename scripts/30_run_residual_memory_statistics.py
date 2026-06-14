"""Robust statistics for residual-memory variants versus Qlib backbone."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.decile_metrics import long_short_decile_returns
from src.eval.statistical_tests import benjamini_hochberg, infer_daily_delta
from src.utils import ensure_dir, get_logger, load_yaml

ROOT = Path(__file__).resolve().parent
_OV_SPEC = importlib.util.spec_from_file_location("_qlib_memory_overlay", ROOT / "22_run_qlib_memory_overlay.py")
_OV = importlib.util.module_from_spec(_OV_SPEC)
_OV_SPEC.loader.exec_module(_OV)  # type: ignore[union-attr]

log = get_logger("scripts.30_run_residual_memory_statistics")

BUCKETS = ["all", "high_confidence", "directional", "high_quality", "low_quality_event", "non_event"]
DEFAULT_MODELS = [
    "residual_memory_rank_reliable",
    "residual_memory_rank_no_gate",
    "residual_memory_rank_stat_gate_only",
    "residual_memory_rank_semantic_gate_only",
    "residual_memory_event_type_mean",
    "residual_memory_random_embedding",
    "residual_memory_significant",
]


def _load_pred(path: Path, horizon: int) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    tgt = f"target_ret_{horizon}d"
    if "target" not in df.columns and tgt in df.columns:
        df = df.rename(columns={tgt: "target"})
    return df[["datetime", "instrument", "target", "y_pred"]].replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates(["datetime", "instrument"], keep="last")


def _bucket_panel(base: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    data_cfg = load_yaml(args.data_config)
    agent_cfg = load_yaml(args.agent_config)
    price_features = pd.read_parquet(data_cfg["paths"]["price_features"])
    events = _OV._prepare_events(Path(agent_cfg["paths"]["event_table"]), base["datetime"])
    panel, _ = _OV._build_overlay_panel_and_query(
        base,
        events,
        event_window_days=int(data_cfg.get("event_window_days", 7)),
        high_conf_threshold=args.min_quality,
        directional_threshold=args.directional_threshold,
        abnormal_z=args.abnormal_z,
        directional_only=False,
        price_features=price_features,
    )
    return panel


def _align(base: pd.DataFrame, model: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    b = base.merge(keys, on=["datetime", "instrument"], how="inner").rename(columns={"y_pred": "base_pred"})
    m = model.merge(keys, on=["datetime", "instrument"], how="inner").rename(columns={"y_pred": "model_pred"})
    return b[["datetime", "instrument", "target", "base_pred"]].merge(
        m[["datetime", "instrument", "model_pred"]], on=["datetime", "instrument"], how="inner"
    )


def _daily_corr_delta(aligned: pd.DataFrame, method: str) -> pd.Series:
    rows = []
    for dt, g in aligned.groupby("datetime"):
        if len(g) < 3:
            continue
        base = g["target"].corr(g["base_pred"], method=method)
        model = g["target"].corr(g["model_pred"], method=method)
        if pd.notna(base) and pd.notna(model):
            rows.append((dt, float(model - base)))
    return pd.Series({dt: val for dt, val in rows}) if rows else pd.Series(dtype=float)


def _daily_alpha_delta(aligned: pd.DataFrame, cost_bps: float) -> pd.Series:
    base = aligned.rename(columns={"base_pred": "y_pred"})[["datetime", "instrument", "target", "y_pred"]]
    model = aligned.rename(columns={"model_pred": "y_pred"})[["datetime", "instrument", "target", "y_pred"]]
    b = long_short_decile_returns(base, target_col="target", pred_col="y_pred", transaction_cost_bps=cost_bps)
    m = long_short_decile_returns(model, target_col="target", pred_col="y_pred", transaction_cost_bps=cost_bps)
    return (m - b).dropna()


def _rows_for_model(model_name: str, model: pd.DataFrame, base: pd.DataFrame, bucket_panel: pd.DataFrame, args: argparse.Namespace) -> list[dict[str, object]]:
    rows = []
    lag = args.newey_west_lag if args.newey_west_lag is not None else max(args.horizon - 1, 0)
    block_size = args.block_size if args.block_size is not None else args.horizon + 5
    for bucket in BUCKETS:
        keys = bucket_panel.loc[bucket_panel[bucket], ["datetime", "instrument"]]
        aligned = _align(base, model, keys)
        if args.start_date:
            aligned = aligned[aligned["datetime"] >= pd.Timestamp(args.start_date)]
        if args.end_date:
            aligned = aligned[aligned["datetime"] <= pd.Timestamp(args.end_date)]
        series_map = {
            "delta_rankic": _daily_corr_delta(aligned, "spearman"),
            "delta_ic": _daily_corr_delta(aligned, "pearson"),
            "delta_alpha": _daily_alpha_delta(aligned, args.transaction_cost_bps),
        }
        for metric, series in series_map.items():
            inf = infer_daily_delta(
                series,
                nw_lag=lag,
                block_size=block_size,
                num_bootstrap=args.bootstrap_samples,
                num_permutations=args.permutations,
                seed=args.seed,
            )
            rows.append({
                "experiment_id": model_name,
                "horizon": args.horizon,
                "bucket": bucket,
                "metric": metric,
                "mean": inf.mean,
                "nw_t": inf.nw_t,
                "nw_p": inf.nw_p,
                "nw_se": inf.nw_se,
                "bootstrap_ci_low": inf.bootstrap_ci_low,
                "bootstrap_ci_high": inf.bootstrap_ci_high,
                "sign_p": inf.sign_p,
                "perm_p": inf.perm_p,
                "n_days": inf.n,
                "num_samples": int(len(aligned)),
                "date_start": str(aligned["datetime"].min().date()) if not aligned.empty else "",
                "date_end": str(aligned["datetime"].max().date()) if not aligned.empty else "",
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--data-config", default="configs/data_csi300.yaml")
    ap.add_argument("--agent-config", default="configs/agent_csi300.yaml")
    ap.add_argument("--qlib-prediction", default="outputs/predictions/csi300/baselines/qlib_alpha158_h5_s1.parquet")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--min-quality", type=float, default=0.42)
    ap.add_argument("--directional-threshold", type=float, default=0.12)
    ap.add_argument("--abnormal-z", type=float, default=1.5)
    ap.add_argument("--transaction-cost-bps", type=float, default=10.0)
    ap.add_argument("--newey-west-lag", type=int, default=None)
    ap.add_argument("--block-size", type=int, default=None)
    ap.add_argument("--bootstrap-samples", type=int, default=500)
    ap.add_argument("--permutations", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--output-name", default=None)
    args = ap.parse_args()

    tag = f"_{args.tag}" if args.tag else ""
    base = _load_pred(Path(args.qlib_prediction), args.horizon)
    bucket_panel = _bucket_panel(base, args)
    rows = []
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        path = Path(f"outputs/predictions/csi300/{name}_h{args.horizon}{tag}.parquet")
        if not path.exists():
            log.warning("skip missing model prediction: %s", path)
            continue
        rows.extend(_rows_for_model(name, _load_pred(path, args.horizon), base, bucket_panel, args))
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p"] = benjamini_hochberg(out["nw_p"].to_numpy())
    out_name = args.output_name or (f"residual_memory_statistics_h{args.horizon}{tag}.csv" if not args.start_date else f"residual_memory_2024_heldout_statistics_h{args.horizon}{tag}.csv")
    out_path = Path("outputs/metrics") / out_name
    ensure_dir(out_path)
    out.to_csv(out_path, index=False)
    log.info("wrote %s (%d rows)", out_path, len(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

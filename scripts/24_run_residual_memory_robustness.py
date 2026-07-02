"""
scripts/24_run_residual_memory_robustness.py

Robustness and paired-alpha significance checks for statistically significant
orthogonal Event-Lag Memory against a Qlib/Alpha158 backbone.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.eval.decile_metrics import long_short_decile_returns
from src.utils import ensure_dir, get_logger, load_yaml

ROOT = Path(__file__).resolve().parent
_SUP_SPEC = importlib.util.spec_from_file_location("_event_alpha_supplement", ROOT / "21_run_event_alpha_supplement.py")
_SUP = importlib.util.module_from_spec(_SUP_SPEC)
_SUP_SPEC.loader.exec_module(_SUP)  # type: ignore[union-attr]
_OV_SPEC = importlib.util.spec_from_file_location("_qlib_memory_overlay", ROOT / "22_run_qlib_memory_overlay.py")
_OV = importlib.util.module_from_spec(_OV_SPEC)
_OV_SPEC.loader.exec_module(_OV)  # type: ignore[union-attr]

log = get_logger("scripts.24_run_residual_memory_robustness")


BUCKETS = ["all", "event_available", "high_confidence", "directional", "abnormal", "high_quality", "low_quality_event", "non_event"]
ROBUSTNESS_BUCKETS = ["all", "high_confidence", "abnormal", "high_quality", "low_quality_event", "non_event"]


def _normalise_pred(path: Path, horizon: int) -> pd.DataFrame | None:
    if not path.exists():
        log.warning("missing prediction: %s", path)
        return None
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    tgt = f"target_ret_{horizon}d"
    if "target" not in df.columns:
        if tgt not in df.columns:
            raise ValueError(f"{path} lacks target/{tgt}")
        df = df.rename(columns={tgt: "target"})
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df["y_pred"] = pd.to_numeric(df["y_pred"], errors="coerce")
    keep = ["datetime", "instrument", "target", "y_pred"]
    for col in ["qlib_pred", "memory_residual", "residual_tstat", "residual_effective_n", "residual_significant", "activated"]:
        if col in df.columns:
            keep.append(col)
    return df[keep].replace([np.inf, -np.inf], np.nan).dropna(subset=["target", "y_pred"]).drop_duplicates(["datetime", "instrument"], keep="last")


def _prediction_paths(horizon: int, qlib_template: str, residual_template: str) -> tuple[Path, Path]:
    return Path(qlib_template.format(h=horizon)), Path(residual_template.format(h=horizon))


def _load_pair(horizon: int, qlib_template: str, residual_template: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    qlib_path, residual_path = _prediction_paths(horizon, qlib_template, residual_template)
    qlib = _normalise_pred(qlib_path, horizon)
    residual = _normalise_pred(residual_path, horizon)
    if qlib is None or residual is None:
        return None
    return qlib, residual


def _bucket_panel_for(base: pd.DataFrame, events: pd.DataFrame, backtest_cfg: dict, args: argparse.Namespace, horizon: int) -> pd.DataFrame:
    data_cfg = load_yaml(args.data_config)
    window_days = args.event_window_days or int(data_cfg.get("event_window_days", 7))
    price_features = pd.read_parquet(data_cfg["paths"]["price_features"])
    prepared_events = _OV._prepare_events(Path(load_yaml(args.agent_config)["paths"]["event_table"]), base["datetime"])
    bucket_panel, _ = _OV._build_overlay_panel_and_query(
        base,
        prepared_events,
        event_window_days=window_days,
        high_conf_threshold=args.high_conf_threshold,
        directional_threshold=args.directional_threshold,
        abnormal_z=args.abnormal_z,
        directional_only=False,
        price_features=price_features,
    )
    return bucket_panel


def _align_pair(qlib: pd.DataFrame, residual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = qlib[["datetime", "instrument"]].merge(residual[["datetime", "instrument"]], on=["datetime", "instrument"], how="inner")
    return (
        qlib.merge(keys, on=["datetime", "instrument"], how="inner"),
        residual.merge(keys, on=["datetime", "instrument"], how="inner"),
    )


def _metric_row(metrics: pd.DataFrame, model: str, bucket: str) -> pd.Series | None:
    row = metrics[(metrics["model"] == model) & (metrics["bucket"] == bucket)]
    if row.empty:
        return None
    return row.iloc[0]


def _delta_rows(qlib: pd.DataFrame, residual: pd.DataFrame, bucket_panel: pd.DataFrame, backtest_cfg: dict, horizon: int, *, year: int | None = None) -> list[dict[str, object]]:
    pred_map = {"qlib_backbone": qlib, "residual_memory_significant": residual}
    rows = []
    for name, df in pred_map.items():
        for bucket in ROBUSTNESS_BUCKETS:
            rows.append(_SUP.evaluate_model_on_bucket(df, bucket_panel, model_name=name, bucket_name=bucket, backtest_cfg=backtest_cfg))
    metrics = pd.DataFrame(rows)
    out = []
    for bucket in ROBUSTNESS_BUCKETS:
        q = _metric_row(metrics, "qlib_backbone", bucket)
        r = _metric_row(metrics, "residual_memory_significant", bucket)
        if q is None or r is None:
            continue
        item: dict[str, object] = {
            "horizon": horizon,
            "bucket": bucket,
            "n": int(r["n"]),
            "n_days": int(r["n_days"]),
            "qlib_ic_cs": q["ic_cs"],
            "significant_ic_cs": r["ic_cs"],
            "delta_ic_cs": r["ic_cs"] - q["ic_cs"],
            "qlib_rank_ic": q["rank_ic"],
            "significant_rank_ic": r["rank_ic"],
            "delta_rank_ic": r["rank_ic"] - q["rank_ic"],
            "qlib_ls_alpha_sharpe": q["ls_alpha_sharpe"],
            "significant_ls_alpha_sharpe": r["ls_alpha_sharpe"],
            "delta_ls_alpha_sharpe": r["ls_alpha_sharpe"] - q["ls_alpha_sharpe"],
        }
        if year is not None:
            item["year"] = year
        out.append(item)
    return out


def build_yearly_table(qlib: pd.DataFrame, residual: pd.DataFrame, events: pd.DataFrame, backtest_cfg: dict, args: argparse.Namespace, horizon: int) -> pd.DataFrame:
    qlib, residual = _align_pair(qlib, residual)
    years = sorted(set(qlib["datetime"].dt.year) & set(residual["datetime"].dt.year))
    rows = []
    for year in years:
        q = qlib[qlib["datetime"].dt.year == year].copy()
        r = residual[residual["datetime"].dt.year == year].copy()
        if q.empty or r.empty:
            continue
        q, r = _align_pair(q, r)
        bucket_panel = _bucket_panel_for(q, events, backtest_cfg, args, horizon)
        rows.extend(_delta_rows(q, r, bucket_panel, backtest_cfg, horizon, year=year))
    if not rows:
        return pd.DataFrame()
    cols = ["year", "horizon", "bucket", "n", "n_days", "qlib_ic_cs", "significant_ic_cs", "delta_ic_cs", "qlib_rank_ic", "significant_rank_ic", "delta_rank_ic", "qlib_ls_alpha_sharpe", "significant_ls_alpha_sharpe", "delta_ls_alpha_sharpe"]
    return pd.DataFrame(rows)[cols]


def build_horizon_table(events: pd.DataFrame, backtest_cfg: dict, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for horizon in args.horizons:
        pair = _load_pair(horizon, args.qlib_prediction_template, args.residual_prediction_template)
        if pair is None:
            log.warning("skip horizon %d robustness; missing qlib/residual prediction", horizon)
            continue
        qlib, residual = _align_pair(*pair)
        bucket_panel = _bucket_panel_for(qlib, events, backtest_cfg, args, horizon)
        rows.extend(_delta_rows(qlib, residual, bucket_panel, backtest_cfg, horizon))
    return pd.DataFrame(rows)


def _paired_ls_stats(qlib_sub: pd.DataFrame, residual_sub: pd.DataFrame, bucket_panel: pd.DataFrame, bucket: str, backtest_cfg: dict) -> dict[str, object]:
    keys = bucket_panel.loc[bucket_panel[bucket], ["datetime", "instrument"]]
    q = qlib_sub.merge(keys, on=["datetime", "instrument"], how="inner")
    r = residual_sub.merge(keys, on=["datetime", "instrument"], how="inner")
    q = q.rename(columns={"y_pred": "qlib_pred"})[["datetime", "instrument", "target", "qlib_pred"]]
    r = r.rename(columns={"y_pred": "residual_pred"})[["datetime", "instrument", "residual_pred"]]
    aligned = q.merge(r, on=["datetime", "instrument"], how="inner")
    if aligned.empty:
        return {"bucket": bucket, "n": 0, "n_days": 0}
    q_df = aligned.rename(columns={"qlib_pred": "y_pred"})[["datetime", "instrument", "target", "y_pred"]]
    r_df = aligned.rename(columns={"residual_pred": "y_pred"})[["datetime", "instrument", "target", "y_pred"]]
    q_ls = long_short_decile_returns(q_df, target_col="target", pred_col="y_pred", transaction_cost_bps=float(backtest_cfg.get("transaction_cost_bps", 10)))
    r_ls = long_short_decile_returns(r_df, target_col="target", pred_col="y_pred", transaction_cost_bps=float(backtest_cfg.get("transaction_cost_bps", 10)))
    paired = pd.DataFrame({"qlib": q_ls, "significant": r_ls}).dropna()
    if paired.empty:
        return {"bucket": bucket, "n": len(aligned), "n_days": 0}
    diff = paired["significant"] - paired["qlib"]
    t_stat, p_value = stats.ttest_1samp(diff, 0.0) if len(diff) > 1 else (float("nan"), float("nan"))
    se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan")
    ci = 1.96 * se if np.isfinite(se) else float("nan")
    return {
        "bucket": bucket,
        "n": int(len(aligned)),
        "n_days": int(len(diff)),
        "mean_daily_ls_delta": float(diff.mean()),
        "std_daily_ls_delta": float(diff.std(ddof=1)) if len(diff) > 1 else float("nan"),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "ci95_low": float(diff.mean() - ci) if np.isfinite(ci) else float("nan"),
        "ci95_high": float(diff.mean() + ci) if np.isfinite(ci) else float("nan"),
        "win_rate": float((diff > 0).mean()),
        "qlib_mean_daily_ls": float(paired["qlib"].mean()),
        "significant_mean_daily_ls": float(paired["significant"].mean()),
    }


def build_paired_significance_table(qlib: pd.DataFrame, residual: pd.DataFrame, events: pd.DataFrame, backtest_cfg: dict, args: argparse.Namespace, horizon: int) -> pd.DataFrame:
    qlib, residual = _align_pair(qlib, residual)
    bucket_panel = _bucket_panel_for(qlib, events, backtest_cfg, args, horizon)
    rows = []
    for bucket in ROBUSTNESS_BUCKETS:
        row = _paired_ls_stats(qlib, residual, bucket_panel, bucket, backtest_cfg)
        row["horizon"] = horizon
        rows.append(row)
    cols = ["horizon", "bucket", "n", "n_days", "mean_daily_ls_delta", "std_daily_ls_delta", "t_stat", "p_value", "ci95_low", "ci95_high", "win_rate", "qlib_mean_daily_ls", "significant_mean_daily_ls"]
    return pd.DataFrame(rows)[cols]


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path)
    df.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(df))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--horizons", default="1,3,5,10")
    ap.add_argument("--data-config", default="configs/data_csi300.yaml")
    ap.add_argument("--agent-config", default="configs/agent_csi300.yaml")
    ap.add_argument("--backtest-config", default="configs/backtest.yaml")
    ap.add_argument("--event-window-days", type=int, default=None)
    ap.add_argument("--high-conf-threshold", type=float, default=0.42)
    ap.add_argument("--directional-threshold", type=float, default=0.12)
    ap.add_argument("--abnormal-z", type=float, default=1.5)
    ap.add_argument("--qlib-prediction", default="outputs/predictions/csi300/multiyear/qlib_alpha158_h5_s1_2021_2024.parquet")
    ap.add_argument("--residual-prediction", default="outputs/predictions/csi300/residual_memory_significant_h5.parquet")
    ap.add_argument("--qlib-prediction-template", default="outputs/predictions/csi300/baselines/qlib_alpha158_h{h}_s1.parquet")
    ap.add_argument("--residual-prediction-template", default="outputs/predictions/csi300/residual_memory_significant_h{h}.parquet")
    ap.add_argument("--output-tag", default="")
    args = ap.parse_args()
    args.horizons = [int(v.strip()) for v in str(args.horizons).split(",") if v.strip()]

    agent_cfg = load_yaml(args.agent_config)
    backtest_cfg = load_yaml(args.backtest_config)
    events = pd.read_parquet(agent_cfg["paths"]["event_table"])

    qlib = _normalise_pred(Path(args.qlib_prediction), args.horizon)
    residual = _normalise_pred(Path(args.residual_prediction), args.horizon)
    if qlib is None or residual is None:
        raise FileNotFoundError("missing h5 qlib/residual predictions for yearly and paired significance tables")

    out_dir = Path("outputs/metrics")
    yearly = build_yearly_table(qlib, residual, events, backtest_cfg, args, args.horizon)
    horizon = build_horizon_table(events, backtest_cfg, args)
    paired = build_paired_significance_table(qlib, residual, events, backtest_cfg, args, args.horizon)

    tag = f"_{args.output_tag}" if args.output_tag else ""
    _write_csv(yearly, out_dir / f"yearly_residual_memory_robustness_h{args.horizon}{tag}.csv")
    _write_csv(horizon, out_dir / f"horizon_residual_memory_robustness{tag}.csv")
    _write_csv(paired, out_dir / f"paired_alpha_significance_h{args.horizon}{tag}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

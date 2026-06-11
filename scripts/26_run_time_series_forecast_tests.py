"""
scripts/26_run_time_series_forecast_tests.py

Time-series oriented forecast comparison tests for residual Event-Lag Memory.
Uses daily cross-sectional forecast losses and Newey-West adjusted inference.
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

log = get_logger("scripts.26_run_time_series_forecast_tests")

BUCKETS = ["all", "high_confidence", "directional", "abnormal", "high_quality", "low_quality_event", "non_event"]
LOSS_METRICS = ["squared_error", "absolute_error", "direction_error"]


def _normalise_pred(path: Path, horizon: int) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    tgt = f"target_ret_{horizon}d"
    if "target" not in df.columns:
        df = df.rename(columns={tgt: "target"})
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df["y_pred"] = pd.to_numeric(df["y_pred"], errors="coerce")
    return df[["datetime", "instrument", "target", "y_pred"]].replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates(["datetime", "instrument"], keep="last")


def _bucket_panel(base: pd.DataFrame, events: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    data_cfg = load_yaml(args.data_config)
    agent_cfg = load_yaml(args.agent_config)
    price_features = pd.read_parquet(data_cfg["paths"]["price_features"])
    prepared_events = _OV._prepare_events(Path(agent_cfg["paths"]["event_table"]), base["datetime"])
    bucket_panel, _ = _OV._build_overlay_panel_and_query(
        base,
        prepared_events,
        event_window_days=int(data_cfg.get("event_window_days", 7)),
        high_conf_threshold=args.high_conf_threshold,
        directional_threshold=args.directional_threshold,
        abnormal_z=args.abnormal_z,
        directional_only=False,
        price_features=price_features,
    )
    return bucket_panel


def _align(qlib: pd.DataFrame, residual: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    q = qlib.merge(keys, on=["datetime", "instrument"], how="inner").rename(columns={"y_pred": "qlib_pred"})
    r = residual.merge(keys, on=["datetime", "instrument"], how="inner").rename(columns={"y_pred": "residual_pred"})
    return q[["datetime", "instrument", "target", "qlib_pred"]].merge(
        r[["datetime", "instrument", "residual_pred"]], on=["datetime", "instrument"], how="inner"
    )


def _newey_west_t(x: pd.Series, lag: int) -> tuple[float, float, float]:
    vals = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(vals)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    centred = vals - vals.mean()
    gamma0 = float(np.dot(centred, centred) / n)
    var = gamma0
    max_lag = min(int(lag), n - 1)
    for k in range(1, max_lag + 1):
        gamma = float(np.dot(centred[k:], centred[:-k]) / n)
        weight = 1.0 - k / (max_lag + 1.0)
        var += 2.0 * weight * gamma
    se = float(np.sqrt(max(var, 0.0) / n))
    t_stat = float(vals.mean() / se) if se > 1e-12 else float("nan")
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if np.isfinite(t_stat) else float("nan")
    return t_stat, p_value, se


def _daily_loss_diff(aligned: pd.DataFrame, loss_metric: str) -> pd.Series:
    df = aligned.copy()
    if loss_metric == "squared_error":
        df["qlib_loss"] = (df["target"] - df["qlib_pred"]) ** 2
        df["residual_loss"] = (df["target"] - df["residual_pred"]) ** 2
    elif loss_metric == "absolute_error":
        df["qlib_loss"] = (df["target"] - df["qlib_pred"]).abs()
        df["residual_loss"] = (df["target"] - df["residual_pred"]).abs()
    elif loss_metric == "direction_error":
        df["qlib_loss"] = (np.sign(df["target"]) != np.sign(df["qlib_pred"])).astype(float)
        df["residual_loss"] = (np.sign(df["target"]) != np.sign(df["residual_pred"])).astype(float)
    else:
        raise ValueError(loss_metric)
    diff = df.groupby("datetime").apply(lambda g: float((g["qlib_loss"] - g["residual_loss"]).mean()), include_groups=False)
    return diff.rename("loss_improvement")


def _daily_ls_diff(aligned: pd.DataFrame, transaction_cost_bps: float) -> pd.Series:
    q = aligned.rename(columns={"qlib_pred": "y_pred"})[["datetime", "instrument", "target", "y_pred"]]
    r = aligned.rename(columns={"residual_pred": "y_pred"})[["datetime", "instrument", "target", "y_pred"]]
    q_ls = long_short_decile_returns(q, target_col="target", pred_col="y_pred", transaction_cost_bps=transaction_cost_bps)
    r_ls = long_short_decile_returns(r, target_col="target", pred_col="y_pred", transaction_cost_bps=transaction_cost_bps)
    return (r_ls - q_ls).dropna().rename("ls_alpha_improvement")


def _daily_rank_ic_diff(aligned: pd.DataFrame) -> pd.Series:
    rows = []
    for dt, g in aligned.groupby("datetime"):
        if len(g) < 3:
            continue
        q = g["target"].rank(method="average").corr(g["qlib_pred"].rank(method="average"))
        r = g["target"].rank(method="average").corr(g["residual_pred"].rank(method="average"))
        if np.isfinite(q) and np.isfinite(r):
            rows.append((dt, float(r - q)))
    if not rows:
        return pd.Series(dtype=float, name="rank_ic_improvement")
    return pd.Series({dt: val for dt, val in rows}, name="rank_ic_improvement")


def build_tests(qlib: pd.DataFrame, residual: pd.DataFrame, bucket_panel: pd.DataFrame, backtest_cfg: dict, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    forecast_rows = []
    alpha_rows = []
    rank_ic_rows = []
    lag = args.newey_west_lag if args.newey_west_lag is not None else max(args.horizon - 1, 0)
    for bucket in BUCKETS:
        keys = bucket_panel.loc[bucket_panel[bucket], ["datetime", "instrument"]]
        aligned = _align(qlib, residual, keys)
        if not args.score_only:
            for metric in LOSS_METRICS:
                diff = _daily_loss_diff(aligned, metric) if not aligned.empty else pd.Series(dtype=float)
                t_stat, p_value, se = _newey_west_t(diff, lag)
                mean = float(diff.mean()) if not diff.empty else float("nan")
                forecast_rows.append({
                    "horizon": args.horizon,
                    "bucket": bucket,
                    "loss_metric": metric,
                    "n": int(len(aligned)),
                    "n_days": int(diff.count()),
                    "mean_loss_improvement": mean,
                    "newey_west_lag": lag,
                    "newey_west_se": se,
                    "newey_west_t": t_stat,
                    "p_value": p_value,
                    "direction": "positive_means_residual_better",
                })
        ls_diff = _daily_ls_diff(aligned, float(backtest_cfg.get("transaction_cost_bps", 10))) if not aligned.empty else pd.Series(dtype=float)
        t_stat, p_value, se = _newey_west_t(ls_diff, lag)
        alpha_rows.append({
            "horizon": args.horizon,
            "bucket": bucket,
            "n": int(len(aligned)),
            "n_days": int(ls_diff.count()),
            "mean_daily_ls_alpha_improvement": float(ls_diff.mean()) if not ls_diff.empty else float("nan"),
            "newey_west_lag": lag,
            "newey_west_se": se,
            "newey_west_t": t_stat,
            "p_value": p_value,
            "win_rate": float((ls_diff > 0).mean()) if not ls_diff.empty else float("nan"),
        })
        rank_diff = _daily_rank_ic_diff(aligned) if not aligned.empty else pd.Series(dtype=float)
        t_stat, p_value, se = _newey_west_t(rank_diff, lag)
        rank_ic_rows.append({
            "horizon": args.horizon,
            "bucket": bucket,
            "n": int(len(aligned)),
            "n_days": int(rank_diff.count()),
            "mean_daily_rank_ic_improvement": float(rank_diff.mean()) if not rank_diff.empty else float("nan"),
            "newey_west_lag": lag,
            "newey_west_se": se,
            "newey_west_t": t_stat,
            "p_value": p_value,
            "win_rate": float((rank_diff > 0).mean()) if not rank_diff.empty else float("nan"),
        })
    return pd.DataFrame(forecast_rows), pd.DataFrame(alpha_rows), pd.DataFrame(rank_ic_rows)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path)
    df.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(df))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--data-config", default="configs/data_csi300.yaml")
    ap.add_argument("--agent-config", default="configs/agent_csi300.yaml")
    ap.add_argument("--backtest-config", default="configs/backtest.yaml")
    ap.add_argument("--qlib-prediction", default="outputs/predictions/csi300/multiyear/qlib_alpha158_h5_s1_2021_2024.parquet")
    ap.add_argument("--residual-prediction", default="outputs/predictions/csi300/residual_memory_significant_h5_dataset_repair_2021_2024.parquet")
    ap.add_argument("--high-conf-threshold", type=float, default=0.42)
    ap.add_argument("--directional-threshold", type=float, default=0.12)
    ap.add_argument("--abnormal-z", type=float, default=1.5)
    ap.add_argument("--newey-west-lag", type=int, default=None)
    ap.add_argument("--output-tag", default="")
    ap.add_argument("--score-only", action="store_true", help="skip point forecast loss tests for rank/score-only predictions")
    args = ap.parse_args()

    agent_cfg = load_yaml(args.agent_config)
    backtest_cfg = load_yaml(args.backtest_config)
    events = pd.read_parquet(agent_cfg["paths"]["event_table"])
    qlib = _normalise_pred(Path(args.qlib_prediction), args.horizon)
    residual = _normalise_pred(Path(args.residual_prediction), args.horizon)
    panel = _bucket_panel(qlib, events, args)
    forecast, alpha, rank_ic = build_tests(qlib, residual, panel, backtest_cfg, args)
    out_dir = Path("outputs/metrics")
    tag = f"_{args.output_tag}" if args.output_tag else ""
    _write_csv(forecast, out_dir / f"time_series_forecast_tests_h{args.horizon}{tag}.csv")
    _write_csv(alpha, out_dir / f"time_series_alpha_newey_west_h{args.horizon}{tag}.csv")
    _write_csv(rank_ic, out_dir / f"time_series_rank_ic_newey_west_h{args.horizon}{tag}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

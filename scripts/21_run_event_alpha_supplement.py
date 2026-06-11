"""
scripts/21_run_event_alpha_supplement.py

Supplemental event-alpha analyses for the narrative pivot:
  - event-quality bucket performance
  - memory contribution ablation
  - low-quality event stress test with quality-gated fallback
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.eval.classification_metrics import classification_metrics
from src.eval.decile_metrics import decile_alpha_metrics
from src.eval.prediction_metrics import prediction_metrics
from src.eval.trading_metrics import realised_strategy_returns, trading_metrics
from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.21_run_event_alpha_supplement")


BUCKETS = [
    "all",
    "event_available",
    "high_confidence",
    "directional",
    "abnormal",
    "low_quality_event",
    "non_event",
]

MEMORY_BUCKETS = ["all", "high_confidence", "directional", "low_quality_event"]
STRESS_BUCKETS = ["all", "high_quality", "low_quality_event"]


def _target_col(horizon: int) -> str:
    return f"target_ret_{horizon}d"


def _normalise_prediction_frame(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"]).dt.normalize()
    out["instrument"] = out["instrument"].astype(str)
    tgt = _target_col(horizon)
    if "target" not in out.columns:
        if tgt in out.columns:
            out = out.rename(columns={tgt: "target"})
        else:
            raise ValueError(f"prediction frame lacks target/{tgt}")
    cols = ["datetime", "instrument", "target", "y_pred"]
    if "position" in out.columns:
        cols.append("position")
    out = out[[c for c in cols if c in out.columns]].copy()
    out["target"] = pd.to_numeric(out["target"], errors="coerce")
    out["y_pred"] = pd.to_numeric(out["y_pred"], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["target", "y_pred"])
    return out.drop_duplicates(["datetime", "instrument"], keep="last")


def _load_prediction(path: Path, horizon: int) -> pd.DataFrame | None:
    if not path.exists():
        log.warning("missing prediction: %s", path)
        return None
    try:
        return _normalise_prediction_frame(pd.read_parquet(path), horizon)
    except Exception as exc:
        log.warning("failed to load %s: %s", path, exc)
        return None


def _prediction_paths(horizon: int) -> dict[str, Path]:
    h = horizon
    return {
        "elm_ma": Path(f"outputs/predictions/csi300/elm_ma_h{h}.parquet"),
        "lightgbm_ensemble": Path(f"outputs/predictions/csi300/baselines/lightgbm_h{h}_ensemble.parquet"),
        "xgboost_ensemble": Path(f"outputs/predictions/csi300/baselines/xgboost_h{h}_ensemble.parquet"),
        "qlib_alpha158": Path(f"outputs/predictions/csi300/baselines/qlib_alpha158_h{h}_s1.parquet"),
        "patchtst": Path(f"outputs/predictions/csi300/baselines/patchtst_h{h}_s1.parquet"),
        "lstm": Path(f"outputs/predictions/csi300/baselines/lstm_h{h}_s1.parquet"),
        "numeric_only": Path(f"outputs/predictions/ablation/numeric_only/elm_ma_h{h}.parquet"),
        "full_elm_ma": Path(f"outputs/predictions/ablation/full_elm_ma/elm_ma_h{h}.parquet"),
        "no_memory": Path(f"outputs/predictions/ablation/no_memory/elm_ma_h{h}.parquet"),
        "memory_only": Path(f"outputs/predictions/ablation/memory_only/elm_ma_h{h}.parquet"),
        "simple_hybrid": Path(f"outputs/predictions/ablation/simple_hybrid/elm_ma_h{h}.parquet"),
    }


def _load_predictions(horizon: int) -> dict[str, pd.DataFrame]:
    out = {}
    for name, path in _prediction_paths(horizon).items():
        df = _load_prediction(path, horizon)
        if df is not None and not df.empty:
            out[name] = df
            log.info("loaded %s: %d rows", name, len(df))
    if "full_elm_ma" not in out and "elm_ma" in out:
        out["full_elm_ma"] = out["elm_ma"].copy()
    return out


def _numeric_event_col(events: pd.DataFrame, col: str, default: float) -> pd.Series:
    values = events[col] if col in events.columns else pd.Series(default, index=events.index)
    return pd.to_numeric(values, errors="coerce").fillna(default)


def _event_quality(events: pd.DataFrame) -> pd.Series:
    rel = _numeric_event_col(events, "relevance_score", 0.0).clip(0.0, 1.0)
    imp = _numeric_event_col(events, "importance_score", 0.0).clip(0.0, 1.0)
    conf = _numeric_event_col(events, "confidence", 0.0).clip(0.0, 1.0)
    coverage = _numeric_event_col(events, "evidence_coverage_score", 1.0).clip(0.0, 1.0)
    return rel * imp * conf * coverage


def build_event_window_index(events: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    if events is None or events.empty:
        return {}
    ev = events.copy()
    ev["publish_time"] = pd.to_datetime(ev["publish_time"], errors="coerce")
    ev = ev.dropna(subset=["publish_time"])
    ev["publish_date"] = ev["publish_time"].dt.normalize()
    ev["instrument"] = ev.get("stock_id", "").astype(str)
    ev["event_quality"] = _event_quality(ev)
    idx: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for inst, g in ev.groupby("instrument", sort=False):
        sg = g.sort_values("publish_date").reset_index(drop=True)
        idx[str(inst)] = (sg, sg["publish_date"].to_numpy(dtype="datetime64[ns]"))
    return idx


def events_in_window(
    event_idx: dict[str, tuple[pd.DataFrame, np.ndarray]],
    instrument: str,
    sample_date: pd.Timestamp,
    window_days: int,
) -> pd.DataFrame:
    entry = event_idx.get(str(instrument))
    if entry is None:
        return pd.DataFrame()
    g, dates = entry
    lo = np.datetime64(pd.Timestamp(sample_date) - pd.Timedelta(days=window_days), "ns")
    hi = np.datetime64(pd.Timestamp(sample_date), "ns")
    left = int(np.searchsorted(dates, lo, side="left"))
    right = int(np.searchsorted(dates, hi, side="right"))
    if right <= left:
        return pd.DataFrame()
    return g.iloc[left:right]


def annotate_event_buckets(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    *,
    horizon: int,
    window_days: int,
    high_conf_threshold: float,
    directional_threshold: float,
    abnormal_z: float,
    limit_days: int | None = None,
) -> pd.DataFrame:
    p = panel[["datetime", "instrument", "target"]].copy()
    p["datetime"] = pd.to_datetime(p["datetime"]).dt.normalize()
    p["instrument"] = p["instrument"].astype(str)
    p = p.drop_duplicates(["datetime", "instrument"], keep="last")
    if limit_days is not None:
        days = sorted(p["datetime"].dropna().unique())[:limit_days]
        p = p[p["datetime"].isin(days)].copy()

    event_idx = build_event_window_index(events)
    rows = []
    for dt, inst in zip(p["datetime"], p["instrument"]):
        ev = events_in_window(event_idx, inst, pd.Timestamp(dt), window_days)
        event_available = not ev.empty
        quality_max = float(ev["event_quality"].max()) if event_available else 0.0
        if event_available:
            dirs = ev.get("impact_direction", pd.Series(index=ev.index, dtype=object)).astype(str)
            q = pd.to_numeric(ev.get("event_quality", 0.0), errors="coerce").fillna(0.0)
            directional = bool(((dirs.isin(["bullish", "bearish"])) & (q >= directional_threshold)).any())
        else:
            directional = False
        high_confidence = bool(quality_max >= high_conf_threshold)
        rows.append({
            "datetime": dt,
            "instrument": inst,
            "event_available": bool(event_available),
            "event_quality_max": quality_max,
            "high_confidence": high_confidence,
            "directional": directional,
        })
    buckets = pd.DataFrame(rows)
    out = p.merge(buckets, on=["datetime", "instrument"], how="left")
    out[["event_available", "high_confidence", "directional"]] = out[
        ["event_available", "high_confidence", "directional"]
    ].fillna(False).astype(bool)
    out["event_quality_max"] = out["event_quality_max"].fillna(0.0)

    z = out.groupby("datetime")["target"].transform(lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 1e-12 else 0.0)
    out["abnormal"] = z.abs().fillna(0.0) >= abnormal_z
    out["high_quality"] = out["high_confidence"] | out["directional"] | out["abnormal"]
    out["low_quality_event"] = out["event_available"] & ~out["high_quality"]
    out["non_event"] = ~out["event_available"]
    out["all"] = True
    return out


def _bucket_mask(panel: pd.DataFrame, bucket: str) -> pd.Series:
    if bucket == "all":
        return pd.Series(True, index=panel.index)
    return panel[bucket].fillna(False).astype(bool)


def _finite_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = df["target"].to_numpy(dtype=float)
    p = df["y_pred"].to_numpy(dtype=float)
    g = df["datetime"].to_numpy()
    mask = np.isfinite(y) & np.isfinite(p)
    return y[mask], p[mask], g[mask]


def _direction_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mask = (y_true != 0) & np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return {"direction_acc": float("nan"), "macro_f1": float("nan"), "mcc": float("nan")}
    return classification_metrics((y_true[mask] > 0).astype(int), (y_pred[mask] > 0).astype(int))


def _trading_bundle(df: pd.DataFrame, backtest_cfg: dict) -> dict[str, float]:
    if df.empty:
        return {"signal_sharpe": float("nan"), "signal_cr": float("nan"), "signal_mdd": float("nan")}
    pieces = []
    for inst, g in df.sort_values(["instrument", "datetime"]).groupby("instrument"):
        ret = realised_strategy_returns(
            signal=g["y_pred"].reset_index(drop=True),
            future_return=g["target"].reset_index(drop=True),
            shift_bars=int(backtest_cfg.get("shift_bars", 1)),
            transaction_cost_bps=float(backtest_cfg.get("transaction_cost_bps", 10)),
            position_cap=float(backtest_cfg.get("position_cap", 1.0)),
        )
        ret["datetime"] = g["datetime"].reset_index(drop=True)
        ret["instrument"] = inst
        pieces.append(ret)
    if not pieces:
        return {"signal_sharpe": float("nan"), "signal_cr": float("nan"), "signal_mdd": float("nan")}
    bt = pd.concat(pieces, ignore_index=True)
    portfolio = bt.groupby("datetime")["net"].mean()
    m = trading_metrics(
        portfolio,
        turnover=bt["turnover"],
        cost=bt["cost"],
        freq=int(backtest_cfg.get("annualisation_factor", 252)),
    )
    return {"signal_sharpe": m["sharpe"], "signal_cr": m["cr"], "signal_mdd": m["mdd"]}


def evaluate_model_on_bucket(
    pred_df: pd.DataFrame,
    bucket_panel: pd.DataFrame,
    *,
    model_name: str,
    bucket_name: str,
    backtest_cfg: dict,
) -> dict[str, object]:
    mask = _bucket_mask(bucket_panel, bucket_name)
    keys = bucket_panel.loc[mask, ["datetime", "instrument"]]
    sub = pred_df.merge(keys, on=["datetime", "instrument"], how="inner")
    row: dict[str, object] = {
        "model": model_name,
        "bucket": bucket_name,
        "n": int(len(sub)),
        "n_symbols": int(sub["instrument"].nunique()) if not sub.empty else 0,
        "n_days": int(sub["datetime"].nunique()) if not sub.empty else 0,
        "date_start": str(sub["datetime"].min().date()) if not sub.empty else "",
        "date_end": str(sub["datetime"].max().date()) if not sub.empty else "",
    }
    if len(sub) < 3:
        row.update({
            "ic_cs": float("nan"),
            "rank_ic": float("nan"),
            "direction_acc": float("nan"),
            "macro_f1": float("nan"),
            "mcc": float("nan"),
            "decile_spread_mean": float("nan"),
            "ls_alpha_sharpe": float("nan"),
            "signal_sharpe": float("nan"),
            "signal_cr": float("nan"),
            "signal_mdd": float("nan"),
        })
        return row
    y_true, y_pred, groups = _finite_arrays(sub)
    row.update(prediction_metrics(y_true, y_pred, groups=groups))
    row.update(_direction_metrics(y_true, y_pred))
    row.update(decile_alpha_metrics(
        sub,
        target_col="target",
        pred_col="y_pred",
        transaction_cost_bps=float(backtest_cfg.get("transaction_cost_bps", 10)),
        freq=int(backtest_cfg.get("annualisation_factor", 252)),
    ))
    row.update(_trading_bundle(sub, backtest_cfg))
    keep = [
        "model", "bucket", "n", "n_symbols", "n_days", "date_start", "date_end",
        "ic_cs", "rank_ic", "direction_acc", "macro_f1", "mcc", "decile_spread_mean",
        "decile_monotonicity", "ls_alpha_sharpe", "ls_alpha_cr", "ls_alpha_mdd",
        "signal_sharpe", "signal_cr", "signal_mdd",
    ]
    return {k: row.get(k) for k in keep}


def _align_predictions(preds: dict[str, pd.DataFrame], names: Iterable[str]) -> dict[str, pd.DataFrame]:
    available = {name: preds[name] for name in names if name in preds}
    if not available:
        return {}
    keys = None
    for df in available.values():
        cur = df[["datetime", "instrument"]].drop_duplicates()
        keys = cur if keys is None else keys.merge(cur, on=["datetime", "instrument"], how="inner")
    assert keys is not None
    out = {}
    for name, df in available.items():
        out[name] = df.merge(keys, on=["datetime", "instrument"], how="inner")
    return out


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path)
    df.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(df))


def build_event_quality_table(preds: dict[str, pd.DataFrame], bucket_panel: pd.DataFrame, backtest_cfg: dict, horizon: int) -> pd.DataFrame:
    names = ["elm_ma", "lightgbm_ensemble", "xgboost_ensemble", "qlib_alpha158", "patchtst", "lstm", "numeric_only"]
    rows = []
    for model in names:
        df = preds.get(model)
        if df is None:
            continue
        for bucket in BUCKETS:
            rows.append(evaluate_model_on_bucket(df, bucket_panel, model_name=model, bucket_name=bucket, backtest_cfg=backtest_cfg))
    out = pd.DataFrame(rows)
    out.insert(0, "horizon", horizon)
    return out


def build_memory_contribution_table(preds: dict[str, pd.DataFrame], bucket_panel: pd.DataFrame, backtest_cfg: dict, horizon: int) -> pd.DataFrame:
    names = ["full_elm_ma", "no_memory", "memory_only", "simple_hybrid", "numeric_only"]
    aligned = _align_predictions(preds, names)
    rows = []
    for model, df in aligned.items():
        for bucket in MEMORY_BUCKETS:
            rows.append(evaluate_model_on_bucket(df, bucket_panel, model_name=model, bucket_name=bucket, backtest_cfg=backtest_cfg))
    out = pd.DataFrame(rows)
    out.insert(0, "horizon", horizon)
    return out


def _make_quality_gated_prediction(elm: pd.DataFrame, numeric: pd.DataFrame, bucket_panel: pd.DataFrame) -> pd.DataFrame:
    keys = bucket_panel[["datetime", "instrument", "high_quality"]].copy()
    e = elm.merge(keys, on=["datetime", "instrument"], how="inner", suffixes=("", "_bucket"))
    n = numeric[["datetime", "instrument", "y_pred"]].rename(columns={"y_pred": "numeric_pred"})
    out = e.merge(n, on=["datetime", "instrument"], how="inner")
    out["elm_pred"] = out["y_pred"]
    out["y_pred"] = np.where(out["high_quality"], out["elm_pred"], out["numeric_pred"])
    return out[["datetime", "instrument", "target", "y_pred", "elm_pred", "numeric_pred", "high_quality"]]


def build_low_quality_stress_table(preds: dict[str, pd.DataFrame], bucket_panel: pd.DataFrame, backtest_cfg: dict, horizon: int) -> pd.DataFrame:
    elm = preds.get("full_elm_ma")
    if elm is None:
        elm = preds.get("elm_ma")
    numeric_name = "qlib_alpha158" if "qlib_alpha158" in preds else "lightgbm_ensemble"
    numeric = preds.get(numeric_name)
    if elm is None or numeric is None:
        log.warning("skip low-quality stress table; missing elm or numeric baseline")
        return pd.DataFrame()
    aligned = _align_predictions({"always_on_elm_ma": elm, "numeric_baseline": numeric}, ["always_on_elm_ma", "numeric_baseline"])
    if not aligned:
        return pd.DataFrame()
    gated = _make_quality_gated_prediction(aligned["always_on_elm_ma"], aligned["numeric_baseline"], bucket_panel)
    models = {
        "always_on_elm_ma": aligned["always_on_elm_ma"],
        f"numeric_baseline__{numeric_name}": aligned["numeric_baseline"],
        "quality_gated_hybrid": gated,
    }
    rows = []
    for model, df in models.items():
        for bucket in STRESS_BUCKETS:
            rows.append(evaluate_model_on_bucket(df, bucket_panel, model_name=model, bucket_name=bucket, backtest_cfg=backtest_cfg))
    out = pd.DataFrame(rows)
    out.insert(0, "horizon", horizon)
    high_quality_share = float(bucket_panel["high_quality"].mean()) if len(bucket_panel) else float("nan")
    out["activation_rate"] = np.where(out["model"].eq("quality_gated_hybrid"), high_quality_share, np.nan)
    low_keys = bucket_panel.loc[bucket_panel["low_quality_event"], ["datetime", "instrument"]]
    low_gated = gated.merge(low_keys, on=["datetime", "instrument"], how="inner")
    delta = float((low_gated["y_pred"] - low_gated["numeric_pred"]).abs().mean()) if not low_gated.empty else float("nan")
    out["low_quality_mean_abs_delta_vs_numeric"] = np.where(out["model"].eq("quality_gated_hybrid"), delta, np.nan)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--data-config", default="configs/data_csi300.yaml")
    ap.add_argument("--agent-config", default="configs/agent_csi300.yaml")
    ap.add_argument("--backtest-config", default="configs/backtest.yaml")
    ap.add_argument("--event-window-days", type=int, default=None)
    ap.add_argument("--high-conf-threshold", type=float, default=0.42)
    ap.add_argument("--directional-threshold", type=float, default=0.12)
    ap.add_argument("--abnormal-z", type=float, default=1.5)
    ap.add_argument("--limit-days", type=int, default=None)
    args = ap.parse_args()

    data_cfg = load_yaml(args.data_config)
    agent_cfg = load_yaml(args.agent_config)
    backtest_cfg = load_yaml(args.backtest_config)
    window_days = args.event_window_days or int(data_cfg.get("event_window_days", 7))

    preds = _load_predictions(args.horizon)
    if not preds:
        raise FileNotFoundError("no prediction files found")
    base_panel = preds.get("elm_ma")
    if base_panel is None:
        base_panel = next(iter(preds.values()))
    events_path = Path(agent_cfg["paths"]["event_table"])
    if not events_path.exists():
        raise FileNotFoundError(f"event table missing: {events_path}")
    events = pd.read_parquet(events_path)
    bucket_panel = annotate_event_buckets(
        base_panel,
        events,
        horizon=args.horizon,
        window_days=window_days,
        high_conf_threshold=args.high_conf_threshold,
        directional_threshold=args.directional_threshold,
        abnormal_z=args.abnormal_z,
        limit_days=args.limit_days,
    )
    log.info(
        "bucket panel: n=%d event=%.3f high_conf=%.3f directional=%.3f abnormal=%.3f low_quality=%.3f",
        len(bucket_panel),
        bucket_panel["event_available"].mean(),
        bucket_panel["high_confidence"].mean(),
        bucket_panel["directional"].mean(),
        bucket_panel["abnormal"].mean(),
        bucket_panel["low_quality_event"].mean(),
    )

    suffix = f"h{args.horizon}"
    metrics_dir = Path("outputs/metrics")
    event_quality = build_event_quality_table(preds, bucket_panel, backtest_cfg, args.horizon)
    memory = build_memory_contribution_table(preds, bucket_panel, backtest_cfg, args.horizon)
    stress = build_low_quality_stress_table(preds, bucket_panel, backtest_cfg, args.horizon)

    _write_csv(event_quality, metrics_dir / f"event_quality_buckets_{suffix}.csv")
    _write_csv(memory, metrics_dir / f"memory_contribution_{suffix}.csv")
    if not stress.empty:
        _write_csv(stress, metrics_dir / f"low_quality_event_stress_{suffix}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

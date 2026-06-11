"""
scripts/25_audit_event_memory_dataset.py

Dataset audit for event-memory residual alpha experiments.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import ensure_dir, get_logger, load_yaml
from src.utils.event_dataset import add_event_cluster_id

ROOT = Path(__file__).resolve().parent
_SUP_SPEC = importlib.util.spec_from_file_location("_event_alpha_supplement", ROOT / "21_run_event_alpha_supplement.py")
_SUP = importlib.util.module_from_spec(_SUP_SPEC)
_SUP_SPEC.loader.exec_module(_SUP)  # type: ignore[union-attr]

log = get_logger("scripts.25_audit_event_memory_dataset")


def _normalise_pred(path: Path, horizon: int) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    tgt = f"target_ret_{horizon}d"
    if "target" not in df.columns:
        df = df.rename(columns={tgt: "target"})
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    return df[["datetime", "instrument", "target"]].dropna().drop_duplicates(["datetime", "instrument"], keep="last")


def _prepare_events(events: pd.DataFrame, market_close_hour: int) -> pd.DataFrame:
    ev = events.copy()
    ev["publish_time"] = pd.to_datetime(ev["publish_time"], errors="coerce")
    ev = ev.dropna(subset=["publish_time"])
    ev["publish_date"] = ev["publish_time"].dt.normalize()
    ev["instrument"] = ev["stock_id"].astype(str)
    ev["event_quality"] = _SUP._event_quality(ev)
    ev["after_close_or_nontrading_proxy"] = ev["publish_time"].dt.hour >= market_close_hour
    return ev


def _entropy(s: pd.Series) -> float:
    vc = s.dropna().astype(str).value_counts(normalize=True)
    if vc.empty:
        return float("nan")
    return float(-(vc * np.log(vc)).sum())


def _price_ex_ante_shock(price: pd.DataFrame) -> pd.DataFrame:
    p = price.copy()
    p["datetime"] = pd.to_datetime(p["datetime"]).dt.normalize()
    p["instrument"] = p["instrument"].astype(str)
    p["abs_ret_1d_z"] = p.groupby("datetime")["ret_1d"].transform(lambda s: (s.abs() - s.abs().mean()) / s.abs().std(ddof=0) if s.abs().std(ddof=0) > 1e-12 else 0.0)
    p["vol_ratio_5_z"] = p.groupby("datetime")["vol_ratio_5"].transform(lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 1e-12 else 0.0)
    p["vol_20_z"] = p.groupby("datetime")["vol_20"].transform(lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 1e-12 else 0.0)
    p["ex_ante_shock"] = (p["abs_ret_1d_z"].abs() >= 2.0) | (p["vol_ratio_5_z"] >= 2.0) | (p["vol_20_z"] >= 2.0)
    return p[["datetime", "instrument", "ex_ante_shock", "abs_ret_1d_z", "vol_ratio_5_z", "vol_20_z"]]


def _memory_availability_by_year(memory: pd.DataFrame, panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    mem = memory.copy()
    mem["anchor_date"] = pd.to_datetime(mem["anchor_date"]).dt.normalize()
    mem["outcome_available_date"] = mem["anchor_date"] + pd.tseries.offsets.BDay(horizon)
    rows = []
    for year, g in panel.groupby(panel["datetime"].dt.year):
        start = g["datetime"].min()
        end = g["datetime"].max()
        available = mem[mem["outcome_available_date"] < start]
        within = mem[(mem["outcome_available_date"] >= start) & (mem["outcome_available_date"] <= end)]
        rows.append({
            "year": int(year),
            "memory_cases_before_year": int(len(available)),
            "memory_cases_available_during_year": int(len(within)),
            "memory_unique_instruments_before_year": int(available["instrument"].astype(str).nunique()) if not available.empty else 0,
            "memory_unique_event_types_before_year": int(available["event_type"].astype(str).nunique()) if not available.empty else 0,
        })
    return pd.DataFrame(rows)


def build_audit(panel: pd.DataFrame, events: pd.DataFrame, memory: pd.DataFrame, price: pd.DataFrame, horizon: int, window_days: int, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = add_event_cluster_id(_prepare_events(events, args.market_close_hour))
    shock = _price_ex_ante_shock(price)
    bucket_panel = _SUP.annotate_event_buckets(
        panel,
        events,
        horizon=horizon,
        window_days=window_days,
        high_conf_threshold=args.high_conf_threshold,
        directional_threshold=args.directional_threshold,
        abnormal_z=args.abnormal_z,
    ).merge(shock, on=["datetime", "instrument"], how="left")
    bucket_panel["ex_ante_shock"] = bucket_panel["ex_ante_shock"].eq(True)

    event_year = events["publish_time"].dt.year
    event_cluster_sizes = events.groupby("event_cluster_id").size()
    events = events.merge(event_cluster_sizes.rename("cluster_size"), on="event_cluster_id", how="left")
    panel_years = sorted(bucket_panel["datetime"].dt.year.unique())
    rows = []
    for year in panel_years:
        p = bucket_panel[bucket_panel["datetime"].dt.year == year]
        ev = events[event_year == year]
        rows.append({
            "year": int(year),
            "panel_samples": int(len(p)),
            "panel_symbols": int(p["instrument"].nunique()),
            "panel_days": int(p["datetime"].nunique()),
            "event_available_rate": float(p["event_available"].mean()) if len(p) else float("nan"),
            "high_confidence_rate": float(p["high_confidence"].mean()) if len(p) else float("nan"),
            "directional_rate": float(p["directional"].mean()) if len(p) else float("nan"),
            "ex_ante_shock_rate": float(p["ex_ante_shock"].mean()) if len(p) else float("nan"),
            "ex_post_abnormal_rate": float(p["abnormal"].mean()) if len(p) else float("nan"),
            "low_quality_event_rate": float(p["low_quality_event"].mean()) if len(p) else float("nan"),
            "non_event_rate": float(p["non_event"].mean()) if len(p) else float("nan"),
            "raw_event_count": int(len(ev)),
            "unique_event_clusters": int(ev["event_cluster_id"].nunique()) if not ev.empty else 0,
            "duplicate_event_rate": float(1.0 - ev["event_cluster_id"].nunique() / len(ev)) if len(ev) else float("nan"),
            "mean_cluster_size": float(ev["cluster_size"].mean()) if len(ev) else float("nan"),
            "after_close_proxy_rate": float(ev["after_close_or_nontrading_proxy"].mean()) if len(ev) else float("nan"),
            "avg_event_quality": float(ev["event_quality"].mean()) if len(ev) else float("nan"),
            "event_type_entropy": _entropy(ev["event_type"]) if len(ev) else float("nan"),
            "directional_event_share": float(ev["impact_direction"].astype(str).isin(["bullish", "bearish"]).mean()) if len(ev) else float("nan"),
        })
    audit = pd.DataFrame(rows)
    mem_avail = _memory_availability_by_year(memory, bucket_panel, horizon)
    audit = audit.merge(mem_avail, on="year", how="left")
    return audit, bucket_panel


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path)
    df.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(df))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--data-config", default="configs/data_csi300.yaml")
    ap.add_argument("--agent-config", default="configs/agent_csi300.yaml")
    ap.add_argument("--prediction", default="outputs/predictions/csi300/multiyear/qlib_alpha158_h5_s1_2021_2024.parquet")
    ap.add_argument("--high-conf-threshold", type=float, default=0.42)
    ap.add_argument("--directional-threshold", type=float, default=0.12)
    ap.add_argument("--abnormal-z", type=float, default=1.5)
    ap.add_argument("--market-close-hour", type=int, default=15)
    args = ap.parse_args()

    data_cfg = load_yaml(args.data_config)
    agent_cfg = load_yaml(args.agent_config)
    window_days = int(data_cfg.get("event_window_days", 7))
    panel = _normalise_pred(Path(args.prediction), args.horizon)
    events = pd.read_parquet(agent_cfg["paths"]["event_table"])
    memory = pd.read_parquet(agent_cfg["paths"]["memory_bank"])
    price = pd.read_parquet(data_cfg["paths"]["price_features"])
    audit, bucket_panel = build_audit(panel, events, memory, price, args.horizon, window_days, args)

    out_dir = Path("outputs/metrics")
    _write_csv(audit, out_dir / f"event_memory_dataset_audit_h{args.horizon}.csv")
    _write_csv(bucket_panel, out_dir / f"event_memory_bucket_panel_audit_h{args.horizon}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

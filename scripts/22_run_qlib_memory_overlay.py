"""
scripts/22_run_qlib_memory_overlay.py

GPU-friendly Qlib + Event-Lag Memory overlay experiment.

The goal is not to make always-on ELM-MA beat Qlib. Qlib/Alpha158 is treated as
full-market backbone; Event-Lag Memory is a conditional overlay activated by
high-quality structured events.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.utils import ensure_dir, get_logger, load_yaml, save_parquet
from src.utils.event_dataset import add_available_trade_date, deduplicate_events

ROOT = Path(__file__).resolve().parent
_SUP_SPEC = importlib.util.spec_from_file_location("_event_alpha_supplement", ROOT / "21_run_event_alpha_supplement.py")
_SUP = importlib.util.module_from_spec(_SUP_SPEC)
_SUP_SPEC.loader.exec_module(_SUP)  # type: ignore[union-attr]

log = get_logger("scripts.22_run_qlib_memory_overlay")


def _target_col(horizon: int) -> str:
    return f"target_ret_{horizon}d"


def _event_quality(events: pd.DataFrame) -> pd.Series:
    return _SUP._event_quality(events)


def _normalised_embedding_matrix(ids: pd.Series, embedding_frame: pd.DataFrame) -> np.ndarray:
    emb_cols = [c for c in embedding_frame.columns if c.startswith("emb_")]
    aligned = embedding_frame.reindex(ids.astype(str))[emb_cols].fillna(0.0)
    matrix = aligned.to_numpy(dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)
    return matrix.astype(np.float32, copy=False)


def _load_embedding_frame(embeddings_path: Path) -> pd.DataFrame:
    emb = pd.read_parquet(embeddings_path)
    return emb.set_index("news_id")


def _prepare_events(events_path: Path, trading_days: pd.Series | np.ndarray | list | None = None) -> pd.DataFrame:
    ev = pd.read_parquet(events_path).copy()
    ev["publish_time"] = pd.to_datetime(ev["publish_time"], errors="coerce")
    ev = ev.dropna(subset=["publish_time"])
    ev["publish_date"] = ev["publish_time"].dt.normalize()
    ev["instrument"] = ev["stock_id"].astype(str)
    ev["event_quality"] = _event_quality(ev)
    if trading_days is not None:
        ev = add_available_trade_date(ev, trading_days)
        ev["publish_date"] = pd.to_datetime(ev["available_trade_date"]).dt.normalize()
    ev = deduplicate_events(ev, sort_col="event_quality")
    return ev


def _normalise_pred(path: Path, horizon: int) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    tgt = _target_col(horizon)
    if "target" not in df.columns:
        df = df.rename(columns={tgt: "target"})
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df["y_pred"] = pd.to_numeric(df["y_pred"], errors="coerce")
    return df[["datetime", "instrument", "target", "y_pred"]].dropna().drop_duplicates(["datetime", "instrument"], keep="last")


def _build_query_table(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    embedding_frame: pd.DataFrame,
    *,
    event_window_days: int,
    min_quality: float,
    directional_only: bool,
) -> pd.DataFrame:
    ev = events[["news_id", "instrument", "publish_date", "event_quality", "impact_direction"]].copy()
    if directional_only:
        ev = ev[ev["impact_direction"].astype(str).isin(["bullish", "bearish"])]
    ev = ev[ev["event_quality"] >= min_quality].copy()
    if ev.empty:
        return pd.DataFrame(columns=["datetime", "instrument", "query_quality", "news_id"])

    panel_keys = panel[["datetime", "instrument"]].drop_duplicates().copy()
    panel_keys["lo"] = panel_keys["datetime"] - pd.Timedelta(days=event_window_days)
    merged = panel_keys.merge(ev, on="instrument", how="inner")
    merged = merged[(merged["publish_date"] >= merged["lo"]) & (merged["publish_date"] <= merged["datetime"])]
    if merged.empty:
        return pd.DataFrame(columns=["datetime", "instrument", "query_quality", "news_id"])
    idx = merged.groupby(["datetime", "instrument"], sort=False)["event_quality"].idxmax()
    top = merged.loc[idx, ["datetime", "instrument", "news_id", "event_quality"]].copy()
    return top.rename(columns={"event_quality": "query_quality"}).reset_index(drop=True)


def _batched_memory_signal(
    query_df: pd.DataFrame,
    query_vectors: np.ndarray,
    memory_bank: pd.DataFrame,
    memory_vectors: np.ndarray,
    *,
    horizon: int,
    top_k: int,
    batch_size: int,
    device: str,
    min_sim: float,
) -> pd.DataFrame:
    if query_df.empty:
        return pd.DataFrame(columns=["datetime", "instrument", "memory_signal", "memory_confidence", "mean_similarity", "n_matches"])
    mem_dates = pd.to_datetime(memory_bank["publish_date"]).to_numpy(dtype="datetime64[ns]")
    rets = pd.to_numeric(memory_bank[f"realised_ret_{horizon}d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    vectors = torch.as_tensor(memory_vectors, dtype=torch.float32, device=device)
    rows = []
    q_dates = pd.to_datetime(query_df["datetime"]).to_numpy(dtype="datetime64[ns]")
    q_inst = query_df["instrument"].astype(str).to_numpy()
    q_quality = query_df["query_quality"].to_numpy(dtype=np.float32)
    q_mat = query_vectors.astype(np.float32, copy=False)

    for dt in pd.unique(q_dates):
        group_idx = np.flatnonzero(q_dates == dt)
        allow = mem_dates < dt
        allow_count = int(allow.sum())
        if allow_count <= 0:
            for row_i in group_idx:
                rows.append({
                    "datetime": pd.Timestamp(q_dates[row_i]),
                    "instrument": q_inst[row_i],
                    "memory_signal": 0.0,
                    "memory_confidence": 0.0,
                    "mean_similarity": 0.0,
                    "n_matches": 0,
                })
            continue
        mask = torch.as_tensor(allow, dtype=torch.bool, device=device)
        k = min(top_k, allow_count)
        for start in range(0, len(group_idx), batch_size):
            batch_idx = group_idx[start:start + batch_size]
            q = torch.as_tensor(q_mat[batch_idx], dtype=torch.float32, device=device)
            sims = q @ vectors.T
            sims = sims.masked_fill(~mask, float("-inf"))
            vals, idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)
            vals_batch = vals.detach().cpu().numpy()
            idx_batch = idx.detach().cpu().numpy()
            for vals_np, idx_np, row_i in zip(vals_batch, idx_batch, batch_idx):
                valid = np.isfinite(vals_np) & (vals_np >= min_sim)
                vals_np = vals_np[valid]
                idx_np = idx_np[valid]
                if len(idx_np) == 0:
                    signal = confidence = mean_sim = 0.0
                else:
                    rr = rets[idx_np]
                    weights = np.clip(vals_np, 0.0, None).astype(np.float32)
                    if float(weights.sum()) < 1e-12:
                        weights = np.ones_like(weights)
                    mean_ret = float(np.sum(rr * weights) / max(float(weights.sum()), 1e-12))
                    signs = np.sign(rr)
                    sign_consistency = abs(float(np.sum(signs * weights) / max(float(weights.sum()), 1e-12)))
                    signal = float(np.clip(np.sign(mean_ret) * sign_consistency * np.tanh(abs(mean_ret) / 0.001), -1.0, 1.0))
                    mean_sim = float(vals_np.mean())
                    confidence = float(np.clip(mean_sim * sign_consistency * q_quality[row_i], 0.0, 1.0))
                rows.append({
                    "datetime": pd.Timestamp(q_dates[row_i]),
                    "instrument": q_inst[row_i],
                    "memory_signal": signal,
                    "memory_confidence": confidence,
                    "mean_similarity": mean_sim,
                    "n_matches": int(len(idx_np)),
                })
    return pd.DataFrame(rows)


def _scale_series(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").fillna(0.0)
    std = float(vals.std(ddof=0))
    if std < 1e-12:
        return vals * 0.0
    return vals / std


def _build_overlay_panel_and_query(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    *,
    event_window_days: int,
    high_conf_threshold: float,
    directional_threshold: float,
    abnormal_z: float,
    directional_only: bool,
    price_features: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = panel[["datetime", "instrument", "target"]].drop_duplicates(["datetime", "instrument"]).copy()
    panel_keys = p[["datetime", "instrument"]].copy()
    panel_keys["lo"] = panel_keys["datetime"] - pd.Timedelta(days=event_window_days)
    ev_cols = ["news_id", "instrument", "publish_date", "event_quality", "impact_direction"]
    for col in ["event_type", "impact_horizon"]:
        if col in events.columns:
            ev_cols.append(col)
    ev = events[ev_cols].copy()
    merged = panel_keys.merge(ev, on="instrument", how="inner")
    merged = merged[(merged["publish_date"] >= merged["lo"]) & (merged["publish_date"] <= merged["datetime"])]
    if merged.empty:
        agg = pd.DataFrame(columns=["datetime", "instrument", "event_quality_max", "directional"])
        query = pd.DataFrame(columns=["datetime", "instrument", "query_quality", "news_id"])
    else:
        dirs = merged["impact_direction"].astype(str).isin(["bullish", "bearish"])
        merged["directional_hit"] = dirs & (merged["event_quality"] >= directional_threshold)
        agg = merged.groupby(["datetime", "instrument"], as_index=False).agg(
            event_quality_max=("event_quality", "max"),
            directional=("directional_hit", "max"),
        )
        qwork = merged[merged["event_quality"] >= high_conf_threshold].copy()
        if directional_only:
            qwork = qwork[qwork["impact_direction"].astype(str).isin(["bullish", "bearish"])]
        if qwork.empty:
            query = pd.DataFrame(columns=["datetime", "instrument", "query_quality", "news_id"])
        else:
            idx = qwork.groupby(["datetime", "instrument"], sort=False)["event_quality"].idxmax()
            query_cols = ["datetime", "instrument", "news_id", "event_quality"]
            for col in ["event_type", "impact_direction", "impact_horizon"]:
                if col in qwork.columns:
                    query_cols.append(col)
            query = qwork.loc[idx, query_cols].rename(
                columns={"event_quality": "query_quality"}
            ).reset_index(drop=True)
    out = p.merge(agg, on=["datetime", "instrument"], how="left")
    out["event_quality_max"] = out["event_quality_max"].fillna(0.0)
    out["event_available"] = out["event_quality_max"] > 0.0
    out["high_confidence"] = out["event_quality_max"] >= high_conf_threshold
    out["directional"] = out["directional"].eq(True)
    z = out.groupby("datetime")["target"].transform(lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 1e-12 else 0.0)
    out["abnormal"] = z.abs().fillna(0.0) >= abnormal_z
    if price_features is None:
        out["ex_ante_shock"] = False
    else:
        pf = price_features.copy()
        pf["datetime"] = pd.to_datetime(pf["datetime"]).dt.normalize()
        pf["instrument"] = pf["instrument"].astype(str)
        pf["abs_ret_1d_z"] = pf.groupby("datetime")["ret_1d"].transform(lambda s: (s.abs() - s.abs().mean()) / s.abs().std(ddof=0) if s.abs().std(ddof=0) > 1e-12 else 0.0)
        pf["vol_ratio_5_z"] = pf.groupby("datetime")["vol_ratio_5"].transform(lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 1e-12 else 0.0)
        pf["vol_20_z"] = pf.groupby("datetime")["vol_20"].transform(lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 1e-12 else 0.0)
        pf["ex_ante_shock"] = (pf["abs_ret_1d_z"].abs() >= 2.0) | (pf["vol_ratio_5_z"] >= 2.0) | (pf["vol_20_z"] >= 2.0)
        out = out.merge(pf[["datetime", "instrument", "ex_ante_shock"]], on=["datetime", "instrument"], how="left")
        out["ex_ante_shock"] = out["ex_ante_shock"].eq(True)
    out["query_high_quality"] = out[["datetime", "instrument"]].merge(
        query[["datetime", "instrument"]].drop_duplicates().assign(query_high_quality=True),
        on=["datetime", "instrument"], how="left",
    )["query_high_quality"].eq(True).to_numpy()
    out["high_quality"] = out["high_confidence"] | out["directional"] | out["ex_ante_shock"] | out["query_high_quality"]
    out["diagnostic_abnormal"] = out["abnormal"]
    out["low_quality_event"] = out["event_available"] & ~out["high_quality"]
    out["non_event"] = ~out["event_available"]
    out["all"] = True
    return out, query


def _make_overlay_predictions(
    qlib: pd.DataFrame,
    mem: pd.DataFrame,
    *,
    weights: list[float],
    gated: bool,
    high_quality_keys: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    base = qlib.merge(mem, on=["datetime", "instrument"], how="left")
    base[["memory_signal", "memory_confidence", "mean_similarity", "n_matches"]] = base[
        ["memory_signal", "memory_confidence", "mean_similarity", "n_matches"]
    ].fillna(0.0)
    base = base.merge(high_quality_keys.assign(high_quality=True), on=["datetime", "instrument"], how="left")
    base["high_quality"] = base["high_quality"].eq(True)
    q_scaled = _scale_series(base["y_pred"])
    mem_component = base["memory_signal"] * base["memory_confidence"]
    out = {}
    for w in weights:
        pred = base.copy()
        overlay = q_scaled + float(w) * mem_component
        if gated:
            pred["y_pred"] = np.where(pred["high_quality"], overlay, q_scaled)
            name = f"qlib_memory_gated_w{str(w).replace('.', 'p')}"
        else:
            pred["y_pred"] = overlay
            name = f"qlib_memory_always_w{str(w).replace('.', 'p')}"
        pred["qlib_pred_raw"] = base["y_pred"]
        pred["qlib_pred_scaled"] = q_scaled
        out[name] = pred[[
            "datetime", "instrument", "target", "y_pred", "qlib_pred_raw", "qlib_pred_scaled",
            "memory_signal", "memory_confidence", "mean_similarity", "n_matches", "high_quality",
        ]]
    q_base = base[["datetime", "instrument", "target"]].copy()
    q_base["y_pred"] = q_scaled
    out["qlib_scaled"] = q_base
    return out


def _evaluate_overlay(preds: dict[str, pd.DataFrame], bucket_panel: pd.DataFrame, backtest_cfg: dict, horizon: int) -> pd.DataFrame:
    buckets = ["all", "event_available", "high_confidence", "directional", "abnormal", "high_quality", "low_quality_event", "non_event"]
    rows = []
    for name, df in preds.items():
        for bucket in buckets:
            rows.append(_SUP.evaluate_model_on_bucket(df, bucket_panel, model_name=name, bucket_name=bucket, backtest_cfg=backtest_cfg))
    out = pd.DataFrame(rows)
    out.insert(0, "horizon", horizon)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--data-config", default="configs/data_csi300.yaml")
    ap.add_argument("--agent-config", default="configs/agent_csi300.yaml")
    ap.add_argument("--backtest-config", default="configs/backtest.yaml")
    ap.add_argument("--qlib-prediction", default="outputs/predictions/csi300/baselines/qlib_alpha158_h5_s1.parquet")
    ap.add_argument("--embeddings", default="data/processed/csi300/event_embeddings.parquet")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--min-quality", type=float, default=0.42)
    ap.add_argument("--directional-only", action="store_true")
    ap.add_argument("--min-sim", type=float, default=0.0)
    ap.add_argument("--weights", default="0.05,0.1,0.25,0.5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-days", type=int, default=None)
    args = ap.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        log.warning("cuda requested but unavailable; falling back to cpu")
        args.device = "cpu"

    data_cfg = load_yaml(args.data_config)
    agent_cfg = load_yaml(args.agent_config)
    backtest_cfg = load_yaml(args.backtest_config)
    qlib = _normalise_pred(Path(args.qlib_prediction), args.horizon)
    if args.limit_days is not None:
        days = sorted(qlib["datetime"].unique())[:args.limit_days]
        qlib = qlib[qlib["datetime"].isin(days)].copy()

    events = _prepare_events(Path(agent_cfg["paths"]["event_table"]), qlib["datetime"])
    memory_bank = pd.read_parquet(agent_cfg["paths"]["memory_bank"]).copy()
    memory_bank["publish_date"] = pd.to_datetime(memory_bank["publish_date"]).dt.normalize()
    embeddings_path = Path(args.embeddings)
    embedding_frame = _load_embedding_frame(embeddings_path)
    memory_vectors = _normalised_embedding_matrix(memory_bank["event_id"], embedding_frame)

    event_window_days = int(data_cfg.get("event_window_days", 7))
    price_features = pd.read_parquet(data_cfg["paths"]["price_features"])
    bucket_panel, query = _build_overlay_panel_and_query(
        qlib,
        events,
        event_window_days=event_window_days,
        high_conf_threshold=args.min_quality,
        directional_threshold=0.12,
        abnormal_z=1.5,
        directional_only=args.directional_only,
        price_features=price_features,
    )
    high_quality_keys = bucket_panel.loc[bucket_panel["high_quality"], ["datetime", "instrument"]].drop_duplicates()
    query_vectors = _normalised_embedding_matrix(query["news_id"], embedding_frame) if not query.empty else np.zeros((0, memory_vectors.shape[1]), dtype=np.float32)
    log.info("query rows=%d, memory rows=%d, device=%s", len(query), len(memory_bank), args.device)
    mem = _batched_memory_signal(
        query,
        query_vectors,
        memory_bank,
        memory_vectors,
        horizon=args.horizon,
        top_k=args.top_k,
        batch_size=args.batch_size,
        device=args.device,
        min_sim=args.min_sim,
    )
    weights = [float(v.strip()) for v in args.weights.split(",") if v.strip()]
    pred_map = _make_overlay_predictions(qlib, mem, weights=weights, gated=False, high_quality_keys=high_quality_keys)
    pred_map.update(_make_overlay_predictions(qlib, mem, weights=weights, gated=True, high_quality_keys=high_quality_keys))

    pred_dir = Path("outputs/predictions/csi300")
    for name, df in pred_map.items():
        if name == "qlib_scaled":
            continue
        save_parquet(df, pred_dir / f"{name}_h{args.horizon}.parquet")
    metrics = _evaluate_overlay(pred_map, bucket_panel, backtest_cfg, args.horizon)
    out_metrics = Path("outputs/metrics") / f"qlib_memory_overlay_buckets_h{args.horizon}.csv"
    ensure_dir(out_metrics)
    metrics.to_csv(out_metrics, index=False)
    log.info("wrote metrics → %s", out_metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

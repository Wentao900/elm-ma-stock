"""
scripts/23_run_residual_memory_overlay.py

Orthogonal Event-Lag Memory: retrieve historical event analogues, but aggregate
Qlib-residual returns rather than raw realised returns.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pandas.tseries.offsets import BDay

from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

ROOT = Path(__file__).resolve().parent
_SUP_SPEC = importlib.util.spec_from_file_location("_event_alpha_supplement", ROOT / "21_run_event_alpha_supplement.py")
_SUP = importlib.util.module_from_spec(_SUP_SPEC)
_SUP_SPEC.loader.exec_module(_SUP)  # type: ignore[union-attr]
_OV_SPEC = importlib.util.spec_from_file_location("_qlib_memory_overlay", ROOT / "22_run_qlib_memory_overlay.py")
_OV = importlib.util.module_from_spec(_OV_SPEC)
_OV_SPEC.loader.exec_module(_OV)  # type: ignore[union-attr]

log = get_logger("scripts.23_run_residual_memory_overlay")


def _normalise_pred(path: Path, horizon: int) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    tgt = f"target_ret_{horizon}d"
    if "target" not in df.columns:
        df = df.rename(columns={tgt: "target"})
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df["y_pred"] = pd.to_numeric(df["y_pred"], errors="coerce")
    return df[["datetime", "instrument", "target", "y_pred"]].dropna().drop_duplicates(["datetime", "instrument"], keep="last")


def _attach_residual_targets(memory_bank: pd.DataFrame, qlib_history: pd.DataFrame, horizon: int) -> pd.DataFrame:
    mem = memory_bank.copy()
    mem["anchor_date"] = pd.to_datetime(mem["anchor_date"]).dt.normalize()
    mem["instrument"] = mem["instrument"].astype(str)
    q = qlib_history.copy()
    q["residual_ret"] = q["target"] - q["y_pred"]
    q = q[["datetime", "instrument", "residual_ret"]]
    out = mem.merge(q, left_on=["anchor_date", "instrument"], right_on=["datetime", "instrument"], how="inner")
    out = out.drop(columns=["datetime"])
    out["residual_ret"] = pd.to_numeric(out["residual_ret"], errors="coerce")
    out = out.dropna(subset=["residual_ret"]).reset_index(drop=True)
    out["outcome_available_date"] = out["anchor_date"] + BDay(horizon)
    return out


def _batched_residual_memory(
    query_df: pd.DataFrame,
    query_vectors: np.ndarray,
    memory_bank: pd.DataFrame,
    memory_vectors: np.ndarray,
    *,
    top_k: int,
    batch_size: int,
    device: str,
    min_sim: float,
) -> pd.DataFrame:
    if query_df.empty or memory_bank.empty:
        return pd.DataFrame(columns=[
            "datetime", "instrument", "memory_residual", "memory_confidence", "mean_similarity",
            "n_matches", "residual_tstat", "residual_effective_n", "residual_significant",
            "event_type", "impact_direction", "impact_horizon",
            "min_memory_outcome_available_date", "max_memory_outcome_available_date",
        ])
    available_dates = pd.to_datetime(memory_bank["outcome_available_date"]).to_numpy(dtype="datetime64[ns]")
    residuals = memory_bank["residual_ret"].to_numpy(dtype=np.float32)
    vectors = torch.as_tensor(memory_vectors, dtype=torch.float32, device=device)
    q_dates = pd.to_datetime(query_df["datetime"]).to_numpy(dtype="datetime64[ns]")
    q_inst = query_df["instrument"].astype(str).to_numpy()
    q_quality = query_df["query_quality"].to_numpy(dtype=np.float32)
    q_event_type = query_df.get("event_type", pd.Series("unknown", index=query_df.index)).fillna("unknown").astype(str).to_numpy()
    q_impact_direction = query_df.get("impact_direction", pd.Series("unknown", index=query_df.index)).fillna("unknown").astype(str).to_numpy()
    q_impact_horizon = query_df.get("impact_horizon", pd.Series("unknown", index=query_df.index)).fillna("unknown").astype(str).to_numpy()
    q_mat = query_vectors.astype(np.float32, copy=False)
    rows = []
    for dt in pd.unique(q_dates):
        group_idx = np.flatnonzero(q_dates == dt)
        allow = available_dates < dt
        allow_count = int(allow.sum())
        if allow_count <= 0:
            for row_i in group_idx:
                rows.append({"datetime": pd.Timestamp(q_dates[row_i]), "instrument": q_inst[row_i],
                             "memory_residual": 0.0, "memory_confidence": 0.0,
                             "mean_similarity": 0.0, "n_matches": 0,
                             "residual_tstat": 0.0, "residual_effective_n": 0.0,
                             "residual_significant": False,
                             "event_type": q_event_type[row_i],
                             "impact_direction": q_impact_direction[row_i],
                             "impact_horizon": q_impact_horizon[row_i],
                             "min_memory_outcome_available_date": pd.NaT,
                             "max_memory_outcome_available_date": pd.NaT})
            continue
        mask = torch.as_tensor(allow, dtype=torch.bool, device=device)
        k = min(top_k, allow_count)
        for start in range(0, len(group_idx), batch_size):
            batch_idx = group_idx[start:start + batch_size]
            q = torch.as_tensor(q_mat[batch_idx], dtype=torch.float32, device=device)
            sims = (q @ vectors.T).masked_fill(~mask, float("-inf"))
            vals, idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)
            vals_batch = vals.detach().cpu().numpy()
            idx_batch = idx.detach().cpu().numpy()
            for vals_np, idx_np, row_i in zip(vals_batch, idx_batch, batch_idx):
                valid = np.isfinite(vals_np) & (vals_np >= min_sim)
                vals_np = vals_np[valid]
                idx_np = idx_np[valid]
                if len(idx_np) == 0:
                    pred = conf = mean_sim = tstat = effective_n = 0.0
                    significant = False
                    min_outcome_date = pd.NaT
                    max_outcome_date = pd.NaT
                else:
                    rr = residuals[idx_np]
                    selected_dates = pd.to_datetime(available_dates[idx_np])
                    min_outcome_date = selected_dates.min()
                    max_outcome_date = selected_dates.max()
                    weights = np.clip(vals_np, 0.0, None).astype(np.float32)
                    if float(weights.sum()) < 1e-12:
                        weights = np.ones_like(weights)
                    weight_sum = max(float(weights.sum()), 1e-12)
                    norm_w = weights / weight_sum
                    pred = float(np.sum(rr * norm_w))
                    centred = rr - pred
                    weighted_var = float(np.sum(norm_w * centred * centred))
                    effective_n = float(1.0 / max(float(np.sum(norm_w * norm_w)), 1e-12))
                    se = float(np.sqrt(max(weighted_var, 0.0) / max(effective_n, 1.0)))
                    tstat = float(pred / se) if se > 1e-12 else 0.0
                    significant = bool(effective_n >= 5.0 and abs(tstat) >= 1.96)
                    sign_consistency = abs(float(np.sum(np.sign(rr) * norm_w)))
                    mean_sim = float(vals_np.mean())
                    conf = float(np.clip(mean_sim * sign_consistency * q_quality[row_i], 0.0, 1.0))
                rows.append({"datetime": pd.Timestamp(q_dates[row_i]), "instrument": q_inst[row_i],
                             "memory_residual": pred, "memory_confidence": conf,
                             "mean_similarity": mean_sim, "n_matches": int(len(idx_np)),
                             "residual_tstat": tstat, "residual_effective_n": effective_n,
                             "residual_significant": significant,
                             "event_type": q_event_type[row_i],
                             "impact_direction": q_impact_direction[row_i],
                             "impact_horizon": q_impact_horizon[row_i],
                             "min_memory_outcome_available_date": min_outcome_date,
                             "max_memory_outcome_available_date": max_outcome_date})
    return pd.DataFrame(rows)


def _daily_zscore(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").fillna(0.0)
    std = float(vals.std(ddof=0))
    if std < 1e-12:
        return vals * 0.0
    return (vals - float(vals.mean())) / std


def _daily_rank_score(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").fillna(0.0)
    if vals.nunique(dropna=False) <= 1:
        return vals * 0.0
    return vals.rank(method="average", pct=True) * 2.0 - 1.0


def reliable_activation_rule(df: pd.DataFrame) -> pd.Series:
    allowed_event = ~df["event_type"].isin(["risk_event", "other", "unknown"])
    allowed_horizon = df["impact_horizon"].isin(["mid_4_10d", "short_1_3d", "intraday"])
    preferred_lag = df["impact_horizon"].eq("mid_4_10d") | df["event_type"].isin(["earnings", "litigation"])
    strong_evidence = (pd.to_numeric(df["residual_tstat"], errors="coerce").abs() >= 2.5) | (pd.to_numeric(df["memory_confidence"], errors="coerce") >= 0.30)
    return df["high_quality"].eq(True) & df["residual_significant"].eq(True) & allowed_event & allowed_horizon & preferred_lag & strong_evidence


def semantic_activation_rule(df: pd.DataFrame) -> pd.Series:
    allowed_event = ~df["event_type"].isin(["risk_event", "other", "unknown"])
    allowed_horizon = df["impact_horizon"].isin(["mid_4_10d", "short_1_3d", "intraday"])
    return df["high_quality"].eq(True) & allowed_event & allowed_horizon


def _add_rank_overlay(base: pd.DataFrame, activated: pd.Series) -> pd.DataFrame:
    out = base.copy()
    out["activated"] = activated.eq(True)
    out["qlib_rank_score"] = out.groupby("datetime")["y_pred"].transform(_daily_zscore)
    out["memory_rank_score"] = out.groupby("datetime")["memory_residual"].transform(_daily_rank_score)
    out["y_pred"] = out["qlib_rank_score"] + np.where(out["activated"], out["memory_rank_score"], 0.0)
    out["qlib_pred"] = out["qlib_rank_score"]
    return out


def _make_predictions(qlib: pd.DataFrame, residual: pd.DataFrame, high_quality_keys: pd.DataFrame) -> dict[str, pd.DataFrame]:
    base = qlib.merge(residual, on=["datetime", "instrument"], how="left")
    numeric_cols = ["memory_residual", "memory_confidence", "mean_similarity", "n_matches", "residual_tstat", "residual_effective_n"]
    base[numeric_cols] = base[numeric_cols].fillna(0.0)
    for col in ["min_memory_outcome_available_date", "max_memory_outcome_available_date"]:
        if col not in base.columns:
            base[col] = pd.NaT
        base[col] = pd.to_datetime(base[col], errors="coerce")
    for col in ["event_type", "impact_direction", "impact_horizon"]:
        if col not in base.columns:
            base[col] = "unknown"
        base[col] = base[col].fillna("unknown").astype(str)
    base["residual_significant"] = base["residual_significant"].eq(True)
    base = base.merge(high_quality_keys.assign(high_quality=True), on=["datetime", "instrument"], how="left")
    base["high_quality"] = base["high_quality"].eq(True)

    qlib_base = base[["datetime", "instrument", "target", "y_pred"]].copy()
    qlib_base = qlib_base.rename(columns={"y_pred": "y_pred"})

    pred = base.copy()
    pred["y_pred"] = pred["y_pred"] + pred["memory_residual"]
    pred["qlib_pred"] = base["y_pred"]

    gated = base.copy()
    gated["y_pred"] = np.where(gated["high_quality"], gated["y_pred"] + gated["memory_residual"], gated["y_pred"])
    gated["qlib_pred"] = base["y_pred"]

    significant = base.copy()
    significant["activated"] = significant["high_quality"] & significant["residual_significant"]
    significant["y_pred"] = np.where(
        significant["activated"],
        significant["y_pred"] + significant["memory_residual"],
        significant["y_pred"],
    )
    significant["qlib_pred"] = base["y_pred"]

    rank_no_gate = _add_rank_overlay(base, base["n_matches"] > 0)
    rank_stat = _add_rank_overlay(base, base["residual_significant"])
    rank_semantic = _add_rank_overlay(base, semantic_activation_rule(base))
    rank_overlay = _add_rank_overlay(base, base["high_quality"] & base["residual_significant"])
    reliable = _add_rank_overlay(base, reliable_activation_rule(base))

    cols = [
        "datetime", "instrument", "target", "y_pred", "qlib_pred", "memory_residual",
        "memory_confidence", "mean_similarity", "n_matches", "high_quality",
        "residual_tstat", "residual_effective_n", "residual_significant", "activated",
        "event_type", "impact_direction", "impact_horizon",
        "min_memory_outcome_available_date", "max_memory_outcome_available_date",
    ]
    base_cols = [c for c in cols if c != "activated"]
    return {
        "qlib_backbone": qlib_base,
        "residual_memory_overlay": pred[base_cols],
        "residual_memory_gated": gated[base_cols],
        "residual_memory_significant": significant[cols],
        "residual_memory_rank_no_gate": rank_no_gate[cols],
        "residual_memory_rank_stat_gate_only": rank_stat[cols],
        "residual_memory_rank_semantic_gate_only": rank_semantic[cols],
        "residual_memory_rank_overlay": rank_overlay[cols],
        "residual_memory_rank_reliable": reliable[cols],
    }


def _event_type_mean_residual(query: pd.DataFrame, memory_bank: pd.DataFrame) -> pd.DataFrame:
    if query.empty or memory_bank.empty:
        return pd.DataFrame(columns=["datetime", "instrument", "memory_residual", "memory_confidence", "mean_similarity", "n_matches", "residual_tstat", "residual_effective_n", "residual_significant", "event_type", "impact_direction", "impact_horizon", "min_memory_outcome_available_date", "max_memory_outcome_available_date"])
    mem = memory_bank.copy()
    if "event_type" not in mem.columns:
        mem["event_type"] = "unknown"
    mem["event_type"] = mem["event_type"].fillna("unknown").astype(str)
    mem_dates = pd.to_datetime(mem["outcome_available_date"])
    rows = []
    for row in query.itertuples(index=False):
        dt = pd.Timestamp(row.datetime)
        event_type = str(getattr(row, "event_type", "unknown") or "unknown")
        eligible = mem[(mem_dates < dt) & (mem["event_type"] == event_type)]
        if eligible.empty:
            pred = tstat = effective_n = 0.0
            significant = False
            min_date = max_date = pd.NaT
        else:
            rr = pd.to_numeric(eligible["residual_ret"], errors="coerce").dropna()
            pred = float(rr.mean()) if not rr.empty else 0.0
            effective_n = float(len(rr))
            se = float(rr.std(ddof=1) / np.sqrt(len(rr))) if len(rr) > 1 else 0.0
            tstat = float(pred / se) if se > 1e-12 else 0.0
            significant = bool(effective_n >= 5.0 and abs(tstat) >= 1.96)
            min_date = pd.to_datetime(eligible["outcome_available_date"]).min()
            max_date = pd.to_datetime(eligible["outcome_available_date"]).max()
        rows.append({
            "datetime": dt,
            "instrument": str(getattr(row, "instrument")),
            "memory_residual": pred,
            "memory_confidence": min(1.0, effective_n / 20.0),
            "mean_similarity": 1.0 if effective_n > 0 else 0.0,
            "n_matches": int(effective_n),
            "residual_tstat": tstat,
            "residual_effective_n": effective_n,
            "residual_significant": significant,
            "event_type": event_type,
            "impact_direction": str(getattr(row, "impact_direction", "unknown") or "unknown"),
            "impact_horizon": str(getattr(row, "impact_horizon", "unknown") or "unknown"),
            "min_memory_outcome_available_date": min_date,
            "max_memory_outcome_available_date": max_date,
        })
    return pd.DataFrame(rows)


def _metric_value(metrics: pd.DataFrame, model: str, bucket: str, col: str) -> float:
    row = metrics[(metrics["model"] == model) & (metrics["bucket"] == bucket)]
    if row.empty or col not in row.columns:
        return float("nan")
    return float(row.iloc[0][col])


def _make_significant_diagnostics(pred_map: dict[str, pd.DataFrame], bucket_panel: pd.DataFrame, metrics: pd.DataFrame, horizon: int) -> pd.DataFrame:
    buckets = ["all", "event_available", "high_confidence", "directional", "abnormal", "high_quality", "low_quality_event", "non_event"]
    rows = []
    diagnostic_models = [
        "residual_memory_significant",
        "residual_memory_rank_no_gate",
        "residual_memory_rank_stat_gate_only",
        "residual_memory_rank_semantic_gate_only",
        "residual_memory_rank_overlay",
        "residual_memory_rank_reliable",
        "residual_memory_event_type_mean",
        "residual_memory_random_embedding",
    ]
    for model_name in diagnostic_models:
        if model_name not in pred_map or "activated" not in pred_map[model_name].columns:
            continue
        sig = pred_map[model_name].copy()
        for bucket in buckets:
            keys = bucket_panel.loc[bucket_panel[bucket], ["datetime", "instrument"]]
            df = keys.merge(sig, on=["datetime", "instrument"], how="inner")
            n = len(df)
            activated = df["activated"].eq(True) if n else pd.Series(dtype=bool)
            active_df = df.loc[activated]
            qlib_ic = _metric_value(metrics, "qlib_backbone", bucket, "ic_cs")
            sig_ic = _metric_value(metrics, model_name, bucket, "ic_cs")
            qlib_rank_ic = _metric_value(metrics, "qlib_backbone", bucket, "rank_ic")
            sig_rank_ic = _metric_value(metrics, model_name, bucket, "rank_ic")
            qlib_ls = _metric_value(metrics, "qlib_backbone", bucket, "ls_alpha_sharpe")
            sig_ls = _metric_value(metrics, model_name, bucket, "ls_alpha_sharpe")
            rows.append({
                "horizon": horizon,
                "model": model_name,
                "bucket": bucket,
                "n": n,
                "activated_n": int(activated.sum()) if n else 0,
                "activation_rate": float(activated.mean()) if n else 0.0,
                "mean_abs_memory_residual": float(df["memory_residual"].abs().mean()) if n else float("nan"),
                "mean_abs_applied_delta": float((df["y_pred"] - df["qlib_pred"]).abs().mean()) if n else float("nan"),
                "active_mean_abs_delta": float((active_df["y_pred"] - active_df["qlib_pred"]).abs().mean()) if not active_df.empty else 0.0,
                "active_mean_abs_tstat": float(active_df["residual_tstat"].abs().mean()) if not active_df.empty else 0.0,
                "active_mean_effective_n": float(active_df["residual_effective_n"].mean()) if not active_df.empty else 0.0,
                "active_mean_similarity": float(active_df["mean_similarity"].mean()) if not active_df.empty else 0.0,
                "active_mean_n_matches": float(active_df["n_matches"].mean()) if not active_df.empty else 0.0,
                "qlib_ic_cs": qlib_ic,
                "significant_ic_cs": sig_ic,
                "delta_ic_cs": sig_ic - qlib_ic,
                "qlib_rank_ic": qlib_rank_ic,
                "significant_rank_ic": sig_rank_ic,
                "delta_rank_ic": sig_rank_ic - qlib_rank_ic,
                "qlib_ls_alpha_sharpe": qlib_ls,
                "significant_ls_alpha_sharpe": sig_ls,
                "delta_ls_alpha_sharpe": sig_ls - qlib_ls,
            })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--data-config", default="configs/data_csi300.yaml")
    ap.add_argument("--agent-config", default="configs/agent_csi300.yaml")
    ap.add_argument("--backtest-config", default="configs/backtest.yaml")
    ap.add_argument("--qlib-prediction", default="outputs/predictions/csi300/baselines/qlib_alpha158_h5_s1.parquet")
    ap.add_argument("--qlib-history", default="outputs/predictions/csi300/multiyear/qlib_alpha158_h5_s1_2021_2024.parquet")
    ap.add_argument("--embeddings", default="data/processed/csi300/event_embeddings.parquet")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--min-quality", type=float, default=0.42)
    ap.add_argument("--directional-only", action="store_true")
    ap.add_argument("--min-sim", type=float, default=0.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-days", type=int, default=None)
    ap.add_argument("--output-tag", default="")
    ap.add_argument("--variants", default="all", help="comma-separated variant names or 'all'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--memory-mode", choices=["expanding", "frozen"], default="expanding")
    ap.add_argument("--memory-cutoff", default="2023-12-31")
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
    qlib_history = _normalise_pred(Path(args.qlib_history), args.horizon)
    events = _OV._prepare_events(Path(agent_cfg["paths"]["event_table"]))
    raw_memory = pd.read_parquet(agent_cfg["paths"]["memory_bank"]).copy()
    memory_bank = _attach_residual_targets(raw_memory, qlib_history, args.horizon)
    if args.memory_mode == "frozen":
        cutoff = pd.Timestamp(args.memory_cutoff)
        memory_bank = memory_bank[pd.to_datetime(memory_bank["outcome_available_date"]) <= cutoff].copy()
    embedding_frame = _OV._load_embedding_frame(Path(args.embeddings))
    memory_vectors = _OV._normalised_embedding_matrix(memory_bank["event_id"], embedding_frame)

    event_window_days = int(data_cfg.get("event_window_days", 7))
    price_features = pd.read_parquet(data_cfg["paths"]["price_features"])
    bucket_panel, query = _OV._build_overlay_panel_and_query(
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
    query_vectors = _OV._normalised_embedding_matrix(query["news_id"], embedding_frame) if not query.empty else np.zeros((0, memory_vectors.shape[1]), dtype=np.float32)
    log.info("query rows=%d, residual memory rows=%d, device=%s", len(query), len(memory_bank), args.device)
    residual = _batched_residual_memory(
        query,
        query_vectors,
        memory_bank,
        memory_vectors,
        top_k=args.top_k,
        batch_size=args.batch_size,
        device=args.device,
        min_sim=args.min_sim,
    )
    pred_map = _make_predictions(qlib, residual, high_quality_keys)

    event_type_residual = _event_type_mean_residual(query, memory_bank)
    pred_map["residual_memory_event_type_mean"] = _make_predictions(qlib, event_type_residual, high_quality_keys)["residual_memory_rank_no_gate"]

    rng = np.random.default_rng(args.seed)
    random_query_vectors = query_vectors.copy()
    if len(random_query_vectors) > 1:
        random_query_vectors = random_query_vectors[rng.permutation(len(random_query_vectors))]
    elif len(random_query_vectors) == 1:
        random_query_vectors = rng.normal(size=random_query_vectors.shape).astype(np.float32)
        norm = np.linalg.norm(random_query_vectors, axis=1, keepdims=True)
        random_query_vectors = random_query_vectors / np.maximum(norm, 1e-12)
    random_residual = _batched_residual_memory(
        query,
        random_query_vectors,
        memory_bank,
        memory_vectors,
        top_k=args.top_k,
        batch_size=args.batch_size,
        device=args.device,
        min_sim=args.min_sim,
    )
    pred_map["residual_memory_random_embedding"] = _make_predictions(qlib, random_residual, high_quality_keys)["residual_memory_rank_reliable"]

    if args.variants != "all":
        keep = {v.strip() for v in args.variants.split(",") if v.strip()}
        keep.add("qlib_backbone")
        pred_map = {k: v for k, v in pred_map.items() if k in keep}
    tag = f"_{args.output_tag}" if args.output_tag else ""
    pred_dir = Path("outputs/predictions/csi300")
    for name, df in pred_map.items():
        if name == "qlib_backbone":
            continue
        save_parquet(df, pred_dir / f"{name}_h{args.horizon}{tag}.parquet")
    metrics = _OV._evaluate_overlay(pred_map, bucket_panel, backtest_cfg, args.horizon)
    out_metrics = Path("outputs/metrics") / f"residual_memory_overlay_buckets_h{args.horizon}{tag}.csv"
    ensure_dir(out_metrics)
    metrics.to_csv(out_metrics, index=False)
    log.info("wrote metrics → %s", out_metrics)

    diagnostics = _make_significant_diagnostics(pred_map, bucket_panel, metrics, args.horizon)
    out_diag = Path("outputs/metrics") / f"residual_memory_significance_diagnostics_h{args.horizon}{tag}.csv"
    ensure_dir(out_diag)
    diagnostics.to_csv(out_diag, index=False)
    log.info("wrote diagnostics → %s", out_diag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

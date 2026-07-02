from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from src.memory.learned_retrieval import LearnedCaseRetriever, build_query_case_pair_frame, train_learned_case_retriever


@dataclass
class CounterfactualCaseViews:
    support: pd.DataFrame
    contradict: pd.DataFrame
    control: pd.DataFrame
    feature_summary: dict[str, float]


def default_counterfactual_feature_columns(panel: pd.DataFrame, feature_cols: list[str] | None = None) -> list[str]:
    preferred = [
        "ret_1d",
        "ret_5d",
        "ret_20d",
        "vol_20",
        "rsi",
        "close_over_ma_5",
        "close_over_ma_20",
        "macd",
        "macd_hist",
        "high_low_range",
    ]
    cols = [c for c in preferred if c in panel.columns]
    if cols:
        return cols
    feature_cols = feature_cols or []
    return [c for c in feature_cols if c in panel.columns][:12]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _prepare_feature_matrix(df: pd.DataFrame, key_cols: list[str]) -> np.ndarray:
    mat = df[key_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    if mat.size == 0:
        return np.zeros((len(df), 0), dtype=float)
    std = mat.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mat / std.reshape(1, -1)


def _infer_regime_code(row: pd.Series) -> float:
    ret_20d = float(pd.to_numeric(pd.Series([row.get("ret_20d", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
    vol_20 = float(pd.to_numeric(pd.Series([row.get("vol_20", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
    rsi = float(pd.to_numeric(pd.Series([row.get("rsi", 50.0)]), errors="coerce").fillna(50.0).iloc[0])
    trend = 1 if ret_20d > 0.02 else -1 if ret_20d < -0.02 else 0
    vol = 1 if vol_20 > 0.25 else 0
    momentum = 1 if rsi > 55.0 else -1 if rsi < 45.0 else 0
    return float((trend + 1) * 3 + vol * 2 + (momentum + 1)) / 10.0


def _topk_cases(
    memory: pd.DataFrame,
    query_vec: np.ndarray,
    key_cols: list[str],
    top_k: int,
    *,
    diversity_weight: float = 0.20,
    recency_decay_days: float = 120.0,
    query_datetime: pd.Timestamp | None = None,
    query_regime_code: float | None = None,
    learned_retriever: LearnedCaseRetriever | None = None,
    query_row: pd.Series | None = None,
    horizon: int = 5,
    fast_mode: bool = False,
) -> pd.DataFrame:
    if memory.empty:
        return memory.copy()
    mem_vecs = _prepare_feature_matrix(memory, key_cols)
    if mem_vecs.size == 0 or query_vec.size == 0:
        sims = np.zeros(len(memory), dtype=float)
    else:
        mem_norm = np.linalg.norm(mem_vecs, axis=1)
        query_norm = float(np.linalg.norm(query_vec))
        denom = np.clip(mem_norm * max(query_norm, 1e-9), 1e-9, None)
        sims = np.clip((mem_vecs @ query_vec) / denom, -1.0, 1.0)
    work = memory.copy()
    work["cf_similarity"] = sims
    if query_datetime is not None and "datetime" in work.columns:
        matched_dt = pd.to_datetime(work["datetime"], errors="coerce")
        age_days = (pd.Timestamp(query_datetime) - matched_dt).dt.days.clip(lower=0).fillna(0.0).to_numpy(dtype=float)
        recency_bonus = np.exp(-age_days / max(float(recency_decay_days), 1.0))
    else:
        recency_bonus = np.ones(len(work), dtype=float)
    if query_regime_code is not None:
        ret_20d = pd.to_numeric(work.get("ret_20d", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        vol_20 = pd.to_numeric(work.get("vol_20", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        rsi = pd.to_numeric(work.get("rsi", pd.Series(50.0, index=work.index)), errors="coerce").fillna(50.0).to_numpy(dtype=float)
        trend = np.where(ret_20d > 0.02, 1.0, np.where(ret_20d < -0.02, -1.0, 0.0))
        vol = (vol_20 > 0.25).astype(float)
        momentum = np.where(rsi > 55.0, 1.0, np.where(rsi < 45.0, -1.0, 0.0))
        regime_codes = ((trend + 1.0) * 3.0 + vol * 2.0 + (momentum + 1.0)) / 10.0
        regime_bonus = 1.0 - np.clip(np.abs(regime_codes - float(query_regime_code)), 0.0, 1.0)
    else:
        regime_bonus = np.ones(len(work), dtype=float)
    candidate_score = sims + 0.10 * recency_bonus + 0.10 * regime_bonus
    if learned_retriever is not None and query_row is not None:
        pair_df = build_query_case_pair_frame(query_row, work, key_cols=key_cols, horizon=horizon)
        if not pair_df.empty:
            learned_score = learned_retriever.score_pairs(pair_df)
            candidate_score = 0.35 * candidate_score + 0.65 * learned_score
    k = min(max(1, int(top_k)), len(work))
    if k >= len(work):
        idx = np.argsort(-candidate_score)
        return work.iloc[idx].reset_index(drop=True)
    if fast_mode:
        idx = np.argpartition(-candidate_score, kth=k - 1)[:k]
        idx = idx[np.argsort(-candidate_score[idx])]
        return work.iloc[idx].reset_index(drop=True)
    selected: list[int] = []
    remaining = list(np.argsort(-candidate_score))
    while remaining and len(selected) < k:
        best_idx = None
        best_score = -float("inf")
        for idx in remaining[: max(4 * k, 32)]:
            if not selected:
                score = float(candidate_score[idx])
            else:
                redundancy = max(_cosine(mem_vecs[idx], mem_vecs[j]) for j in selected)
                score = float((1.0 - diversity_weight) * candidate_score[idx] - diversity_weight * redundancy)
            if score > best_score:
                best_score = score
                best_idx = idx
        assert best_idx is not None
        selected.append(best_idx)
        remaining.remove(best_idx)
    selected = sorted(selected, key=lambda i: candidate_score[i], reverse=True)
    return work.iloc[selected].reset_index(drop=True)


def _history_bucket_indices(
    work: pd.DataFrame,
) -> tuple[np.ndarray, dict[tuple[str, str], np.ndarray], dict[str, np.ndarray]]:
    dt_arr = pd.to_datetime(work["datetime"], errors="coerce").to_numpy()
    event_arr = work.get("event_type", pd.Series("unknown", index=work.index)).fillna("unknown").astype(str).to_numpy()
    dir_arr = work.get("impact_direction", pd.Series("unknown", index=work.index)).fillna("unknown").astype(str).to_numpy()
    pair_buckets: dict[tuple[str, str], list[int]] = {}
    event_buckets: dict[str, list[int]] = {}
    for i, (ev, dr) in enumerate(zip(event_arr, dir_arr)):
        pair_buckets.setdefault((ev, dr), []).append(i)
        event_buckets.setdefault(ev, []).append(i)
    pair_idx = {k: np.asarray(v, dtype=np.int64) for k, v in pair_buckets.items()}
    event_idx = {k: np.asarray(v, dtype=np.int64) for k, v in event_buckets.items()}
    return dt_arr, pair_idx, event_idx


def summarize_case_view(matches: pd.DataFrame, horizon: int) -> dict[str, float]:
    if matches.empty:
        return {"signal": 0.0, "confidence": 0.0, "mean_return": 0.0, "n": 0.0, "mean_similarity": 0.0}
    target_col = f"target_ret_{horizon}d" if f"target_ret_{horizon}d" in matches.columns else "target"
    if target_col not in matches.columns:
        target_col = "realised_ret_5d" if "realised_ret_5d" in matches.columns else None
    if target_col is None:
        vals = np.zeros(len(matches), dtype=float)
    else:
        vals = pd.to_numeric(matches[target_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    sims = pd.to_numeric(matches.get("cf_similarity", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    weights = np.clip(sims, 0.0, None)
    if float(weights.sum()) < 1e-12:
        weights = np.ones_like(vals)
    weights = weights / np.clip(weights.sum(), 1e-12, None)
    mean_val = float(np.sum(vals * weights))
    sign_consistency = float(abs(np.sum(np.sign(vals) * weights)))
    signal = float(np.clip(np.tanh(mean_val / max(np.std(vals) if len(vals) > 1 else abs(mean_val) + 1e-6, 1e-6)) * sign_consistency, -1.0, 1.0))
    confidence = float(np.clip(np.tanh(len(matches) / 20.0) * sign_consistency * max(float(np.mean(np.clip(sims, 0.0, 1.0))), 0.0), 0.0, 1.0))
    return {
        "signal": signal,
        "confidence": confidence,
        "mean_return": mean_val,
        "n": float(len(matches)),
        "mean_similarity": float(np.mean(sims)) if len(sims) else 0.0,
    }


def _select_case_rows_from_indices(
    work: pd.DataFrame,
    candidate_idx: np.ndarray,
    *,
    key_mat: np.ndarray,
    query_vec: np.ndarray,
    regime_arr: np.ndarray,
    query_regime: float,
    dt_arr: np.ndarray,
    query_dt: np.datetime64,
    top_k: int,
    fast_mode: bool,
) -> pd.DataFrame:
    if candidate_idx.size == 0:
        return work.iloc[0:0].copy()
    if key_mat.size == 0 or query_vec.size == 0:
        sims = np.zeros(candidate_idx.size, dtype=float)
    else:
        cand_vecs = key_mat[candidate_idx]
        cand_norm = np.linalg.norm(cand_vecs, axis=1)
        query_norm = float(np.linalg.norm(query_vec))
        denom = np.clip(cand_norm * max(query_norm, 1e-9), 1e-9, None)
        sims = np.clip((cand_vecs @ query_vec) / denom, -1.0, 1.0)
    age_days = np.clip((pd.Timestamp(query_dt) - pd.to_datetime(dt_arr[candidate_idx], errors="coerce")).days, 0, None).astype(float)
    recency_bonus = np.exp(-age_days / 120.0)
    regime_bonus = 1.0 - np.clip(np.abs(regime_arr[candidate_idx] - float(query_regime)), 0.0, 1.0)
    candidate_score = sims + 0.10 * recency_bonus + 0.10 * regime_bonus
    k = min(max(1, int(top_k)), candidate_idx.size)
    if k >= candidate_idx.size:
        local_idx = np.argsort(-candidate_score)
    elif fast_mode:
        local_idx = np.argpartition(-candidate_score, kth=k - 1)[:k]
        local_idx = local_idx[np.argsort(-candidate_score[local_idx])]
    else:
        selected: list[int] = []
        remaining = list(np.argsort(-candidate_score))
        cand_vecs = key_mat[candidate_idx]
        while remaining and len(selected) < k:
            best_idx = None
            best_score = -float("inf")
            for idx in remaining[: max(4 * k, 32)]:
                if not selected:
                    score = float(candidate_score[idx])
                else:
                    redundancy = max(_cosine(cand_vecs[idx], cand_vecs[j]) for j in selected)
                    score = float(0.8 * candidate_score[idx] - 0.2 * redundancy)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            assert best_idx is not None
            selected.append(best_idx)
            remaining.remove(best_idx)
        local_idx = np.asarray(sorted(selected, key=lambda i: candidate_score[i], reverse=True), dtype=np.int64)
    chosen_idx = candidate_idx[local_idx]
    out = work.iloc[chosen_idx].copy().reset_index(drop=True)
    out["cf_similarity"] = sims[local_idx]
    return out


def _batch_select_case_indices(
    candidate_idx: np.ndarray,
    *,
    key_mat: np.ndarray,
    query_idx: np.ndarray,
    regime_arr: np.ndarray,
    dt_arr: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if query_idx.size == 0 or candidate_idx.size == 0:
        return (
            np.full((query_idx.size, top_k), -1, dtype=np.int64),
            np.zeros((query_idx.size, top_k), dtype=float),
        )
    query_vecs = key_mat[query_idx]
    cand_vecs = key_mat[candidate_idx]
    if query_vecs.size == 0 or cand_vecs.size == 0:
        score = np.zeros((query_idx.size, candidate_idx.size), dtype=float)
    else:
        q_norm = np.linalg.norm(query_vecs, axis=1, keepdims=True)
        c_norm = np.linalg.norm(cand_vecs, axis=1, keepdims=True).T
        denom = np.clip(q_norm * c_norm, 1e-9, None)
        sims = np.clip((query_vecs @ cand_vecs.T) / denom, -1.0, 1.0)
        q_dt = pd.to_datetime(dt_arr[query_idx], errors="coerce").to_numpy()
        c_dt = pd.to_datetime(dt_arr[candidate_idx], errors="coerce").to_numpy()
        age_days = (q_dt[:, None] - c_dt[None, :]).astype("timedelta64[D]").astype(float)
        age_days = np.clip(age_days, 0.0, None)
        recency_bonus = np.exp(-age_days / 120.0)
        regime_bonus = 1.0 - np.clip(np.abs(regime_arr[query_idx][:, None] - regime_arr[candidate_idx][None, :]), 0.0, 1.0)
        score = sims + 0.10 * recency_bonus + 0.10 * regime_bonus
    k = min(max(1, int(top_k)), candidate_idx.size)
    top_local = np.argpartition(-score, kth=k - 1, axis=1)[:, :k]
    top_score = np.take_along_axis(score, top_local, axis=1)
    order = np.argsort(-top_score, axis=1)
    top_local = np.take_along_axis(top_local, order, axis=1)
    top_score = np.take_along_axis(top_score, order, axis=1)
    chosen_idx = candidate_idx[top_local]
    if k < int(top_k):
        pad_idx = np.full((query_idx.size, int(top_k) - k), -1, dtype=np.int64)
        pad_score = np.zeros((query_idx.size, int(top_k) - k), dtype=float)
        chosen_idx = np.concatenate([chosen_idx, pad_idx], axis=1)
        top_score = np.concatenate([top_score, pad_score], axis=1)
    return chosen_idx, top_score


def retrieve_counterfactual_case_views(
    query_row: pd.Series,
    history_panel: pd.DataFrame,
    *,
    key_cols: list[str],
    top_k: int = 20,
    horizon: int = 5,
    learned_retriever: LearnedCaseRetriever | None = None,
    fast_mode: bool = False,
) -> CounterfactualCaseViews:
    if history_panel.empty or not key_cols:
        empty = history_panel.iloc[0:0].copy()
        return CounterfactualCaseViews(empty, empty, empty, {})
    event_type = str(query_row.get("event_type", "unknown") or "unknown")
    impact_direction = str(query_row.get("impact_direction", "unknown") or "unknown")
    query_vec = (
        pd.to_numeric(pd.Series([query_row.get(c, 0.0) for c in key_cols]), errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    if query_vec.size:
        query_std = float(query_vec.std())
        if query_std >= 1e-6:
            query_vec = query_vec / query_std
    query_regime_code = _infer_regime_code(query_row)
    hist_event = history_panel.get("event_type", pd.Series(index=history_panel.index, dtype=object)).fillna("unknown").astype(str)
    hist_dir = history_panel.get("impact_direction", pd.Series(index=history_panel.index, dtype=object)).fillna("unknown").astype(str)
    event_mask = hist_event.eq(event_type)
    dir_mask = hist_dir.eq(impact_direction)
    support_pool = history_panel.loc[event_mask & dir_mask].copy()
    contradict_pool = history_panel.loc[event_mask & ~dir_mask].copy()
    control_pool = history_panel.loc[~event_mask].copy()
    query_datetime = pd.to_datetime(query_row.get("datetime"), errors="coerce")
    support = _topk_cases(support_pool, query_vec, key_cols, top_k, query_datetime=query_datetime, query_regime_code=query_regime_code, learned_retriever=learned_retriever, query_row=query_row, horizon=horizon, fast_mode=fast_mode)
    contradict = _topk_cases(contradict_pool, query_vec, key_cols, top_k, query_datetime=query_datetime, query_regime_code=query_regime_code, learned_retriever=learned_retriever, query_row=query_row, horizon=horizon, fast_mode=fast_mode)
    control = _topk_cases(control_pool, query_vec, key_cols, top_k, query_datetime=query_datetime, query_regime_code=query_regime_code, learned_retriever=learned_retriever, query_row=query_row, horizon=horizon, fast_mode=fast_mode)
    s = summarize_case_view(support, horizon)
    c = summarize_case_view(contradict, horizon)
    ctl = summarize_case_view(control, horizon)
    feat = {
        "cf_support_signal": s.get("signal", 0.0),
        "cf_support_confidence": s.get("confidence", 0.0),
        "cf_support_mean_return": s.get("mean_return", 0.0),
        "cf_support_n": s.get("n", 0.0),
        "cf_contradict_signal": c.get("signal", 0.0),
        "cf_contradict_confidence": c.get("confidence", 0.0),
        "cf_contradict_mean_return": c.get("mean_return", 0.0),
        "cf_contradict_n": c.get("n", 0.0),
        "cf_control_signal": ctl.get("signal", 0.0),
        "cf_control_confidence": ctl.get("confidence", 0.0),
        "cf_control_mean_return": ctl.get("mean_return", 0.0),
        "cf_control_n": ctl.get("n", 0.0),
    }
    feat["cf_support_margin"] = feat["cf_support_signal"] * feat["cf_support_confidence"] - feat["cf_contradict_signal"] * feat["cf_contradict_confidence"]
    feat["cf_contradiction_gap"] = feat["cf_support_mean_return"] - feat["cf_contradict_mean_return"]
    feat["cf_event_incremental"] = feat["cf_support_mean_return"] - feat["cf_control_mean_return"]
    feat["cf_combined_signal"] = float(np.clip(
        feat["cf_support_signal"] * feat["cf_support_confidence"]
        - 0.5 * feat["cf_contradict_signal"] * feat["cf_contradict_confidence"]
        - 0.5 * feat["cf_control_signal"] * feat["cf_control_confidence"],
        -1.0,
        1.0,
    ))
    feat["cf_combined_confidence"] = float(np.clip(
        (feat["cf_support_confidence"] + feat["cf_contradict_confidence"] + feat["cf_control_confidence"]) / 3.0,
        0.0,
        1.0,
    ))
    return CounterfactualCaseViews(support=support, contradict=contradict, control=control, feature_summary=feat)


def build_counterfactual_case_artifacts(
    panel: pd.DataFrame,
    *,
    key_cols: list[str],
    horizon: int,
    top_k: int = 20,
    required_event_scope: bool = True,
    learned_retriever: LearnedCaseRetriever | None = None,
    fast_mode: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = panel.copy()
    work["datetime"] = pd.to_datetime(work["datetime"], errors="coerce").dt.normalize()
    work = work.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    if required_event_scope and "event_type" in work.columns:
        scope = ~work["event_type"].fillna("unknown").astype(str).isin(["unknown", "other", "none", ""])
        work = work.loc[scope].reset_index(drop=True)
    artifact_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    for idx, row in work.iterrows():
        history = work.loc[work["datetime"] < row["datetime"]].copy()
        views = retrieve_counterfactual_case_views(row, history, key_cols=key_cols, top_k=top_k, horizon=horizon, learned_retriever=learned_retriever, fast_mode=fast_mode)
        base_info = {"datetime": pd.Timestamp(row["datetime"]), "instrument": str(row["instrument"]), "event_type": str(row.get("event_type", "unknown")), "impact_direction": str(row.get("impact_direction", "unknown"))}
        feature_rows.append(base_info | views.feature_summary)
        for view_name, matches in [("support", views.support), ("contradict", views.contradict), ("control", views.control)]:
            for rank, case in enumerate(matches.itertuples(index=False), start=1):
                artifact_rows.append(
                    base_info
                    | {
                        "view": view_name,
                        "rank": rank,
                        "matched_datetime": pd.Timestamp(getattr(case, "datetime", getattr(case, "anchor_date", pd.NaT))),
                        "matched_instrument": str(getattr(case, "instrument", "")),
                        "matched_event_type": str(getattr(case, "event_type", "unknown")),
                        "matched_impact_direction": str(getattr(case, "impact_direction", "unknown")),
                        "cf_similarity": float(getattr(case, "cf_similarity", 0.0)),
                        "matched_target": float(getattr(case, f"target_ret_{horizon}d", getattr(case, "target", getattr(case, "realised_ret_5d", 0.0))) or 0.0),
                    }
                )
    return pd.DataFrame(feature_rows), pd.DataFrame(artifact_rows)


def build_counterfactual_case_token_frame(
    panel: pd.DataFrame,
    *,
    key_cols: list[str],
    horizon: int,
    top_k: int = 8,
    required_event_scope: bool = False,
    learned_retriever: LearnedCaseRetriever | None = None,
    target_dates: list[pd.Timestamp] | None = None,
    fast_mode: bool = True,
) -> pd.DataFrame:
    work = panel.copy()
    work["datetime"] = pd.to_datetime(work["datetime"], errors="coerce").dt.normalize()
    work = work.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    if required_event_scope and "event_type" in work.columns:
        scope = ~work["event_type"].fillna("unknown").astype(str).isin(["unknown", "other", "none", ""])
        work = work.loc[scope].reset_index(drop=True)
    target_date_set: set[pd.Timestamp] | None = None
    if target_dates is not None:
        target_date_set = {
            pd.Timestamp(dt).normalize()
            for dt in target_dates
            if pd.notna(pd.Timestamp(dt, tz=None))
        }
    rows: list[dict[str, object]] = []
    view_code = {"support": 1.0, "contradict": -1.0, "control": 0.0}
    key_mat = _prepare_feature_matrix(work, key_cols) if key_cols else np.zeros((len(work), 0), dtype=float)
    regime_arr = np.array([_infer_regime_code(work.iloc[i]) for i in range(len(work))], dtype=float)
    dt_arr, pair_idx, event_idx = _history_bucket_indices(work)
    event_type_arr = work.get("event_type", pd.Series("unknown", index=work.index)).fillna("unknown").astype(str).to_numpy()
    direction_arr = work.get("impact_direction", pd.Series("unknown", index=work.index)).fillna("unknown").astype(str).to_numpy()
    instrument_arr = work["instrument"].astype(str).to_numpy()
    row_lookup = {
        (pd.Timestamp(dt).normalize(), str(inst)): idx
        for idx, (dt, inst) in enumerate(zip(dt_arr, instrument_arr, strict=False))
    }
    event_values = sorted(
        set(work.get("event_type", pd.Series(dtype=object)).fillna("unknown").astype(str).tolist())
        | set(work.get("impact_direction", pd.Series(dtype=object)).fillna("unknown").astype(str).tolist())
    )
    category_code = {name: float(idx + 1) / float(max(len(event_values), 1)) for idx, name in enumerate(event_values)}
    selected_dates = sorted(target_date_set) if target_date_set is not None else sorted(pd.to_datetime(work["datetime"], errors="coerce").dropna().dt.normalize().unique().tolist())
    for current_dt in selected_dates:
        current_dt = pd.Timestamp(current_dt).normalize()
        date_idx = np.flatnonzero(pd.to_datetime(dt_arr, errors="coerce") == current_dt)
        if date_idx.size == 0:
            continue
        hist_mask = dt_arr < current_dt.to_datetime64()
        if not hist_mask.any():
            for row_idx in date_idx:
                out = {"datetime": pd.Timestamp(work.iloc[row_idx]["datetime"]), "instrument": str(work.iloc[row_idx]["instrument"])}
                for view_name in ("support", "contradict", "control"):
                    for rank in range(top_k):
                        out[f"cf_case_{view_name}_{rank}_sim"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_ret"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_view"] = float(view_code.get(view_name, 0.0))
                        out[f"cf_case_{view_name}_{rank}_recency"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_same_event"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_same_direction"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_feat_align"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_feat_l1_gap"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_mag"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_ret_sign"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_rank_decay"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_event_code"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_dir_code"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_regime_gap"] = 0.0
                        out[f"cf_case_{view_name}_{rank}_same_regime"] = 0.0
                rows.append(out)
            continue
        date_events = sorted({(event_type_arr[i], direction_arr[i]) for i in date_idx})
        cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for event_type, impact_direction in date_events:
            support_hist_idx = pair_idx.get((event_type, impact_direction), np.empty((0,), dtype=np.int64))
            support_hist_idx = support_hist_idx[hist_mask[support_hist_idx]] if support_hist_idx.size else support_hist_idx
            event_hist_idx = event_idx.get(event_type, np.empty((0,), dtype=np.int64))
            event_hist_idx = event_hist_idx[hist_mask[event_hist_idx]] if event_hist_idx.size else event_hist_idx
            contradict_hist_idx = event_hist_idx[direction_arr[event_hist_idx] != impact_direction] if event_hist_idx.size else event_hist_idx
            control_hist_idx = np.flatnonzero(hist_mask & (event_type_arr != event_type))
            cache[(event_type, impact_direction)] = (
                np.unique(support_hist_idx),
                np.unique(contradict_hist_idx),
                np.unique(control_hist_idx),
            )
        grouped_query_idx: dict[tuple[str, str], np.ndarray] = {}
        for event_type, impact_direction in date_events:
            grouped_query_idx[(event_type, impact_direction)] = np.asarray(
                [i for i in date_idx if event_type_arr[i] == event_type and direction_arr[i] == impact_direction],
                dtype=np.int64,
            )
        grouped_match_cache: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
        for key, query_group_idx in grouped_query_idx.items():
            support_hist_idx, contradict_hist_idx, control_hist_idx = cache[key]
            grouped_match_cache[(key[0], key[1], "support")] = _batch_select_case_indices(
                support_hist_idx, key_mat=key_mat, query_idx=query_group_idx, regime_arr=regime_arr, dt_arr=dt_arr, top_k=top_k
            )
            grouped_match_cache[(key[0], key[1], "contradict")] = _batch_select_case_indices(
                contradict_hist_idx, key_mat=key_mat, query_idx=query_group_idx, regime_arr=regime_arr, dt_arr=dt_arr, top_k=top_k
            )
            grouped_match_cache[(key[0], key[1], "control")] = _batch_select_case_indices(
                control_hist_idx, key_mat=key_mat, query_idx=query_group_idx, regime_arr=regime_arr, dt_arr=dt_arr, top_k=top_k
            )
        group_pos: dict[tuple[str, str], dict[int, int]] = {
            key: {int(idx): pos for pos, idx in enumerate(query_idx_group.tolist())}
            for key, query_idx_group in grouped_query_idx.items()
        }
        for row_idx in date_idx:
            row = work.iloc[row_idx]
            event_type = str(row.get("event_type", "unknown") or "unknown")
            impact_direction = str(row.get("impact_direction", "unknown") or "unknown")
            query_key = (event_type, impact_direction)
            qpos = group_pos[query_key][int(row_idx)]
            out: dict[str, object] = {"datetime": pd.Timestamp(row["datetime"]), "instrument": str(row["instrument"])}
            query_event_type = event_type
            query_direction = impact_direction
            query_vec = key_mat[row_idx] if key_cols else np.zeros(0, dtype=float)
            query_regime = regime_arr[row_idx]
            query_dt = dt_arr[row_idx]
            for view_name in ("support", "contradict", "control"):
                match_idx_arr, match_score_arr = grouped_match_cache[(event_type, impact_direction, view_name)]
                for rank in range(top_k):
                    match_idx = int(match_idx_arr[qpos, rank]) if qpos < match_idx_arr.shape[0] else -1
                    if match_idx >= 0:
                        m = work.iloc[match_idx]
                        match_dt = pd.to_datetime(m.get("datetime", pd.NaT), errors="coerce")
                        target_col = f"target_ret_{horizon}d" if f"target_ret_{horizon}d" in work.columns else "target"
                        matched_target = float(pd.to_numeric(pd.Series([m.get(target_col, m.get("realised_ret_5d", 0.0))]), errors="coerce").fillna(0.0).iloc[0])
                        similarity = float(match_score_arr[qpos, rank])
                        matched_event_type = str(m.get("event_type", "unknown") or "unknown")
                        matched_direction = str(m.get("impact_direction", "unknown") or "unknown")
                        date_gap = float(max((pd.Timestamp(query_dt) - match_dt).days, 0.0)) if pd.notna(match_dt) else 0.0
                        recency = float(np.exp(-date_gap / 30.0))
                        same_event = 1.0 if matched_event_type == query_event_type else 0.0
                        same_direction = 1.0 if matched_direction == query_direction else 0.0
                        matched_vec = key_mat[match_idx] if key_cols else np.zeros(0, dtype=float)
                        feature_alignment = _cosine(query_vec, matched_vec) if key_cols else 0.0
                        feature_l1_gap = float(np.mean(np.abs(query_vec - matched_vec))) if key_cols else 0.0
                        magnitude = float(np.tanh(abs(matched_target) * 10.0))
                        signed_direction = float(np.sign(matched_target))
                        rank_decay = 1.0 - float(rank) / float(max(top_k, 1))
                        event_type_code = float(category_code.get(matched_event_type, 0.0))
                        direction_code = float(category_code.get(matched_direction, 0.0))
                        matched_regime = regime_arr[match_idx] if match_idx >= 0 else 0.0
                        regime_gap = float(abs(query_regime - matched_regime))
                        same_regime = 1.0 if regime_gap < 0.15 else 0.0
                    else:
                        matched_target = 0.0
                        similarity = 0.0
                        recency = 0.0
                        same_event = 0.0
                        same_direction = 0.0
                        feature_alignment = 0.0
                        magnitude = 0.0
                        signed_direction = 0.0
                        rank_decay = 0.0
                        event_type_code = 0.0
                        direction_code = 0.0
                        feature_l1_gap = 0.0
                        regime_gap = 0.0
                        same_regime = 0.0
                    out[f"cf_case_{view_name}_{rank}_sim"] = similarity
                    out[f"cf_case_{view_name}_{rank}_ret"] = matched_target
                    out[f"cf_case_{view_name}_{rank}_view"] = float(view_code.get(view_name, 0.0))
                    out[f"cf_case_{view_name}_{rank}_recency"] = recency
                    out[f"cf_case_{view_name}_{rank}_same_event"] = same_event
                    out[f"cf_case_{view_name}_{rank}_same_direction"] = same_direction
                    out[f"cf_case_{view_name}_{rank}_feat_align"] = feature_alignment
                    out[f"cf_case_{view_name}_{rank}_feat_l1_gap"] = feature_l1_gap
                    out[f"cf_case_{view_name}_{rank}_mag"] = magnitude
                    out[f"cf_case_{view_name}_{rank}_ret_sign"] = signed_direction
                    out[f"cf_case_{view_name}_{rank}_rank_decay"] = rank_decay
                    out[f"cf_case_{view_name}_{rank}_event_code"] = event_type_code
                    out[f"cf_case_{view_name}_{rank}_dir_code"] = direction_code
                    out[f"cf_case_{view_name}_{rank}_regime_gap"] = regime_gap
                    out[f"cf_case_{view_name}_{rank}_same_regime"] = same_regime
            rows.append(out)
    return pd.DataFrame(rows)


def build_counterfactual_case_prototype_features(
    token_frame: pd.DataFrame,
    *,
    top_k: int,
) -> pd.DataFrame:
    out = token_frame[["datetime", "instrument"]].copy()
    views = ("support", "contradict", "control")
    stat_names = (
        "sim",
        "ret",
        "recency",
        "same_event",
        "same_direction",
        "feat_align",
        "feat_l1_gap",
        "mag",
        "ret_sign",
        "rank_decay",
        "event_code",
        "dir_code",
        "regime_gap",
        "same_regime",
    )
    for view in views:
        weight = np.zeros((len(token_frame), top_k), dtype=float)
        sim_mat = np.zeros((len(token_frame), top_k), dtype=float)
        ret_mat = np.zeros((len(token_frame), top_k), dtype=float)
        stat_mats: dict[str, np.ndarray] = {}
        for rank in range(top_k):
            sim_col = f"cf_case_{view}_{rank}_sim"
            ret_col = f"cf_case_{view}_{rank}_ret"
            rank_col = f"cf_case_{view}_{rank}_rank_decay"
            sim_vals = pd.to_numeric(token_frame.get(sim_col, 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
            ret_vals = pd.to_numeric(token_frame.get(ret_col, 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
            rank_vals = pd.to_numeric(token_frame.get(rank_col, 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
            sim_mat[:, rank] = sim_vals
            ret_mat[:, rank] = ret_vals
            weight[:, rank] = np.clip(sim_vals, 0.0, None) * np.clip(rank_vals, 0.0, None)
            for stat in stat_names:
                col = f"cf_case_{view}_{rank}_{stat}"
                stat_mats.setdefault(stat, np.zeros((len(token_frame), top_k), dtype=float))
                stat_mats[stat][:, rank] = pd.to_numeric(token_frame.get(col, 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        weight_sum = np.clip(weight.sum(axis=1, keepdims=True), 1e-9, None)
        norm_w = weight / weight_sum
        out[f"cf_proto_{view}_count"] = (sim_mat > 0).sum(axis=1).astype(float)
        out[f"cf_proto_{view}_sim_mean"] = sim_mat.mean(axis=1)
        out[f"cf_proto_{view}_sim_max"] = sim_mat.max(axis=1)
        out[f"cf_proto_{view}_sim_std"] = sim_mat.std(axis=1)
        out[f"cf_proto_{view}_ret_mean"] = (norm_w * ret_mat).sum(axis=1)
        out[f"cf_proto_{view}_ret_std"] = np.sqrt(np.clip((norm_w * (ret_mat - out[f'cf_proto_{view}_ret_mean'].to_numpy()[:, None]) ** 2).sum(axis=1), 0.0, None))
        out[f"cf_proto_{view}_ret_abs_mean"] = (norm_w * np.abs(ret_mat)).sum(axis=1)
        out[f"cf_proto_{view}_ret_sign_balance"] = (norm_w * np.sign(ret_mat)).sum(axis=1)
        support_prob = np.clip(weight / weight_sum, 1e-9, None)
        out[f"cf_proto_{view}_weight_entropy"] = -(support_prob * np.log(support_prob)).sum(axis=1)
        pos_mass = (norm_w * (ret_mat > 0).astype(float)).sum(axis=1)
        neg_mass = (norm_w * (ret_mat < 0).astype(float)).sum(axis=1)
        out[f"cf_proto_{view}_sign_conflict"] = np.minimum(pos_mass, neg_mass)
        for stat in ("recency", "same_event", "same_direction", "feat_align", "feat_l1_gap", "mag", "rank_decay", "regime_gap", "same_regime"):
            out[f"cf_proto_{view}_{stat}_mean"] = (norm_w * stat_mats[stat]).sum(axis=1)
        out[f"cf_proto_{view}_event_code_mean"] = (norm_w * stat_mats["event_code"]).sum(axis=1)
        out[f"cf_proto_{view}_dir_code_mean"] = (norm_w * stat_mats["dir_code"]).sum(axis=1)
    out["cf_proto_support_minus_contradict"] = out["cf_proto_support_ret_mean"] - out["cf_proto_contradict_ret_mean"]
    out["cf_proto_support_minus_control"] = out["cf_proto_support_ret_mean"] - out["cf_proto_control_ret_mean"]
    out["cf_proto_contradict_minus_control"] = out["cf_proto_contradict_ret_mean"] - out["cf_proto_control_ret_mean"]
    out["cf_proto_support_conf"] = out["cf_proto_support_sim_mean"] * out["cf_proto_support_same_event_mean"]
    out["cf_proto_contradict_conf"] = out["cf_proto_contradict_sim_mean"] * out["cf_proto_contradict_same_event_mean"]
    out["cf_proto_control_conf"] = out["cf_proto_control_sim_mean"] * (1.0 - out["cf_proto_control_same_event_mean"])
    out["cf_proto_support_conf_gap"] = out["cf_proto_support_conf"] - out["cf_proto_contradict_conf"]
    out["cf_proto_support_control_conf_gap"] = out["cf_proto_support_conf"] - out["cf_proto_control_conf"]
    out["cf_proto_disagreement_abs"] = (
        np.abs(out["cf_proto_support_ret_mean"] - out["cf_proto_contradict_ret_mean"])
        + np.abs(out["cf_proto_support_ret_mean"] - out["cf_proto_control_ret_mean"])
        + np.abs(out["cf_proto_contradict_ret_mean"] - out["cf_proto_control_ret_mean"])
    ) / 3.0
    out["cf_proto_support_vs_contradict_sign_conflict"] = np.clip(
        (out["cf_proto_support_ret_sign_balance"] - out["cf_proto_contradict_ret_sign_balance"]).abs(),
        0.0,
        2.0,
    )
    out["cf_proto_support_uncertainty"] = out["cf_proto_support_ret_std"] * (1.0 + out["cf_proto_support_weight_entropy"])
    out["cf_proto_contradict_uncertainty"] = out["cf_proto_contradict_ret_std"] * (1.0 + out["cf_proto_contradict_weight_entropy"])
    out["cf_proto_control_uncertainty"] = out["cf_proto_control_ret_std"] * (1.0 + out["cf_proto_control_weight_entropy"])
    out["cf_proto_net_edge"] = out["cf_proto_support_minus_contradict"] * out["cf_proto_support_conf_gap"]
    out["cf_proto_event_edge"] = out["cf_proto_support_minus_control"] * out["cf_proto_support_control_conf_gap"]
    return out


def train_panel_learned_retriever(
    panel: pd.DataFrame,
    *,
    key_cols: list[str],
    horizon: int,
    max_queries: int = 2000,
    candidates_per_query: int = 32,
    model_type: str = "ranker",
) -> LearnedCaseRetriever | None:
    return train_learned_case_retriever(
        panel,
        key_cols=key_cols,
        horizon=horizon,
        max_queries=max_queries,
        candidates_per_query=candidates_per_query,
        model_type=model_type,
    )

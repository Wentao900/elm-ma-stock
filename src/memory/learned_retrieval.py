from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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


@dataclass
class LearnedCaseRetriever:
    model: object
    feature_names: list[str]
    mode: str = "classifier"

    def score_pairs(self, pair_df: pd.DataFrame) -> np.ndarray:
        if pair_df.empty:
            return np.empty((0,), dtype=float)
        x = pair_df[self.feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if self.mode == "ranker":
            return self.model.predict(x)
        if hasattr(self.model.named_steps["model"], "predict_proba"):
            return self.model.predict_proba(x)[:, 1]
        raw = self.model.decision_function(x)
        return 1.0 / (1.0 + np.exp(-raw))


def build_query_case_pair_frame(
    query_row: pd.Series,
    candidate_df: pd.DataFrame,
    *,
    key_cols: list[str],
    horizon: int,
    query_id: int | None = None,
) -> pd.DataFrame:
    if candidate_df.empty:
        return candidate_df.iloc[0:0].copy()
    query_vec = _prepare_feature_matrix(pd.DataFrame([query_row]), key_cols)[0] if key_cols else np.zeros(0, dtype=float)
    cand_vecs = _prepare_feature_matrix(candidate_df, key_cols) if key_cols else np.zeros((len(candidate_df), 0), dtype=float)
    q_regime = _infer_regime_code(query_row)
    rows: list[dict[str, float]] = []
    q_target = float(pd.to_numeric(pd.Series([query_row.get(f"target_ret_{horizon}d", query_row.get("target", 0.0))]), errors="coerce").fillna(0.0).iloc[0])
    q_sign = float(np.sign(q_target))
    q_event = str(query_row.get("event_type", "unknown") or "unknown")
    q_dir = str(query_row.get("impact_direction", "unknown") or "unknown")
    q_dt = pd.to_datetime(query_row.get("datetime"), errors="coerce")
    for i, case in enumerate(candidate_df.itertuples(index=False)):
        c_target = float(getattr(case, f"target_ret_{horizon}d", getattr(case, "target", 0.0)) or 0.0)
        c_sign = float(np.sign(c_target))
        c_dt = pd.to_datetime(getattr(case, "datetime", pd.NaT), errors="coerce")
        age = float(max((q_dt - c_dt).days, 0.0)) if pd.notna(q_dt) and pd.notna(c_dt) else 0.0
        c_regime = _infer_regime_code(pd.Series(case._asdict()))
        sim = float(np.dot(query_vec, cand_vecs[i]) / (np.linalg.norm(query_vec) * np.linalg.norm(cand_vecs[i]) + 1e-9)) if key_cols else 0.0
        l1_gap = float(np.mean(np.abs(query_vec - cand_vecs[i]))) if key_cols else 0.0
        same_event = 1.0 if str(getattr(case, "event_type", "unknown") or "unknown") == q_event else 0.0
        same_dir = 1.0 if str(getattr(case, "impact_direction", "unknown") or "unknown") == q_dir else 0.0
        same_regime = 1.0 if abs(q_regime - c_regime) < 0.15 else 0.0
        if q_sign == 0.0:
            label = 0.0
        else:
            label = 1.0 if c_sign == q_sign else 0.0
        rank_gain = float(label * abs(c_target) * max(sim, 0.0))
        relevance = int(np.clip(np.floor(rank_gain * 20.0), 0, 4))
        rows.append(
            {
                "cf_similarity": sim,
                "cf_feat_l1_gap": l1_gap,
                "cf_age_days": age,
                "cf_same_event": same_event,
                "cf_same_direction": same_dir,
                "cf_same_regime": same_regime,
                "cf_regime_gap": abs(q_regime - c_regime),
                "cf_case_target": c_target,
                "label": label,
                "rank_gain": rank_gain,
                "relevance": relevance,
                "query_id": -1 if query_id is None else int(query_id),
            }
        )
    return pd.DataFrame(rows)


def train_learned_case_retriever(
    panel: pd.DataFrame,
    *,
    key_cols: list[str],
    horizon: int,
    max_queries: int = 2000,
    candidates_per_query: int = 32,
    model_type: str = "ranker",
) -> LearnedCaseRetriever | None:
    work = panel.copy()
    if work.empty or not key_cols:
        return None
    work["datetime"] = pd.to_datetime(work["datetime"], errors="coerce").dt.normalize()
    work = work.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    feature_names = [
        "cf_similarity",
        "cf_feat_l1_gap",
        "cf_age_days",
        "cf_same_event",
        "cf_same_direction",
        "cf_same_regime",
        "cf_regime_gap",
        "cf_case_target",
    ]
    sample = work.head(max_queries).copy().reset_index(drop=True)
    if sample.empty:
        return None
    q_dt = pd.to_datetime(sample["datetime"], errors="coerce")
    c_dt = pd.to_datetime(work["datetime"], errors="coerce")
    query_mat = _prepare_feature_matrix(sample, key_cols) if key_cols else np.zeros((len(sample), 0), dtype=float)
    cand_mat = _prepare_feature_matrix(work, key_cols) if key_cols else np.zeros((len(work), 0), dtype=float)
    q_norm = np.linalg.norm(query_mat, axis=1, keepdims=True)
    c_norm = np.linalg.norm(cand_mat, axis=1, keepdims=True).T
    sim_mat = (query_mat @ cand_mat.T) / np.clip(q_norm * c_norm, 1e-9, None) if key_cols else np.zeros((len(sample), len(work)), dtype=float)
    q_reg = np.array([_infer_regime_code(sample.iloc[i]) for i in range(len(sample))], dtype=float)
    c_reg = np.array([_infer_regime_code(work.iloc[i]) for i in range(len(work))], dtype=float)
    q_target = pd.to_numeric(sample.get(f"target_ret_{horizon}d", sample.get("target", 0.0)), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    c_target = pd.to_numeric(work.get(f"target_ret_{horizon}d", work.get("target", 0.0)), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    q_sign = np.sign(q_target)
    c_sign = np.sign(c_target)
    q_event = sample.get("event_type", pd.Series("unknown", index=sample.index)).fillna("unknown").astype(str).to_numpy()
    c_event = work.get("event_type", pd.Series("unknown", index=work.index)).fillna("unknown").astype(str).to_numpy()
    q_dir = sample.get("impact_direction", pd.Series("unknown", index=sample.index)).fillna("unknown").astype(str).to_numpy()
    c_dir = work.get("impact_direction", pd.Series("unknown", index=work.index)).fillna("unknown").astype(str).to_numpy()
    age_mat = (q_dt.to_numpy()[:, None] - c_dt.to_numpy()[None, :]).astype("timedelta64[D]").astype(float)
    age_mat = np.clip(age_mat, 0.0, None)
    event_mat = (q_event[:, None] == c_event[None, :]).astype(float)
    dir_mat = (q_dir[:, None] == c_dir[None, :]).astype(float)
    regime_gap_mat = np.abs(q_reg[:, None] - c_reg[None, :])
    same_regime_mat = (regime_gap_mat < 0.15).astype(float)
    l1_gap_mat = np.zeros_like(sim_mat)
    if key_cols:
        for i in range(len(sample)):
            l1_gap_mat[i] = np.mean(np.abs(query_mat[i : i + 1] - cand_mat), axis=1)
    valid_mask = q_dt.to_numpy()[:, None] > c_dt.to_numpy()[None, :]
    if not valid_mask.any():
        return None
    rows: list[pd.DataFrame] = []
    for i in range(len(sample)):
        valid_idx = np.flatnonzero(valid_mask[i])
        if valid_idx.size == 0:
            continue
        order = valid_idx[np.argsort(-sim_mat[i, valid_idx])[:candidates_per_query]]
        if order.size == 0:
            continue
        label = (q_sign[i] != 0.0) & (c_sign[order] == q_sign[i])
        rank_gain = label.astype(float) * np.abs(c_target[order]) * np.clip(sim_mat[i, order], 0.0, None)
        relevance = np.clip(np.floor(rank_gain * 20.0), 0, 4).astype(int)
        rows.append(
            pd.DataFrame(
                {
                    "cf_similarity": sim_mat[i, order],
                    "cf_feat_l1_gap": l1_gap_mat[i, order],
                    "cf_age_days": age_mat[i, order],
                    "cf_same_event": event_mat[i, order],
                    "cf_same_direction": dir_mat[i, order],
                    "cf_same_regime": same_regime_mat[i, order],
                    "cf_regime_gap": regime_gap_mat[i, order],
                    "cf_case_target": c_target[order],
                    "label": label.astype(float),
                    "rank_gain": rank_gain,
                    "relevance": relevance,
                    "query_id": i,
                }
            )
        )
    if not rows:
        return None
    train_df = pd.concat(rows, ignore_index=True).dropna()
    if train_df["label"].nunique() < 2:
        return None
    x = train_df[feature_names].to_numpy(dtype=float)
    if model_type == "ranker":
        y = train_df["relevance"].to_numpy(dtype=int)
        groups = train_df.groupby("query_id").size().tolist() if "query_id" in train_df.columns else [len(train_df)]
        model = LGBMRanker(
            objective="lambdarank",
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=0,
            verbose=-1,
        )
        model.fit(x, y, group=groups)
        return LearnedCaseRetriever(model=model, feature_names=feature_names, mode="ranker")
    y = train_df["label"].to_numpy(dtype=int)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=400, class_weight="balanced", random_state=0)),
        ]
    )
    model.fit(x, y)
    return LearnedCaseRetriever(model=model, feature_names=feature_names, mode="classifier")

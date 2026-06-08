"""
Module: src/memory/retrieve_cases.py

Implements Event-Lag Memory retrieval with event, pattern and state similarity.
Optional context-aware scoring adds recency decay, sector/regime consistency and
robust weighted outcome aggregation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .embedding_index import EmbeddingIndex


@dataclass
class MemoryScoringConfig:
    alpha_event_sim: float = 0.5
    beta_pattern_sim: float = 0.3
    gamma_state_sim: float = 0.2
    time_decay_enable: bool = False
    time_decay_half_life_days: float = 180.0
    enable_sector: bool = False
    sector_match_bonus: float = 0.10
    sector_mismatch_penalty: float = 0.05
    require_same_sector: bool = False
    enable_regime: bool = False
    regime_match_bonus: float = 0.10
    regime_mismatch_penalty: float = 0.05
    require_same_regime: bool = False
    outcome_method: str = "weighted_robust"
    outcome_weight_power: float = 1.0
    min_effect_abs_return: float = 0.001
    dispersion_penalty: float = 0.25


@dataclass
class MemoryRetrievalResult:
    matches: pd.DataFrame
    memory_signal: float           # in [-1, 1]
    confidence: float              # in [0, 1]
    expected_horizon_days: float   # weighted mean of horizon priors
    explanation: str
    diagnostics: dict[str, float] = field(default_factory=dict)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if va.size == 0 or vb.size == 0 or va.shape != vb.shape:
        return 0.0
    na = np.linalg.norm(va)
    nb = np.linalg.norm(vb)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


def _pattern_matrix(values: pd.Series) -> np.ndarray:
    rows = []
    for v in values:
        arr = np.asarray(v, dtype=float)
        rows.append(arr if arr.ndim == 1 else np.zeros(0, dtype=float))
    if not rows:
        return np.zeros((0, 0), dtype=float)
    width = max((r.size for r in rows), default=0)
    if width == 0:
        return np.zeros((len(rows), 0), dtype=float)
    out = np.zeros((len(rows), width), dtype=float)
    for i, row in enumerate(rows):
        out[i, :min(width, row.size)] = row[:width]
    return out


def _cosine_batch(matrix: np.ndarray, query: Sequence[float]) -> np.ndarray:
    q = np.asarray(query, dtype=float)
    if matrix.size == 0 or q.size == 0 or matrix.shape[1] != q.size:
        return np.zeros(matrix.shape[0], dtype=float)
    q_norm = np.linalg.norm(q)
    m_norm = np.linalg.norm(matrix, axis=1)
    denom = m_norm * q_norm
    out = np.zeros(matrix.shape[0], dtype=float)
    valid = denom > 1e-9
    out[valid] = np.clip(matrix[valid] @ q / denom[valid], -1.0, 1.0)
    return out


def _state_sim_batch(bank: pd.DataFrame, query_state: dict) -> np.ndarray:
    states = np.column_stack([
        bank.get("state_vol", pd.Series(0.0, index=bank.index)).astype(float).to_numpy(),
        bank.get("state_rsi", pd.Series(50.0, index=bank.index)).astype(float).to_numpy() / 100.0,
        bank.get("state_ret20", pd.Series(0.0, index=bank.index)).astype(float).to_numpy(),
    ])
    query = np.array([
        query_state.get("state_vol", 0.0),
        query_state.get("state_rsi", 50.0) / 100.0,
        query_state.get("state_ret20", 0.0),
    ], dtype=float)
    return np.exp(-np.linalg.norm(states - query, axis=1))


_HORIZON_DAYS = {
    "intraday":      1.0,
    "short_1_3d":    2.0,
    "mid_4_10d":     7.0,
    "long_10d_plus": 15.0,
    "unclear":       5.0,
}


def _known(value: object) -> bool:
    if value is None:
        return False
    text = str(value).strip().lower()
    return bool(text) and text not in {"nan", "none", "unknown", ""}


def _time_decay(work: pd.DataFrame, as_of: pd.Timestamp | None,
                cfg: MemoryScoringConfig) -> np.ndarray:
    if not cfg.time_decay_enable or as_of is None or "publish_date" not in work.columns:
        return np.ones(len(work), dtype=float)
    dates = pd.to_datetime(work["publish_date"], errors="coerce")
    age_days = (pd.Timestamp(as_of) - dates).dt.days.astype(float).fillna(0.0).clip(lower=0.0)
    half_life = max(float(cfg.time_decay_half_life_days), 1.0)
    return np.exp(-np.log(2.0) * age_days.to_numpy() / half_life)


def _context_factor(values: pd.Series, query_value: object, enable: bool,
                    match_bonus: float, mismatch_penalty: float) -> np.ndarray:
    if not enable or not _known(query_value) or values.empty:
        return np.ones(len(values), dtype=float)
    query = str(query_value)
    current = values.astype(str)
    known = current.map(_known).to_numpy()
    same = current.eq(query).to_numpy() & known
    factor = np.ones(len(values), dtype=float)
    factor[same] = 1.0 + float(match_bonus)
    factor[known & ~same] = max(0.0, 1.0 - float(mismatch_penalty))
    return factor


def _apply_required_context(work: pd.DataFrame, query_context: dict,
                            cfg: MemoryScoringConfig) -> pd.DataFrame:
    out = work
    if cfg.enable_sector and cfg.require_same_sector and _known(query_context.get("sector")) and "sector" in out.columns:
        out = out[out["sector"].astype(str).eq(str(query_context["sector"]))]
    if cfg.enable_regime and cfg.require_same_regime and _known(query_context.get("market_regime")) and "market_regime" in out.columns:
        out = out[out["market_regime"].astype(str).eq(str(query_context["market_regime"]))]
    return out.reset_index(drop=True)


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    denom = float(weights.sum())
    if denom < 1e-12:
        return 0.0
    return float(np.sum(values * weights) / denom)


def aggregate_memory_outcomes(
    top: pd.DataFrame,
    horizon_days: int,
    weight_col: str = "retrieval_weight",
    min_effect_abs_return: float = 0.001,
    dispersion_penalty: float = 0.25,
) -> tuple[float, float, dict[str, float]]:
    target_col = f"realised_ret_{horizon_days}d"
    if top.empty or target_col not in top.columns:
        return 0.0, 0.0, {"n_outcomes": 0.0}

    tmp = top[[target_col, weight_col, "memory_score"]].copy()
    tmp[target_col] = pd.to_numeric(tmp[target_col], errors="coerce")
    tmp[weight_col] = pd.to_numeric(tmp[weight_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    tmp = tmp.dropna(subset=[target_col])
    if tmp.empty:
        return 0.0, 0.0, {"n_outcomes": 0.0}

    rets = tmp[target_col].astype(float).to_numpy()
    weights = tmp[weight_col].astype(float).to_numpy()
    if float(weights.sum()) < 1e-12:
        weights = np.ones(len(tmp), dtype=float)
    mean_ret = _weighted_mean(rets, weights)
    signs = np.sign(rets)
    sign_consistency = abs(_weighted_mean(signs, weights))
    centred = rets - mean_ret
    dispersion = float(np.sqrt(max(_weighted_mean(centred * centred, weights), 0.0)))
    effect_scale = max(float(min_effect_abs_return), 1e-9)
    effect_strength = float(np.tanh(abs(mean_ret) / effect_scale))
    signal = float(np.clip(np.sign(mean_ret) * sign_consistency * effect_strength, -1.0, 1.0))

    norm_w = weights / max(float(weights.sum()), 1e-12)
    effective_n = float(1.0 / max(float(np.sum(norm_w * norm_w)), 1e-12))
    mean_score = float(np.clip(tmp["memory_score"].astype(float).mean(), 0.0, 1.0))
    rel_dispersion = dispersion / max(abs(mean_ret), effect_scale)
    dispersion_factor = float(np.exp(-float(dispersion_penalty) * rel_dispersion))
    confidence = float(np.clip(mean_score * sign_consistency * dispersion_factor, 0.0, 1.0))

    return signal, confidence, {
        "n_outcomes": float(len(tmp)),
        "weighted_mean_return": float(mean_ret),
        "weighted_sign_consistency": float(sign_consistency),
        "return_dispersion": float(dispersion),
        "effective_n": effective_n,
        "effect_strength": effect_strength,
    }


def _diagnostics(top: pd.DataFrame, outcome_diag: dict[str, float]) -> dict[str, float]:
    diag = dict(outcome_diag)
    for col in ["memory_score", "context_score", "time_decay", "retrieval_weight"]:
        if col in top.columns and not top.empty:
            diag[f"mean_{col}"] = float(pd.to_numeric(top[col], errors="coerce").fillna(0.0).mean())
    if "sector_factor" in top.columns:
        diag["same_sector_share"] = float((pd.to_numeric(top["sector_factor"], errors="coerce").fillna(1.0) > 1.0).mean())
    if "regime_factor" in top.columns:
        diag["same_regime_share"] = float((pd.to_numeric(top["regime_factor"], errors="coerce").fillna(1.0) > 1.0).mean())
    return diag


def retrieve_similar_cases(
    memory_bank: pd.DataFrame,
    query_event: dict,
    query_pattern: Sequence[float],
    query_state: dict,
    top_k: int = 10,
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
    horizon_days: int = 5,
    as_of: pd.Timestamp | None = None,
    embedding_index: Optional[EmbeddingIndex] = None,
    query_embedding: Optional[np.ndarray] = None,
    publish_ns: Optional[np.ndarray] = None,
    scoring_config: MemoryScoringConfig | None = None,
    query_context: dict | None = None,
) -> MemoryRetrievalResult:
    if scoring_config is None:
        scoring_config = MemoryScoringConfig(
            alpha_event_sim=alpha,
            beta_pattern_sim=beta,
            gamma_state_sim=gamma,
            outcome_method="legacy_mean_sign",
        )
    query_context = query_context or {}

    if memory_bank is None or memory_bank.empty:
        return MemoryRetrievalResult(
            matches=pd.DataFrame(), memory_signal=0.0, confidence=0.0,
            expected_horizon_days=horizon_days, explanation="empty memory bank",
        )

    bank = memory_bank.reset_index(drop=True)
    n_full = len(bank)

    if as_of is not None:
        as_of64 = np.datetime64(pd.Timestamp(as_of), "ns")
        if publish_ns is not None:
            keep_mask = publish_ns < as_of64
        elif "publish_date" in bank.columns:
            keep_mask = pd.to_datetime(bank["publish_date"]).to_numpy(dtype="datetime64[ns]") < as_of64
        else:
            keep_mask = np.ones(n_full, dtype=bool)
    else:
        keep_mask = np.ones(n_full, dtype=bool)

    if not keep_mask.any():
        return MemoryRetrievalResult(
            matches=pd.DataFrame(), memory_signal=0.0, confidence=0.0,
            expected_horizon_days=horizon_days,
            explanation="no historical data before as_of",
        )

    backend = "embedding" if embedding_index is not None and query_embedding is not None else "rule"
    if backend == "embedding":
        if embedding_index.n != n_full:
            raise ValueError(f"embedding_index size {embedding_index.n} != memory_bank size {n_full}")
        hits = embedding_index.search(
            query_embedding,
            top_k=min(max(top_k * 10, 50), n_full),
            allow_mask=keep_mask,
        )
        idx_arr = np.array([h.idx for h in hits], dtype=int)
        event_sim = np.array([max(h.score, 0.0) for h in hits], dtype=float)
        if len(idx_arr) == 0:
            return MemoryRetrievalResult(
                matches=pd.DataFrame(), memory_signal=0.0, confidence=0.0,
                expected_horizon_days=horizon_days, explanation="no embedding hits",
            )
        work = bank.iloc[idx_arr].copy().reset_index(drop=True)
    else:
        work = bank.loc[keep_mask].copy().reset_index(drop=True)
        q_type = query_event.get("event_type")
        q_dir = query_event.get("impact_direction")
        same_type = work.get("event_type", pd.Series(index=work.index, dtype=object)).eq(q_type).to_numpy()
        same_dir = work.get("impact_direction", pd.Series(index=work.index, dtype=object)).eq(q_dir).to_numpy()
        event_sim = np.where(same_type & same_dir, 1.0, np.where(same_type, 0.5, 0.0))

    work["event_sim"] = event_sim
    work = _apply_required_context(work, query_context, scoring_config)
    if work.empty:
        return MemoryRetrievalResult(
            matches=work, memory_signal=0.0, confidence=0.0,
            expected_horizon_days=horizon_days, explanation="no matches after context filter",
        )
    event_sim = work["event_sim"].astype(float).to_numpy()

    pattern_sim = _cosine_batch(_pattern_matrix(work["pattern_vec"]), query_pattern) \
        if "pattern_vec" in work.columns else np.zeros(len(work), dtype=float)
    state_sim = _state_sim_batch(work, query_state)
    memory_score = (
        scoring_config.alpha_event_sim * event_sim
        + scoring_config.beta_pattern_sim * pattern_sim
        + scoring_config.gamma_state_sim * state_sim
    )
    time_decay = _time_decay(work, as_of, scoring_config)
    sector_values = work["sector"] if "sector" in work.columns else pd.Series(index=work.index, dtype=object)
    regime_values = work["market_regime"] if "market_regime" in work.columns else pd.Series(index=work.index, dtype=object)
    sector_factor = _context_factor(
        sector_values, query_context.get("sector"), scoring_config.enable_sector,
        scoring_config.sector_match_bonus, scoring_config.sector_mismatch_penalty,
    )
    regime_factor = _context_factor(
        regime_values, query_context.get("market_regime"), scoring_config.enable_regime,
        scoring_config.regime_match_bonus, scoring_config.regime_mismatch_penalty,
    )
    score_base = np.clip(memory_score, 0.0, None) ** max(float(scoring_config.outcome_weight_power), 0.0)
    retrieval_weight = score_base * time_decay * sector_factor * regime_factor
    context_score = memory_score * time_decay * sector_factor * regime_factor

    work["pattern_sim"] = pattern_sim
    work["state_sim"] = state_sim
    work["memory_score"] = memory_score
    work["time_decay"] = time_decay
    work["sector_factor"] = sector_factor
    work["regime_factor"] = regime_factor
    work["retrieval_weight"] = retrieval_weight
    work["context_score"] = context_score

    k = min(top_k, len(work))
    if k <= 0:
        top = work.iloc[[]].copy()
    else:
        rank_score = context_score if (
            scoring_config.time_decay_enable or scoring_config.enable_sector or scoring_config.enable_regime
        ) else memory_score
        idx = np.argpartition(-rank_score, k - 1)[:k]
        idx = idx[np.argsort(-rank_score[idx])]
        top = work.iloc[idx].reset_index(drop=True)
    if top.empty:
        return MemoryRetrievalResult(
            matches=top, memory_signal=0.0, confidence=0.0,
            expected_horizon_days=horizon_days, explanation="no matches",
        )

    if scoring_config.outcome_method == "legacy_mean_sign":
        target_col = f"realised_ret_{horizon_days}d"
        if target_col in top.columns:
            rets = top[target_col].dropna().astype(float)
            if not rets.empty:
                mean_ret = float(rets.mean())
                sign_consistency = float(((rets > 0).sum() - (rets < 0).sum()) / len(rets))
                signal = float(np.clip(np.sign(mean_ret) * abs(sign_consistency), -1.0, 1.0))
                confidence = float(np.clip(top["memory_score"].mean(), 0.0, 1.0))
                outcome_diag = {
                    "n_outcomes": float(len(rets)),
                    "weighted_mean_return": mean_ret,
                    "weighted_sign_consistency": abs(sign_consistency),
                }
            else:
                signal, confidence, outcome_diag = 0.0, 0.0, {"n_outcomes": 0.0}
        else:
            signal, confidence, outcome_diag = 0.0, 0.0, {"n_outcomes": 0.0}
    else:
        signal, confidence, outcome_diag = aggregate_memory_outcomes(
            top,
            horizon_days=horizon_days,
            min_effect_abs_return=scoring_config.min_effect_abs_return,
            dispersion_penalty=scoring_config.dispersion_penalty,
        )

    horizon_prior = np.mean([_HORIZON_DAYS.get(h, 5.0) for h in top["impact_horizon"].tolist()])
    diagnostics = _diagnostics(top, outcome_diag)
    return MemoryRetrievalResult(
        matches=top,
        memory_signal=signal,
        confidence=confidence,
        expected_horizon_days=float(horizon_prior),
        explanation=f"[{backend}] top{len(top)} context_score mean={top['context_score'].mean():.3f}",
        diagnostics=diagnostics,
    )

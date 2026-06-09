from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class CausalEstimatorConfig:
    horizons: tuple[int, ...] = (1, 3, 5, 10)
    treatment_event_sim_min: float = 0.5
    control_event_sim_max: float = 0.35
    min_treated: int = 5
    min_controls: int = 5
    propensity_clip: float = 0.05
    random_state: int = 42
    outcome_model: str = "ridge"
    max_categorical_levels: int = 100
    treatment_cols: tuple[str, ...] = ("event_type", "impact_direction")
    confounder_numeric_cols: tuple[str, ...] = (
        "relevance_score",
        "importance_score",
        "confidence",
        "state_vol",
        "state_rsi",
        "state_ret20",
        "pre_pattern_ret_1d",
        "pre_pattern_ret_3d",
        "pre_pattern_ret_5d",
        "pre_pattern_ret_10d",
        "pre_pattern_vol",
        "pre_pattern_drawdown",
    )
    confounder_categorical_cols: tuple[str, ...] = ("instrument", "sector", "market_regime", "anchor_year", "anchor_month")
    propensity_numeric_cols: tuple[str, ...] = (
        "relevance_score",
        "importance_score",
        "confidence",
        "state_vol",
        "state_rsi",
        "state_ret20",
        "pre_pattern_ret_5d",
        "pre_pattern_ret_10d",
        "pre_pattern_vol",
        "pre_pattern_drawdown",
    )
    propensity_categorical_cols: tuple[str, ...] = ("sector", "market_regime", "anchor_year")


@dataclass
class LagEffectEstimate:
    horizon: int
    ate: float
    standard_error: float
    confidence: float
    n_treated: int
    n_controls: int
    effective_sample_size: float
    propensity_overlap: float
    max_smd_before: float
    max_smd_after: float
    estimator: str
    metadata: dict

    def to_dict(self) -> dict:
        return asdict(self)


def treatment_indicator(frame: pd.DataFrame, cfg: CausalEstimatorConfig) -> pd.Series:
    if "event_sim" in frame.columns:
        sim = pd.to_numeric(frame["event_sim"], errors="coerce").fillna(0.0)
        treated = sim >= float(cfg.treatment_event_sim_min)
        controls = sim <= float(cfg.control_event_sim_max)
        out = pd.Series(np.nan, index=frame.index, dtype=float)
        out.loc[treated] = 1.0
        out.loc[controls] = 0.0
        return out

    cols = [c for c in cfg.treatment_cols if c in frame.columns]
    if not cols:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    keys = frame[cols].astype(str).agg("|".join, axis=1)
    key_counts = keys.value_counts(dropna=False)
    if key_counts.empty:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    dominant_key = str(key_counts.index[0])
    return keys.eq(dominant_key).astype(float)


def augment_causal_confounders(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "pattern_vec" in out.columns:
        patterns = [_pattern_array(v) for v in out["pattern_vec"]]
        out["pre_pattern_ret_1d"] = [float(p[-1] - p[-2]) if p.size >= 2 else 0.0 for p in patterns]
        out["pre_pattern_ret_3d"] = [float(p[-1] - p[-4]) if p.size >= 4 else 0.0 for p in patterns]
        out["pre_pattern_ret_5d"] = [float(p[-1] - p[-6]) if p.size >= 6 else 0.0 for p in patterns]
        out["pre_pattern_ret_10d"] = [float(p[-1] - p[0]) if p.size >= 2 else 0.0 for p in patterns]
        out["pre_pattern_vol"] = [float(np.std(np.diff(p))) if p.size >= 3 else 0.0 for p in patterns]
        out["pre_pattern_drawdown"] = [float(np.min(p - np.maximum.accumulate(p))) if p.size >= 2 else 0.0 for p in patterns]
    if "anchor_date" in out.columns:
        dates = pd.to_datetime(out["anchor_date"], errors="coerce")
    elif "event_available_date" in out.columns:
        dates = pd.to_datetime(out["event_available_date"], errors="coerce")
    else:
        dates = pd.Series(pd.NaT, index=out.index)
    out["anchor_year"] = dates.dt.year.fillna(-1).astype(int).astype(str)
    out["anchor_month"] = dates.dt.to_period("M").astype(str).replace("NaT", "unknown")
    return out


def _pattern_array(value: object) -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value.astype(float)
    elif isinstance(value, (list, tuple)):
        arr = np.asarray(value, dtype=float)
    else:
        arr = np.zeros(0, dtype=float)
    arr = arr[np.isfinite(arr)]
    return arr


def _safe_numeric(frame: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for col in cols:
        if col in frame.columns:
            out[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
        else:
            out[col] = 0.0
    return out.fillna(out.median(numeric_only=True)).fillna(0.0)


def _design_matrix(
    frame: pd.DataFrame,
    cfg: CausalEstimatorConfig,
    numeric_cols: Sequence[str] | None = None,
    categorical_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    work = augment_causal_confounders(frame)
    numeric = _safe_numeric(work, numeric_cols or cfg.confounder_numeric_cols)
    categoricals = []
    for col in categorical_cols or cfg.confounder_categorical_cols:
        if col in work.columns:
            s = work[col].astype(str).fillna("unknown")
        else:
            s = pd.Series("unknown", index=work.index)
        counts = s.value_counts(dropna=False)
        keep = set(counts.head(max(int(cfg.max_categorical_levels), 1)).index.astype(str))
        s = s.where(s.isin(keep), other="__other__")
        categoricals.append(pd.get_dummies(s, prefix=col, dtype=float))
    if categoricals:
        return pd.concat([numeric, *categoricals], axis=1).fillna(0.0)
    return numeric


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    denom = float(np.sum(weights))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(values * weights) / denom)


def _smd(numeric: pd.DataFrame, treated: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float]:
    if numeric.empty:
        return {}
    weights_arr = np.ones(len(numeric), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    out: dict[str, float] = {}
    t_mask = treated.astype(bool)
    c_mask = ~t_mask
    if not t_mask.any() or not c_mask.any():
        return {c: float("nan") for c in numeric.columns}
    for col in numeric.columns:
        vals = numeric[col].to_numpy(dtype=float)
        tw = weights_arr[t_mask]
        cw = weights_arr[c_mask]
        tm = _weighted_mean(vals[t_mask], tw)
        cm = _weighted_mean(vals[c_mask], cw)
        tv = _weighted_mean((vals[t_mask] - tm) ** 2, tw)
        cv = _weighted_mean((vals[c_mask] - cm) ** 2, cw)
        pooled = np.sqrt(max((tv + cv) / 2.0, 1e-12))
        out[col] = float(abs(tm - cm) / pooled)
    return out


def _effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    total = float(np.sum(w))
    if total < 1e-12:
        return 0.0
    norm = w / total
    return float(1.0 / max(float(np.sum(norm * norm)), 1e-12))


def _propensity_scores(x: pd.DataFrame, treatment: np.ndarray, cfg: CausalEstimatorConfig) -> np.ndarray:
    if len(np.unique(treatment)) < 2:
        return np.full(len(treatment), 0.5, dtype=float)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=500, class_weight="balanced", random_state=cfg.random_state),
    )
    model.fit(x, treatment)
    prop = np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    clip = float(np.clip(cfg.propensity_clip, 1e-4, 0.49))
    return np.clip(prop, clip, 1.0 - clip)


def _outcome_model(cfg: CausalEstimatorConfig):
    if cfg.outcome_model == "forest":
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=cfg.random_state)
    return Ridge(alpha=1.0)


def _outcome_column(frame: pd.DataFrame, horizon: int) -> tuple[str, str]:
    abnormal_col = f"abnormal_ret_{int(horizon)}d"
    realised_col = f"realised_ret_{int(horizon)}d"
    if abnormal_col in frame.columns:
        return abnormal_col, "abnormal_return"
    return realised_col, "realised_return"


def estimate_event_lag_effect(
    frame: pd.DataFrame,
    horizon: int,
    cfg: CausalEstimatorConfig | None = None,
) -> LagEffectEstimate:
    cfg = cfg or CausalEstimatorConfig(horizons=(int(horizon),))
    target_col, outcome_source = _outcome_column(frame, int(horizon))
    if frame.empty or target_col not in frame.columns:
        return _empty_estimate(horizon, cfg, "missing_outcome")

    work = augment_causal_confounders(frame)
    work["_treatment"] = treatment_indicator(work, cfg)
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=["_treatment", target_col])
    if work.empty:
        return _empty_estimate(horizon, cfg, "empty_after_treatment")

    treatment = work["_treatment"].astype(int).to_numpy()
    n_treated = int(treatment.sum())
    n_controls = int(len(treatment) - n_treated)
    if n_treated < int(cfg.min_treated) or n_controls < int(cfg.min_controls):
        return _empty_estimate(horizon, cfg, "insufficient_overlap", n_treated, n_controls)

    x_propensity = _design_matrix(work, cfg, cfg.propensity_numeric_cols, cfg.propensity_categorical_cols)
    x_outcome = _design_matrix(work, cfg, cfg.confounder_numeric_cols, cfg.confounder_categorical_cols)
    y = work[target_col].to_numpy(dtype=float)
    prop = _propensity_scores(x_propensity, treatment, cfg)
    overlap = float(np.mean((prop > cfg.propensity_clip) & (prop < 1.0 - cfg.propensity_clip)))

    weights = treatment / prop + (1 - treatment) / (1 - prop)
    numeric = _safe_numeric(work, cfg.confounder_numeric_cols)
    smd_before = _smd(numeric, treatment)
    smd_after = _smd(numeric, treatment, weights=weights)

    model_t = _outcome_model(cfg)
    model_c = _outcome_model(cfg)
    model_t.fit(x_outcome.iloc[treatment == 1], y[treatment == 1])
    model_c.fit(x_outcome.iloc[treatment == 0], y[treatment == 0])
    mu1 = np.asarray(model_t.predict(x_outcome), dtype=float)
    mu0 = np.asarray(model_c.predict(x_outcome), dtype=float)

    pseudo = mu1 - mu0 + treatment * (y - mu1) / prop - (1 - treatment) * (y - mu0) / (1 - prop)
    ate = float(np.mean(pseudo))
    se = float(np.std(pseudo, ddof=1) / np.sqrt(len(pseudo))) if len(pseudo) > 1 else 0.0
    ess = min(_effective_sample_size(weights[treatment == 1]), _effective_sample_size(weights[treatment == 0]))
    max_before = _max_finite(smd_before.values())
    max_after = _max_finite(smd_after.values())
    balance_factor = float(np.exp(-max_after)) if np.isfinite(max_after) else 0.0
    significance = float(abs(ate) / (abs(ate) + 1.96 * se + 1e-12))
    sample_factor = float(min(1.0, np.sqrt(ess / max(float(cfg.min_treated + cfg.min_controls), 1.0))))
    confidence = float(np.clip(overlap * balance_factor * significance * sample_factor, 0.0, 1.0))

    return LagEffectEstimate(
        horizon=int(horizon),
        ate=ate,
        standard_error=se,
        confidence=confidence,
        n_treated=n_treated,
        n_controls=n_controls,
        effective_sample_size=float(ess),
        propensity_overlap=overlap,
        max_smd_before=max_before,
        max_smd_after=max_after,
        estimator="doubly_robust",
        metadata={
            "target_col": target_col,
            "outcome_source": outcome_source,
            "n_total": int(len(work)),
            "n_propensity_features": int(x_propensity.shape[1]),
            "n_outcome_features": int(x_outcome.shape[1]),
            "config": asdict(cfg),
            "smd_before": smd_before,
            "smd_after": smd_after,
        },
    )


def estimate_event_lag_effect_with_propensity(
    frame: pd.DataFrame,
    horizon: int,
    treatment: pd.Series | np.ndarray,
    propensity: pd.Series | np.ndarray,
    cfg: CausalEstimatorConfig | None = None,
) -> LagEffectEstimate:
    cfg = cfg or CausalEstimatorConfig(horizons=(int(horizon),))
    target_col, outcome_source = _outcome_column(frame, int(horizon))
    if frame.empty or target_col not in frame.columns:
        return _empty_estimate(horizon, cfg, "missing_outcome")

    work = augment_causal_confounders(frame)
    treatment_s = pd.Series(treatment, index=frame.index, dtype=float).reindex(work.index)
    propensity_s = pd.Series(propensity, index=frame.index, dtype=float).reindex(work.index)
    work["_treatment"] = treatment_s
    work["_propensity"] = propensity_s
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=["_treatment", "_propensity", target_col])
    if work.empty:
        return _empty_estimate(horizon, cfg, "empty_after_treatment")

    treatment_arr = work["_treatment"].astype(int).to_numpy()
    n_treated = int(treatment_arr.sum())
    n_controls = int(len(treatment_arr) - n_treated)
    if n_treated < int(cfg.min_treated) or n_controls < int(cfg.min_controls):
        return _empty_estimate(horizon, cfg, "insufficient_overlap", n_treated, n_controls)

    clip = float(np.clip(cfg.propensity_clip, 1e-4, 0.49))
    prop = work["_propensity"].astype(float).to_numpy()
    prop = np.clip(prop, clip, 1.0 - clip)
    x_outcome = _design_matrix(work, cfg, cfg.confounder_numeric_cols, cfg.confounder_categorical_cols)
    y = work[target_col].to_numpy(dtype=float)
    overlap = float(np.mean((prop > cfg.propensity_clip) & (prop < 1.0 - cfg.propensity_clip)))

    weights = treatment_arr / prop + (1 - treatment_arr) / (1 - prop)
    numeric = _safe_numeric(work, cfg.confounder_numeric_cols)
    smd_before = _smd(numeric, treatment_arr)
    smd_after = _smd(numeric, treatment_arr, weights=weights)

    model_t = _outcome_model(cfg)
    model_c = _outcome_model(cfg)
    model_t.fit(x_outcome.iloc[treatment_arr == 1], y[treatment_arr == 1])
    model_c.fit(x_outcome.iloc[treatment_arr == 0], y[treatment_arr == 0])
    mu1 = np.asarray(model_t.predict(x_outcome), dtype=float)
    mu0 = np.asarray(model_c.predict(x_outcome), dtype=float)

    pseudo = mu1 - mu0 + treatment_arr * (y - mu1) / prop - (1 - treatment_arr) * (y - mu0) / (1 - prop)
    ate = float(np.mean(pseudo))
    se = float(np.std(pseudo, ddof=1) / np.sqrt(len(pseudo))) if len(pseudo) > 1 else 0.0
    ess = min(_effective_sample_size(weights[treatment_arr == 1]), _effective_sample_size(weights[treatment_arr == 0]))
    max_before = _max_finite(smd_before.values())
    max_after = _max_finite(smd_after.values())
    balance_factor = float(np.exp(-max_after)) if np.isfinite(max_after) else 0.0
    significance = float(abs(ate) / (abs(ate) + 1.96 * se + 1e-12))
    sample_factor = float(min(1.0, np.sqrt(ess / max(float(cfg.min_treated + cfg.min_controls), 1.0))))
    confidence = float(np.clip(overlap * balance_factor * significance * sample_factor, 0.0, 1.0))

    return LagEffectEstimate(
        horizon=int(horizon),
        ate=ate,
        standard_error=se,
        confidence=confidence,
        n_treated=n_treated,
        n_controls=n_controls,
        effective_sample_size=float(ess),
        propensity_overlap=overlap,
        max_smd_before=max_before,
        max_smd_after=max_after,
        estimator="doubly_robust_multiclass_propensity",
        metadata={
            "target_col": target_col,
            "outcome_source": outcome_source,
            "n_total": int(len(work)),
            "n_outcome_features": int(x_outcome.shape[1]),
            "config": asdict(cfg),
            "smd_before": smd_before,
            "smd_after": smd_after,
        },
    )


def estimate_lag_effect_curve(
    frame: pd.DataFrame,
    horizons: Iterable[int] = (1, 3, 5, 10),
    cfg: CausalEstimatorConfig | None = None,
) -> dict[int, LagEffectEstimate]:
    base_cfg = cfg or CausalEstimatorConfig(horizons=tuple(int(h) for h in horizons))
    return {int(h): estimate_event_lag_effect(frame, int(h), base_cfg) for h in horizons}


def _empty_estimate(
    horizon: int,
    cfg: CausalEstimatorConfig,
    reason: str,
    n_treated: int = 0,
    n_controls: int = 0,
) -> LagEffectEstimate:
    return LagEffectEstimate(
        horizon=int(horizon),
        ate=0.0,
        standard_error=0.0,
        confidence=0.0,
        n_treated=int(n_treated),
        n_controls=int(n_controls),
        effective_sample_size=0.0,
        propensity_overlap=0.0,
        max_smd_before=float("nan"),
        max_smd_after=float("nan"),
        estimator="doubly_robust",
        metadata={"failure_reason": reason, "config": asdict(cfg)},
    )


def _max_finite(values: Iterable[float]) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan")
    return float(np.max(arr))

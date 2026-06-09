from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .estimators import (
    CausalEstimatorConfig,
    _design_matrix,
    _effective_sample_size,
    _max_finite,
    _outcome_column,
    _safe_numeric,
    _smd,
    augment_causal_confounders,
    estimate_event_lag_effect_with_propensity,
)


def _event_key(frame: pd.DataFrame) -> pd.Series:
    parts = []
    for col in ["event_type", "impact_direction"]:
        if col in frame.columns:
            parts.append(frame[col].astype(str).fillna("unknown"))
        else:
            parts.append(pd.Series("unknown", index=frame.index))
    return parts[0] + "|" + parts[1]


def _multiclass_propensity(memory_bank: pd.DataFrame, keys: pd.Series, cfg: CausalEstimatorConfig) -> pd.DataFrame:
    classes = sorted(keys.astype(str).unique().tolist())
    if len(classes) < 2:
        return pd.DataFrame(1.0, index=memory_bank.index, columns=classes)
    x = _design_matrix(memory_bank, cfg, cfg.propensity_numeric_cols, cfg.propensity_categorical_cols)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=500, class_weight="balanced", random_state=cfg.random_state),
    )
    model.fit(x, keys.astype(str))
    probs = pd.DataFrame(model.predict_proba(x), index=memory_bank.index, columns=model.classes_)
    for cls in classes:
        if cls not in probs.columns:
            probs[cls] = 0.0
    return probs[classes]


def _validity_score(confidence: float, overlap: float, balance_after: float) -> float:
    balance_score = float(np.exp(-max(float(balance_after), 0.0))) if np.isfinite(balance_after) else 0.0
    return float(np.clip(float(confidence) * float(overlap) * balance_score, 0.0, 1.0))


def _fast_max_smd(values: np.ndarray, treatment: np.ndarray, weights: np.ndarray) -> float:
    t_mask = treatment.astype(bool)
    c_mask = ~t_mask
    if values.size == 0 or not t_mask.any() or not c_mask.any():
        return float("nan")
    tw = weights[t_mask]
    cw = weights[c_mask]
    x_t = values[t_mask]
    x_c = values[c_mask]
    tw_sum = max(float(tw.sum()), 1e-12)
    cw_sum = max(float(cw.sum()), 1e-12)
    tm = (x_t * tw[:, None]).sum(axis=0) / tw_sum
    cm = (x_c * cw[:, None]).sum(axis=0) / cw_sum
    tv = (((x_t - tm) ** 2) * tw[:, None]).sum(axis=0) / tw_sum
    cv = (((x_c - cm) ** 2) * cw[:, None]).sum(axis=0) / cw_sum
    pooled = np.sqrt(np.maximum((tv + cv) / 2.0, 1e-12))
    smd = np.abs(tm - cm) / pooled
    finite = smd[np.isfinite(smd)]
    if finite.size == 0:
        return float("nan")
    return float(finite.max())


def _ipw_estimate(
    frame: pd.DataFrame,
    horizon: int,
    treatment: pd.Series,
    propensity: pd.Series,
    cfg: CausalEstimatorConfig,
) -> dict:
    target_col, outcome_source = _outcome_column(frame, int(horizon))
    work = augment_causal_confounders(frame)
    work["_treatment"] = treatment.reindex(work.index).astype(float)
    work["_propensity"] = propensity.reindex(work.index).astype(float)
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=["_treatment", "_propensity", target_col])
    if work.empty:
        return {"ate": 0.0, "standard_error": 0.0, "confidence": 0.0, "n_treated": 0, "n_controls": 0, "effective_sample_size": 0.0, "propensity_overlap": 0.0, "max_smd_before": np.nan, "max_smd_after": np.nan, "metadata": {"failure_reason": "empty_after_treatment"}}
    t = work["_treatment"].astype(int).to_numpy()
    y = work[target_col].to_numpy(dtype=float)
    n_treated = int(t.sum())
    n_controls = int(len(t) - n_treated)
    if n_treated < int(cfg.min_treated) or n_controls < int(cfg.min_controls):
        return {"ate": 0.0, "standard_error": 0.0, "confidence": 0.0, "n_treated": n_treated, "n_controls": n_controls, "effective_sample_size": 0.0, "propensity_overlap": 0.0, "max_smd_before": np.nan, "max_smd_after": np.nan, "metadata": {"failure_reason": "insufficient_overlap"}}
    clip = float(np.clip(cfg.propensity_clip, 1e-4, 0.49))
    prop = np.clip(work["_propensity"].astype(float).to_numpy(), clip, 1.0 - clip)
    treated_rate = max(float(t.mean()), 1e-12)
    control_rate = max(1.0 - treated_rate, 1e-12)
    weights = np.where(t == 1, treated_rate / prop, control_rate / (1.0 - prop))
    treated_mean = float(np.sum(weights[t == 1] * y[t == 1]) / max(float(np.sum(weights[t == 1])), 1e-12))
    control_mean = float(np.sum(weights[t == 0] * y[t == 0]) / max(float(np.sum(weights[t == 0])), 1e-12))
    pseudo = np.where(t == 1, weights * (y - control_mean), weights * (treated_mean - y))
    ate = treated_mean - control_mean
    se = float(np.std(pseudo, ddof=1) / np.sqrt(len(pseudo))) if len(pseudo) > 1 else 0.0
    numeric = _safe_numeric(work, cfg.confounder_numeric_cols)
    smd_before = _smd(numeric, t)
    smd_after = _smd(numeric, t, weights=weights)
    ess = min(_effective_sample_size(weights[t == 1]), _effective_sample_size(weights[t == 0]))
    max_before = _max_finite(smd_before.values())
    max_after = _max_finite(smd_after.values())
    overlap = float(np.mean((prop > cfg.propensity_clip) & (prop < 1.0 - cfg.propensity_clip)))
    balance_factor = float(np.exp(-max_after)) if np.isfinite(max_after) else 0.0
    significance = float(abs(ate) / (abs(ate) + 1.96 * se + 1e-12))
    sample_factor = float(min(1.0, np.sqrt(ess / max(float(cfg.min_treated + cfg.min_controls), 1.0))))
    confidence = float(np.clip(overlap * balance_factor * significance * sample_factor, 0.0, 1.0))
    return {
        "ate": float(ate),
        "standard_error": se,
        "confidence": confidence,
        "n_treated": n_treated,
        "n_controls": n_controls,
        "effective_sample_size": float(ess),
        "propensity_overlap": overlap,
        "max_smd_before": max_before,
        "max_smd_after": max_after,
        "metadata": {"target_col": target_col, "outcome_source": outcome_source, "n_total": int(len(work)), "smd_before": smd_before, "smd_after": smd_after},
    }


def annotate_memory_bank_with_ipw_effects(
    memory_bank: pd.DataFrame,
    cfg: CausalEstimatorConfig | None = None,
) -> tuple[pd.DataFrame, dict]:
    cfg = cfg or CausalEstimatorConfig()
    if memory_bank.empty:
        return memory_bank.copy(), {"n_rows": 0, "groups": []}
    out = memory_bank.copy()
    keys = _event_key(out)
    propensity = _multiclass_propensity(out, keys, cfg)
    diagnostics: dict = {
        "n_rows": int(len(out)),
        "estimator": "stabilized_ipw_multiclass_propensity",
        "config": asdict(cfg),
        "n_propensity_classes": int(propensity.shape[1]),
        "groups": [],
    }
    for h in cfg.horizons:
        out[f"causal_effect_{int(h)}d"] = np.nan
        out[f"causal_se_{int(h)}d"] = np.nan
        out[f"causal_confidence_{int(h)}d"] = 0.0
        out[f"causal_n_treated_{int(h)}d"] = 0
        out[f"causal_n_controls_{int(h)}d"] = 0
        out[f"causal_balance_after_{int(h)}d"] = np.nan
        out[f"causal_propensity_overlap_{int(h)}d"] = np.nan
        out[f"causal_validity_{int(h)}d"] = 0.0
    clip = float(np.clip(cfg.propensity_clip, 1e-4, 0.49))
    key_values = keys.astype(str).to_numpy()
    numeric = _safe_numeric(augment_causal_confounders(out), cfg.confounder_numeric_cols)
    numeric_values = numeric.to_numpy(dtype=float)
    for key, idx in keys.groupby(keys).groups.items():
        key = str(key)
        t = (key_values == key).astype(int)
        n_treated = int(t.sum())
        n_controls = int(len(t) - n_treated)
        prop = np.clip(propensity[key].to_numpy(dtype=float) if key in propensity.columns else np.zeros(len(out)), clip, 1.0 - clip)
        treated_rate = max(float(t.mean()), 1e-12)
        control_rate = max(1.0 - treated_rate, 1e-12)
        weights = np.where(t == 1, treated_rate / prop, control_rate / (1.0 - prop))
        overlap = float(np.mean((prop > cfg.propensity_clip) & (prop < 1.0 - cfg.propensity_clip)))
        ess = min(_effective_sample_size(weights[t == 1]), _effective_sample_size(weights[t == 0])) if n_treated and n_controls else 0.0
        max_after = _fast_max_smd(numeric_values, t, weights)
        max_before = _fast_max_smd(numeric_values, t, np.ones(len(t), dtype=float))
        group_diag = {"event_key": key, "n_group_rows": int(len(idx)), "horizons": {}}
        for h in cfg.horizons:
            target_col, outcome_source = _outcome_column(out, int(h))
            y = pd.to_numeric(out[target_col], errors="coerce").to_numpy(dtype=float) if target_col in out.columns else np.full(len(out), np.nan)
            valid = np.isfinite(y)
            if n_treated < int(cfg.min_treated) or n_controls < int(cfg.min_controls) or not valid.any():
                est = {"ate": 0.0, "standard_error": 0.0, "confidence": 0.0, "n_treated": n_treated, "n_controls": n_controls, "effective_sample_size": 0.0, "propensity_overlap": overlap, "max_smd_before": max_before, "max_smd_after": max_after, "metadata": {"failure_reason": "insufficient_overlap_or_outcome"}}
            else:
                tv = valid & (t == 1)
                cv = valid & (t == 0)
                tw = weights[tv]
                cw = weights[cv]
                treated_mean = float(np.sum(tw * y[tv]) / max(float(np.sum(tw)), 1e-12))
                control_mean = float(np.sum(cw * y[cv]) / max(float(np.sum(cw)), 1e-12))
                pseudo = np.zeros(int(valid.sum()), dtype=float)
                vv_t = t[valid]
                vv_y = y[valid]
                vv_w = weights[valid]
                pseudo[:] = np.where(vv_t == 1, vv_w * (vv_y - control_mean), vv_w * (treated_mean - vv_y))
                ate = treated_mean - control_mean
                se = float(np.std(pseudo, ddof=1) / np.sqrt(len(pseudo))) if len(pseudo) > 1 else 0.0
                balance_factor = float(np.exp(-max_after)) if np.isfinite(max_after) else 0.0
                significance = float(abs(ate) / (abs(ate) + 1.96 * se + 1e-12))
                sample_factor = float(min(1.0, np.sqrt(ess / max(float(cfg.min_treated + cfg.min_controls), 1.0))))
                confidence = float(np.clip(overlap * balance_factor * significance * sample_factor, 0.0, 1.0))
                est = {"ate": float(ate), "standard_error": se, "confidence": confidence, "n_treated": n_treated, "n_controls": n_controls, "effective_sample_size": float(ess), "propensity_overlap": overlap, "max_smd_before": max_before, "max_smd_after": max_after, "metadata": {"target_col": target_col, "outcome_source": outcome_source, "n_total": int(valid.sum())}}
            out.loc[idx, f"causal_effect_{int(h)}d"] = float(est["ate"])
            out.loc[idx, f"causal_se_{int(h)}d"] = float(est["standard_error"])
            out.loc[idx, f"causal_confidence_{int(h)}d"] = float(est["confidence"])
            out.loc[idx, f"causal_n_treated_{int(h)}d"] = int(est["n_treated"])
            out.loc[idx, f"causal_n_controls_{int(h)}d"] = int(est["n_controls"])
            out.loc[idx, f"causal_balance_after_{int(h)}d"] = float(est["max_smd_after"])
            out.loc[idx, f"causal_propensity_overlap_{int(h)}d"] = float(est["propensity_overlap"])
            validity = _validity_score(float(est["confidence"]), float(est["propensity_overlap"]), float(est["max_smd_after"]))
            out.loc[idx, f"causal_validity_{int(h)}d"] = validity
            group_diag["horizons"][str(h)] = {"horizon": int(h), "estimator": "stabilized_ipw_multiclass_propensity", "causal_validity": validity, **est}
        diagnostics["groups"].append(group_diag)
    out["causal_effect_estimator"] = "stabilized_ipw_multiclass_propensity"
    out["causal_effect_treatment"] = keys
    return out, diagnostics


def annotate_memory_bank_with_causal_effects(
    memory_bank: pd.DataFrame,
    cfg: CausalEstimatorConfig | None = None,
) -> tuple[pd.DataFrame, dict]:
    cfg = cfg or CausalEstimatorConfig()
    if memory_bank.empty:
        return memory_bank.copy(), {"n_rows": 0, "groups": []}

    out = memory_bank.copy()
    keys = _event_key(out)
    propensity = _multiclass_propensity(out, keys, cfg)
    diagnostics: dict = {
        "n_rows": int(len(out)),
        "estimator": "doubly_robust_multiclass_propensity",
        "config": asdict(cfg),
        "n_propensity_classes": int(propensity.shape[1]),
        "groups": [],
    }
    for h in cfg.horizons:
        out[f"causal_effect_{int(h)}d"] = np.nan
        out[f"causal_se_{int(h)}d"] = np.nan
        out[f"causal_confidence_{int(h)}d"] = 0.0
        out[f"causal_n_treated_{int(h)}d"] = 0
        out[f"causal_n_controls_{int(h)}d"] = 0
        out[f"causal_balance_after_{int(h)}d"] = np.nan
        out[f"causal_propensity_overlap_{int(h)}d"] = np.nan
        out[f"causal_validity_{int(h)}d"] = 0.0

    for key, idx in keys.groupby(keys).groups.items():
        treatment = keys.eq(str(key)).astype(float)
        treatment_propensity = propensity[str(key)] if str(key) in propensity.columns else pd.Series(0.0, index=out.index)
        estimates = {
            int(h): estimate_event_lag_effect_with_propensity(out, int(h), treatment, treatment_propensity, cfg)
            for h in cfg.horizons
        }
        group_diag = {"event_key": str(key), "n_group_rows": int(len(idx)), "horizons": {}}
        for h, est in estimates.items():
            out.loc[idx, f"causal_effect_{h}d"] = float(est.ate)
            out.loc[idx, f"causal_se_{h}d"] = float(est.standard_error)
            out.loc[idx, f"causal_confidence_{h}d"] = float(est.confidence)
            out.loc[idx, f"causal_n_treated_{h}d"] = int(est.n_treated)
            out.loc[idx, f"causal_n_controls_{h}d"] = int(est.n_controls)
            out.loc[idx, f"causal_balance_after_{h}d"] = float(est.max_smd_after)
            out.loc[idx, f"causal_propensity_overlap_{h}d"] = float(est.propensity_overlap)
            validity = _validity_score(float(est.confidence), float(est.propensity_overlap), float(est.max_smd_after))
            out.loc[idx, f"causal_validity_{h}d"] = validity
            est_dict = est.to_dict()
            est_dict["causal_validity"] = validity
            group_diag["horizons"][str(h)] = est_dict
        diagnostics["groups"].append(group_diag)

    out["causal_effect_estimator"] = "doubly_robust_multiclass_propensity"
    out["causal_effect_treatment"] = keys
    return out, diagnostics

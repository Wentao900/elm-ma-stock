from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import numpy as np
import pandas as pd

from .estimators import CausalEstimatorConfig, estimate_event_lag_effect


def pretrend_outcomes(memory_bank: pd.DataFrame, horizons: Iterable[int]) -> pd.DataFrame:
    out = memory_bank.copy()
    if "instrument" not in out.columns or "anchor_date" not in out.columns:
        return out
    out["anchor_date"] = pd.to_datetime(out["anchor_date"], errors="coerce")
    out = out.sort_values(["instrument", "anchor_date"]).reset_index(drop=True)
    base = pd.to_numeric(out.get("realised_ret_1d", 0.0), errors="coerce")
    for h in horizons:
        out[f"placebo_pre_ret_{int(h)}d"] = base.groupby(out["instrument"]).shift(int(h))
    return out


def _dominant_event_keys(frame: pd.DataFrame, min_count: int) -> list[str]:
    keys = frame.get("event_type", pd.Series("unknown", index=frame.index)).astype(str) + "|" + frame.get(
        "impact_direction", pd.Series("unknown", index=frame.index)
    ).astype(str)
    counts = keys.value_counts()
    return [str(k) for k, v in counts.items() if int(v) >= int(min_count)]


def _with_event_sim_for_key(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    out = frame.copy()
    keys = out.get("event_type", pd.Series("unknown", index=out.index)).astype(str) + "|" + out.get(
        "impact_direction", pd.Series("unknown", index=out.index)
    ).astype(str)
    out["event_sim"] = np.where(keys.eq(str(key)), 1.0, 0.0)
    return out


def _rename_outcome(frame: pd.DataFrame, source_col: str, horizon: int) -> pd.DataFrame:
    out = frame.copy()
    out = out.drop(columns=[f"abnormal_ret_{int(horizon)}d"], errors="ignore")
    out[f"realised_ret_{int(horizon)}d"] = pd.to_numeric(out[source_col], errors="coerce")
    return out


def run_causal_placebos(
    memory_bank: pd.DataFrame,
    cfg: CausalEstimatorConfig | None = None,
    random_state: int = 42,
) -> dict:
    cfg = cfg or CausalEstimatorConfig()
    rng = np.random.default_rng(int(random_state))
    min_count = max(int(cfg.min_treated), int(cfg.min_controls))
    keys = _dominant_event_keys(memory_bank, min_count=min_count)
    pretrend = pretrend_outcomes(memory_bank, cfg.horizons)
    diagnostics = {
        "estimator": "doubly_robust",
        "config": asdict(cfg),
        "n_rows": int(len(memory_bank)),
        "event_keys": {},
    }

    shuffled = memory_bank.copy()
    if len(shuffled) > 0:
        for col in ["event_type", "impact_direction"]:
            if col in shuffled.columns:
                shuffled[col] = rng.permutation(shuffled[col].to_numpy())

    time_placebo = memory_bank.copy()
    if "anchor_date" in time_placebo.columns:
        time_placebo = time_placebo.sort_values("anchor_date").reset_index(drop=True)
        for col in ["event_type", "impact_direction"]:
            if col in time_placebo.columns and len(time_placebo) > 0:
                time_placebo[col] = np.roll(time_placebo[col].to_numpy(), max(1, len(time_placebo) // 5))

    for key in keys:
        diagnostics["event_keys"][key] = {}
        for h in cfg.horizons:
            observed = estimate_event_lag_effect(_with_event_sim_for_key(memory_bank, key), int(h), cfg)
            event_shuffle = estimate_event_lag_effect(_with_event_sim_for_key(shuffled, key), int(h), cfg)
            time_shift = estimate_event_lag_effect(_with_event_sim_for_key(time_placebo, key), int(h), cfg)
            pre_col = f"placebo_pre_ret_{int(h)}d"
            if pre_col in pretrend.columns:
                pretrend_frame = _rename_outcome(_with_event_sim_for_key(pretrend, key), pre_col, int(h))
                pretrend_est = estimate_event_lag_effect(pretrend_frame, int(h), cfg)
            else:
                pretrend_est = None
            diagnostics["event_keys"][key][str(h)] = {
                "observed": observed.to_dict(),
                "event_shuffle": event_shuffle.to_dict(),
                "time_shift": time_shift.to_dict(),
                "pretrend": pretrend_est.to_dict() if pretrend_est is not None else None,
                "abs_effect_ratios": {
                    "event_shuffle_vs_observed": _ratio(event_shuffle.ate, observed.ate),
                    "time_shift_vs_observed": _ratio(time_shift.ate, observed.ate),
                    "pretrend_vs_observed": _ratio(pretrend_est.ate, observed.ate) if pretrend_est is not None else None,
                },
            }
    diagnostics["summary"] = _summarise_placebos(diagnostics)
    return diagnostics


def _ratio(placebo: float, observed: float) -> float | None:
    denom = abs(float(observed))
    if denom < 1e-12:
        return None
    return float(abs(float(placebo)) / denom)


def _summarise_placebos(diagnostics: dict) -> dict:
    ratios: dict[str, list[float]] = {"event_shuffle": [], "time_shift": [], "pretrend": []}
    observed_effects: list[float] = []
    for horizons in diagnostics.get("event_keys", {}).values():
        for item in horizons.values():
            observed = item.get("observed", {})
            observed_effects.append(abs(float(observed.get("ate", 0.0))))
            ratio_map = item.get("abs_effect_ratios", {})
            for src, dst in [
                ("event_shuffle_vs_observed", "event_shuffle"),
                ("time_shift_vs_observed", "time_shift"),
                ("pretrend_vs_observed", "pretrend"),
            ]:
                val = ratio_map.get(src)
                if val is not None and np.isfinite(float(val)):
                    ratios[dst].append(float(val))
    return {
        "mean_abs_observed_effect": float(np.mean(observed_effects)) if observed_effects else 0.0,
        "median_event_shuffle_ratio": float(np.median(ratios["event_shuffle"])) if ratios["event_shuffle"] else None,
        "median_time_shift_ratio": float(np.median(ratios["time_shift"])) if ratios["time_shift"] else None,
        "median_pretrend_ratio": float(np.median(ratios["pretrend"])) if ratios["pretrend"] else None,
        "n_effect_tests": int(len(observed_effects)),
    }

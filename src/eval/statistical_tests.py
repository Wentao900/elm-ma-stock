"""Robust inference helpers for daily experiment-delta series."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class InferenceResult:
    mean: float
    nw_t: float
    nw_p: float
    nw_se: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    sign_p: float
    perm_p: float
    n: int


def _clean(values: pd.Series | np.ndarray | list[float]) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def newey_west_t(values: pd.Series | np.ndarray | list[float], lag: int) -> tuple[float, float, float]:
    vals = _clean(values)
    n = len(vals)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    centred = vals - vals.mean()
    gamma0 = float(np.dot(centred, centred) / n)
    var = gamma0
    max_lag = min(max(int(lag), 0), n - 1)
    for k in range(1, max_lag + 1):
        gamma = float(np.dot(centred[k:], centred[:-k]) / n)
        weight = 1.0 - k / (max_lag + 1.0)
        var += 2.0 * weight * gamma
    se = float(np.sqrt(max(var, 0.0) / n))
    t_stat = float(vals.mean() / se) if se > 1e-12 else float("nan")
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if np.isfinite(t_stat) else float("nan")
    return t_stat, p_value, se


def moving_block_bootstrap_ci(
    values: pd.Series | np.ndarray | list[float],
    *,
    block_size: int,
    num_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    vals = _clean(values)
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan")
    block_size = max(1, min(int(block_size), n))
    starts = np.arange(0, n - block_size + 1)
    rng = np.random.default_rng(seed)
    means = np.empty(int(num_bootstrap), dtype=float)
    n_blocks = int(np.ceil(n / block_size))
    for i in range(int(num_bootstrap)):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        sample = np.concatenate([vals[s : s + block_size] for s in chosen])[:n]
        means[i] = float(sample.mean())
    return float(np.quantile(means, alpha / 2.0)), float(np.quantile(means, 1.0 - alpha / 2.0))


def sign_test_p(values: pd.Series | np.ndarray | list[float]) -> float:
    vals = _clean(values)
    vals = vals[vals != 0]
    n = len(vals)
    if n == 0:
        return float("nan")
    positives = int((vals > 0).sum())
    return float(stats.binomtest(positives, n=n, p=0.5, alternative="two-sided").pvalue)


def sign_flip_permutation_p(
    values: pd.Series | np.ndarray | list[float],
    *,
    num_permutations: int = 2000,
    seed: int = 42,
) -> float:
    vals = _clean(values)
    n = len(vals)
    if n == 0:
        return float("nan")
    observed = abs(float(vals.mean()))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(int(num_permutations)):
        signs = rng.choice(np.array([-1.0, 1.0]), size=n, replace=True)
        if abs(float((vals * signs).mean())) >= observed - 1e-15:
            count += 1
    return float((count + 1) / (int(num_permutations) + 1))


def benjamini_hochberg(p_values: pd.Series | np.ndarray | list[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    mask = np.isfinite(p)
    vals = p[mask]
    m = len(vals)
    if m == 0:
        return out
    order = np.argsort(vals)
    ranked = vals[order]
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    out[mask] = restored
    return out


def infer_daily_delta(
    values: pd.Series | np.ndarray | list[float],
    *,
    nw_lag: int,
    block_size: int,
    num_bootstrap: int = 2000,
    num_permutations: int = 2000,
    seed: int = 42,
) -> InferenceResult:
    vals = _clean(values)
    nw_t, nw_p, nw_se = newey_west_t(vals, nw_lag)
    ci_low, ci_high = moving_block_bootstrap_ci(
        vals,
        block_size=block_size,
        num_bootstrap=num_bootstrap,
        seed=seed,
    )
    return InferenceResult(
        mean=float(vals.mean()) if len(vals) else float("nan"),
        nw_t=nw_t,
        nw_p=nw_p,
        nw_se=nw_se,
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        sign_p=sign_test_p(vals),
        perm_p=sign_flip_permutation_p(vals, num_permutations=num_permutations, seed=seed),
        n=int(len(vals)),
    )

from __future__ import annotations

import numpy as np

from src.eval.statistical_tests import (
    benjamini_hochberg,
    moving_block_bootstrap_ci,
    newey_west_t,
    sign_flip_permutation_p,
)


def test_newey_west_returns_finite_values():
    vals = np.array([0.01, 0.02, -0.01, 0.03, 0.01, -0.02])
    t_stat, p_value, se = newey_west_t(vals, lag=2)
    assert np.isfinite(t_stat)
    assert 0.0 <= p_value <= 1.0
    assert se >= 0.0


def test_bootstrap_and_permutation_are_deterministic():
    vals = np.linspace(-0.02, 0.03, 12)
    assert np.allclose(
        moving_block_bootstrap_ci(vals, block_size=3, num_bootstrap=50, seed=7),
        moving_block_bootstrap_ci(vals, block_size=3, num_bootstrap=50, seed=7),
    )
    assert np.isclose(
        sign_flip_permutation_p(vals, num_permutations=50, seed=7),
        sign_flip_permutation_p(vals, num_permutations=50, seed=7),
    )


def test_benjamini_hochberg_bounded_and_ordered():
    p = np.array([0.01, 0.02, 0.20, np.nan])
    adj = benjamini_hochberg(p)
    assert np.isnan(adj[-1])
    assert np.all((adj[:-1] >= 0.0) & (adj[:-1] <= 1.0))
    assert adj[0] <= adj[1] <= adj[2]

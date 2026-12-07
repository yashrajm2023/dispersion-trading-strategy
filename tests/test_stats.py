"""Tests for the stats module: Sharpe, bootstrap CI, PSR, DSR, walk-forward."""

from __future__ import annotations

import numpy as np
import pytest

from dispersion.stats import (
    bootstrap_sharpe_ci,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    walk_forward_splits,
)


def _synthetic_returns(sharpe_annual: float, n: int = 1000, seed: int = 42) -> np.ndarray:
    """Draw IID daily returns with a known annualized Sharpe."""
    rng = np.random.default_rng(seed)
    daily_sr = sharpe_annual / np.sqrt(252)
    sigma = 0.01
    mu = daily_sr * sigma
    return rng.normal(mu, sigma, size=n)


def test_sharpe_ratio_recovers_known_value():
    # Sampling std of an annualized Sharpe estimate at n=5000 is ~ sqrt(252/n)
    # ~= 0.22, so a 0.4 tolerance covers roughly 2 standard errors.
    r = _synthetic_returns(sharpe_annual=1.5, n=5000)
    assert sharpe_ratio(r) == pytest.approx(1.5, abs=0.4)


def test_sharpe_zero_std_returns_zero():
    r = np.full(100, 0.001)
    assert sharpe_ratio(r) == 0.0


def test_sharpe_rejects_too_few_observations():
    assert np.isnan(sharpe_ratio(np.array([0.01])))


def test_bootstrap_sharpe_ci_covers_point_estimate():
    r = _synthetic_returns(sharpe_annual=1.0, n=1000, seed=1)
    point, lo, hi = bootstrap_sharpe_ci(r, n_resamples=500, rng_seed=1)
    assert lo < point < hi
    # 95% CI width at n=1000 with block bootstrap; keep this generous because
    # block resampling over-covers relative to IID, especially at small n.
    assert hi - lo < 2.5


def test_bootstrap_sharpe_ci_rejects_tiny_sample():
    with pytest.raises(ValueError):
        bootstrap_sharpe_ci(np.array([0.01, 0.02, 0.03]))


def test_psr_above_zero_benchmark_is_high_for_positive_sharpe():
    r = _synthetic_returns(sharpe_annual=2.0, n=2000)
    psr = probabilistic_sharpe_ratio(r, sr_benchmark=0.0)
    assert psr > 0.95


def test_psr_above_lofty_benchmark_is_low():
    r = _synthetic_returns(sharpe_annual=0.2, n=2000)
    psr = probabilistic_sharpe_ratio(r, sr_benchmark=3.0)
    assert psr < 0.05


def test_dsr_penalizes_many_trials():
    r = _synthetic_returns(sharpe_annual=1.0, n=1000, seed=7)
    dsr_few = deflated_sharpe_ratio(r, n_trials=1, trial_sharpe_std=0.5)
    dsr_many = deflated_sharpe_ratio(r, n_trials=1000, trial_sharpe_std=0.5)
    assert dsr_few >= dsr_many  # more trials -> harder to clear the bar


def test_dsr_rejects_zero_trials():
    r = _synthetic_returns(1.0, n=500)
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(r, n_trials=0)


def test_walk_forward_splits_expanding_window():
    splits = list(walk_forward_splits(n_obs=100, initial_train=40, test_size=20, expanding=True))
    assert len(splits) == 3
    (tr0, te0), (tr1, te1), (tr2, te2) = splits
    assert tr0 == slice(0, 40)
    assert te0 == slice(40, 60)
    assert tr1 == slice(0, 60)
    assert te1 == slice(60, 80)
    assert tr2 == slice(0, 80)
    assert te2 == slice(80, 100)


def test_walk_forward_splits_rolling_window():
    splits = list(walk_forward_splits(n_obs=100, initial_train=40, test_size=20, expanding=False))
    assert len(splits) == 3
    # Rolling: the train slice length stays constant.
    for tr, _ in splits:
        assert tr.stop - tr.start == 40


def test_walk_forward_splits_empty_when_not_enough_obs():
    splits = list(walk_forward_splits(n_obs=10, initial_train=40, test_size=20))
    assert splits == []

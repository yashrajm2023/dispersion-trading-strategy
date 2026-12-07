"""Tests for the OU fit."""

from __future__ import annotations

import numpy as np
import pytest

from dispersion.ou import fit_ou


def _simulate_ou(
    kappa: float,
    theta: float,
    sigma: float,
    dt: float = 1.0,
    n: int = 5000,
    x0: float | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Exact discrete-time OU simulation."""
    rng = np.random.default_rng(seed)
    b = np.exp(-kappa * dt)
    a = theta * (1.0 - b)
    noise_sd = sigma * np.sqrt((1.0 - b * b) / (2.0 * kappa))
    x = np.empty(n)
    x[0] = x0 if x0 is not None else theta
    noise = rng.normal(0.0, noise_sd, size=n - 1)
    for i in range(1, n):
        x[i] = a + b * x[i - 1] + noise[i - 1]
    return x


def test_fit_ou_recovers_known_parameters():
    true_kappa, true_theta, true_sigma = 0.5, 0.3, 0.2
    x = _simulate_ou(true_kappa, true_theta, true_sigma, dt=1.0, n=10_000, seed=42)
    fit = fit_ou(x, dt=1.0)
    assert fit.kappa == pytest.approx(true_kappa, rel=0.15)
    assert fit.theta == pytest.approx(true_theta, abs=0.05)
    assert fit.sigma == pytest.approx(true_sigma, rel=0.15)


def test_half_life_matches_formula():
    true_kappa = 0.4
    x = _simulate_ou(kappa=true_kappa, theta=0.0, sigma=0.1, n=5000, seed=1)
    fit = fit_ou(x)
    assert fit.half_life == pytest.approx(np.log(2.0) / fit.kappa)


def test_fit_rejects_explosive_series():
    # An explosive AR(1) with b > 1 is not an OU process; fit must refuse.
    rng = np.random.default_rng(0)
    n = 500
    x = np.empty(n)
    x[0] = 0.0
    for i in range(1, n):
        x[i] = 1.02 * x[i - 1] + rng.normal(0, 1)
    with pytest.raises(ValueError):
        fit_ou(x)


def test_fit_warns_on_random_walk_via_long_half_life():
    # A random walk CAN pass the (0, 1) check in finite samples because of
    # small-sample OLS bias, but the implied half-life is enormous. Document
    # that: this test ensures the user has a way to reject a RW post-hoc.
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 1, size=500))
    try:
        fit = fit_ou(x)
    except ValueError:
        return  # Either rejecting or returning a huge half-life is fine.
    # If the fit succeeds, it should report a half-life much longer than the
    # 10-day signal horizon a typical mean-reversion strategy would target.
    assert fit.half_life > 50


def test_fit_rejects_too_few_observations():
    with pytest.raises(ValueError):
        fit_ou(np.array([1.0, 2.0]))


def test_fit_handles_nans():
    x = _simulate_ou(0.5, 0.0, 0.1, n=1000, seed=3)
    x[::50] = np.nan
    fit = fit_ou(x)
    assert fit.kappa > 0
    assert fit.half_life > 0

"""Correctness tests for the Black-Scholes pricer and Greeks.

Covers put-call parity, closed-form intrinsic edge cases, and finite-difference
checks for each Greek against the pricer.
"""

from __future__ import annotations

import numpy as np
import pytest

from dispersion.black_scholes import bs_price, delta, gamma, theta, vega

# A grid of market conditions that exercises ATM, ITM and OTM strikes with a
# range of maturities and vols.
_GRID = [
    (100.0, 90.0, 0.25, 0.05, 0.20),
    (100.0, 100.0, 0.50, 0.03, 0.30),
    (100.0, 110.0, 1.00, 0.01, 0.15),
    (250.0, 240.0, 0.10, 0.06, 0.40),
    (40000.0, 40100.0, 0.08, 0.065, 0.18),
]


@pytest.mark.parametrize(("F", "K", "T", "r", "sigma"), _GRID)
def test_put_call_parity(F, K, T, r, sigma):
    c = bs_price(F, K, T, r, sigma, "call")
    p = bs_price(F, K, T, r, sigma, "put")
    disc = np.exp(-r * T)
    # Black-76 parity: C - P = disc * (F - K)
    assert c - p == pytest.approx(disc * (F - K), rel=1e-10, abs=1e-8)


def test_intrinsic_at_expiry():
    F, K = 100.0, 95.0
    assert bs_price(F, K, 0.0, 0.05, 0.2, "call") == pytest.approx(5.0)
    assert bs_price(F, K, 0.0, 0.05, 0.2, "put") == pytest.approx(0.0)
    assert bs_price(90.0, K, 0.0, 0.05, 0.2, "put") == pytest.approx(5.0)


def test_zero_vol_degenerates_to_discounted_intrinsic():
    c = bs_price(100.0, 95.0, 0.5, 0.05, 0.0, "call")
    assert c == pytest.approx(np.exp(-0.05 * 0.5) * 5.0, rel=1e-10)


def test_vectorized_inputs_broadcast():
    F = np.array([100.0, 110.0, 120.0])
    K = 100.0
    prices = bs_price(F, K, 0.5, 0.03, 0.25, "call")
    assert prices.shape == (3,)
    assert np.all(np.diff(prices) > 0)  # call price increases in F


@pytest.mark.parametrize(("F", "K", "T", "r", "sigma"), _GRID)
def test_delta_matches_finite_difference(F, K, T, r, sigma):
    h = F * 1e-5
    fd = (bs_price(F + h, K, T, r, sigma, "call") - bs_price(F - h, K, T, r, sigma, "call")) / (2 * h)
    analytic = delta(F, K, T, r, sigma, "call")
    assert float(analytic) == pytest.approx(float(fd), rel=1e-4, abs=1e-6)


@pytest.mark.parametrize(("F", "K", "T", "r", "sigma"), _GRID)
def test_gamma_matches_finite_difference(F, K, T, r, sigma):
    h = F * 1e-4
    fd = (
        bs_price(F + h, K, T, r, sigma, "call")
        - 2 * bs_price(F, K, T, r, sigma, "call")
        + bs_price(F - h, K, T, r, sigma, "call")
    ) / (h * h)
    analytic = gamma(F, K, T, r, sigma, "call")
    assert float(analytic) == pytest.approx(float(fd), rel=1e-3, abs=1e-6)


@pytest.mark.parametrize(("F", "K", "T", "r", "sigma"), _GRID)
def test_vega_matches_finite_difference(F, K, T, r, sigma):
    h = 1e-5
    fd = (bs_price(F, K, T, r, sigma + h, "call") - bs_price(F, K, T, r, sigma - h, "call")) / (2 * h)
    analytic = vega(F, K, T, r, sigma, "call")
    assert float(analytic) == pytest.approx(float(fd), rel=1e-5, abs=1e-6)


@pytest.mark.parametrize(("F", "K", "T", "r", "sigma"), _GRID)
def test_theta_sign_is_negative_for_long_call(F, K, T, r, sigma):
    th = theta(F, K, T, r, sigma, "call")
    # Long options bleed theta before expiry.
    assert float(th) < 0


def test_rejects_unknown_option_type():
    with pytest.raises(ValueError):
        bs_price(100, 100, 0.5, 0.05, 0.2, "CALLZ")

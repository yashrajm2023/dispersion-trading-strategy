"""Tests for the implied-vol solver.

A good IV solver must round-trip prices to very tight tolerance and refuse
quotes outside no-arbitrage bounds. Both conditions matter in practice: a
silent failure on either corrupts every downstream correlation calculation.
"""

from __future__ import annotations

import pytest

from dispersion.black_scholes import bs_price
from dispersion.iv_solver import implied_vol

_GRID = [
    (100.0, 90.0, 0.25, 0.05, 0.20, "call"),
    (100.0, 100.0, 0.50, 0.03, 0.30, "put"),
    (100.0, 110.0, 1.00, 0.01, 0.15, "call"),
    (250.0, 240.0, 0.10, 0.06, 0.40, "put"),
    (40000.0, 40100.0, 0.08, 0.065, 0.18, "call"),
]


@pytest.mark.parametrize(("F", "K", "T", "r", "sigma", "kind"), _GRID)
def test_round_trip_price_iv_price(F, K, T, r, sigma, kind):
    price = float(bs_price(F, K, T, r, sigma, kind))
    iv = implied_vol(price, F, K, T, r, kind)
    assert iv == pytest.approx(sigma, abs=1e-6)


def test_rejects_zero_time_to_expiry():
    with pytest.raises(ValueError):
        implied_vol(1.0, 100, 100, 0.0, 0.05, "call")


def test_rejects_price_below_intrinsic():
    # Intrinsic for an ITM forward-call is disc * (F - K).
    with pytest.raises(ValueError):
        implied_vol(0.01, 110.0, 100.0, 0.5, 0.05, "call")


def test_rejects_price_above_upper_bound():
    # Upper bound is disc * F for a call.
    with pytest.raises(ValueError):
        implied_vol(1_000.0, 100.0, 100.0, 0.5, 0.05, "call")

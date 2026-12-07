"""Tests for the risk module: portfolio Greeks and scenario PnL."""

from __future__ import annotations

import pandas as pd
import pytest

from dispersion.risk import Leg, portfolio_greeks, scenario_pnl


def _straddle_long(F=100.0, K=100.0, T=0.25, r=0.0, sigma=0.20, qty=1, mult=1):
    return [
        Leg(F=F, K=K, T=T, r=r, sigma=sigma, option_type="call", qty=qty, multiplier=mult),
        Leg(F=F, K=K, T=T, r=r, sigma=sigma, option_type="put", qty=qty, multiplier=mult),
    ]


def test_long_atm_straddle_is_near_delta_neutral():
    # An ATM Black-76 straddle has a small positive delta of roughly 2*N(d1) - 1,
    # where d1 = 0.5 * sigma * sqrt(T). For sigma=20%, T=0.25, that's ~0.04,
    # so the net is close to zero but not exactly. We check the sign-of-greek
    # pattern instead and bound |delta| to a loose tolerance.
    greeks = portfolio_greeks(_straddle_long())
    assert abs(greeks["delta"]) < 0.1
    # Positive gamma, positive vega, negative theta on a long straddle.
    assert greeks["gamma"] > 0
    assert greeks["vega"] > 0
    assert greeks["theta"] < 0


def test_short_straddle_flips_gamma_and_vega():
    long_g = portfolio_greeks(_straddle_long(qty=1))
    short_g = portfolio_greeks(_straddle_long(qty=-1))
    assert short_g["gamma"] == pytest.approx(-long_g["gamma"])
    assert short_g["vega"] == pytest.approx(-long_g["vega"])
    assert short_g["theta"] == pytest.approx(-long_g["theta"])


def test_scenario_pnl_zero_shock_is_zero():
    legs = _straddle_long()
    grid = scenario_pnl(legs, spot_shocks=[0.0], vol_shocks=[0.0])
    assert grid.shape == (1, 1)
    assert grid.iloc[0, 0] == pytest.approx(0.0, abs=1e-8)


def test_scenario_pnl_long_straddle_profits_on_big_move():
    legs = _straddle_long()
    grid = scenario_pnl(legs, spot_shocks=[-0.10, 0.0, 0.10], vol_shocks=[0.0])
    # Both tails of the spot grid are profitable for a long straddle.
    assert grid.loc[-0.10, 0.0] > 0
    assert grid.loc[0.10, 0.0] > 0
    assert grid.loc[0.0, 0.0] == pytest.approx(0.0, abs=1e-6)


def test_scenario_pnl_long_straddle_profits_on_vol_spike():
    legs = _straddle_long()
    grid = scenario_pnl(legs, spot_shocks=[0.0], vol_shocks=[-0.05, 0.0, 0.05])
    assert grid.loc[0.0, 0.05] > 0
    assert grid.loc[0.0, -0.05] < 0


def test_scenario_pnl_multiplier_scales_output():
    unit = scenario_pnl(_straddle_long(mult=1), spot_shocks=[0.05], vol_shocks=[0.0])
    lot = scenario_pnl(_straddle_long(mult=40), spot_shocks=[0.05], vol_shocks=[0.0])
    assert lot.iloc[0, 0] == pytest.approx(40 * unit.iloc[0, 0], rel=1e-10)


def test_scenario_pnl_returns_dataframe_with_named_axes():
    grid = scenario_pnl(_straddle_long())
    assert isinstance(grid, pd.DataFrame)
    assert grid.index.name == "spot_shock"
    assert grid.columns.name == "vol_shock"

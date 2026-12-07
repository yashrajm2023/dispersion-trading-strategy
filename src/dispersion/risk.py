"""Portfolio Greek aggregation and scenario PnL.

A dispersion basket has a long-short vol structure where the index vega
nets against the component vega, but gamma, theta and vega don't cancel to
zero — they leave a residual exposure that the signal is implicitly a bet
on. This module reports that residual so the trader can see what they are
actually holding.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dispersion.black_scholes import bs_price, delta, gamma, theta, vega


@dataclass(frozen=True)
class Leg:
    """One option leg in a basket.

    `qty` is signed: positive means long, negative means short. `multiplier`
    is the contract multiplier — in Indian index options that's the lot
    size, since NSE quotes premium per unit, not per lot.
    """

    F: float
    K: float
    T: float
    r: float
    sigma: float
    option_type: str
    qty: int
    multiplier: int = 1


def portfolio_greeks(legs: Iterable[Leg]) -> dict[str, float]:
    """Sum delta, gamma, vega, and theta across a basket of legs.

    Per-leg greeks are scaled by `qty * multiplier` so the aggregates are in
    the same unit as realized PnL.
    """
    agg = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    for leg in legs:
        scale = leg.qty * leg.multiplier
        agg["delta"] += scale * float(delta(leg.F, leg.K, leg.T, leg.r, leg.sigma, leg.option_type))
        agg["gamma"] += scale * float(gamma(leg.F, leg.K, leg.T, leg.r, leg.sigma, leg.option_type))
        agg["vega"] += scale * float(vega(leg.F, leg.K, leg.T, leg.r, leg.sigma, leg.option_type))
        agg["theta"] += scale * float(theta(leg.F, leg.K, leg.T, leg.r, leg.sigma, leg.option_type))
    return agg


def _revalue(leg: Leg, F_new: float, sigma_new: float) -> float:
    """Reprice one leg at shocked spot and vol, return signed value."""
    scale = leg.qty * leg.multiplier
    return scale * float(bs_price(F_new, leg.K, leg.T, leg.r, sigma_new, leg.option_type))


def scenario_pnl(
    legs: Iterable[Leg],
    spot_shocks: Iterable[float] = (-0.05, -0.02, 0.0, 0.02, 0.05),
    vol_shocks: Iterable[float] = (-0.05, -0.02, 0.0, 0.02, 0.05),
) -> pd.DataFrame:
    """PnL grid for the basket under joint spot and vol shocks.

    `spot_shocks` are fractional changes to each leg's forward (the whole
    universe moves together — a crude but informative first cut). `vol_shocks`
    are ADDITIVE to each leg's sigma (0.02 = +2 vol points).

    Returns
    -------
    DataFrame indexed by spot shock, columns by vol shock, values in PnL
    currency.
    """
    legs_list = list(legs)
    baseline = sum(_revalue(leg, leg.F, leg.sigma) for leg in legs_list)

    spot_arr = np.asarray(list(spot_shocks), dtype=float)
    vol_arr = np.asarray(list(vol_shocks), dtype=float)
    out = np.empty((spot_arr.size, vol_arr.size))

    for i, ds in enumerate(spot_arr):
        for j, dv in enumerate(vol_arr):
            shocked = sum(
                _revalue(leg, leg.F * (1.0 + ds), max(leg.sigma + dv, 1e-6))
                for leg in legs_list
            )
            out[i, j] = shocked - baseline

    return pd.DataFrame(
        out,
        index=pd.Index(spot_arr, name="spot_shock"),
        columns=pd.Index(vol_arr, name="vol_shock"),
    )


__all__ = ["Leg", "portfolio_greeks", "scenario_pnl"]

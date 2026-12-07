"""Dispersion trading strategy on BankNifty and its constituents."""

from dispersion.black_scholes import (
    bs_price,
    delta,
    gamma,
    rho,
    theta,
    vega,
)
from dispersion.costs import CostModel, leg_cost, round_to_lot, round_trip_cost
from dispersion.iv_solver import implied_vol
from dispersion.ou import OUFit, fit_ou
from dispersion.risk import Leg, portfolio_greeks, scenario_pnl
from dispersion.signals import dirty_implied_correlation
from dispersion.stats import (
    bootstrap_sharpe_ci,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    walk_forward_splits,
)

__all__ = [
    # Pricing
    "bs_price",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "implied_vol",
    # Signal
    "dirty_implied_correlation",
    # Costs
    "CostModel",
    "leg_cost",
    "round_to_lot",
    "round_trip_cost",
    # Stats
    "sharpe_ratio",
    "bootstrap_sharpe_ci",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "walk_forward_splits",
    # OU
    "OUFit",
    "fit_ou",
    # Risk
    "Leg",
    "portfolio_greeks",
    "scenario_pnl",
]

__version__ = "0.2.0"

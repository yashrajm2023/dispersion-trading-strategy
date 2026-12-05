"""Dispersion trading strategy on BankNifty and its constituents."""

from dispersion.black_scholes import (
    bs_price,
    delta,
    gamma,
    rho,
    theta,
    vega,
)
from dispersion.iv_solver import implied_vol
from dispersion.signals import dirty_implied_correlation

__all__ = [
    "bs_price",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "implied_vol",
    "dirty_implied_correlation",
]

__version__ = "0.1.0"

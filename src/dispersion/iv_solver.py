"""Implied volatility solver via Brent's method.

Given an observed option price, invert the Black-76 pricer to recover the
annualized volatility `sigma`. Scalar-only; wrap with `numpy.vectorize` or a
loop for arrays — this keeps the error-handling per-row explicit, which is
what you want when calibrating a real chain.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq

from dispersion.black_scholes import bs_price

_SIGMA_LO = 1e-6
_SIGMA_HI = 5.0  # 500% vol upper bracket — ample for any traded option.


def implied_vol(
    price: float,
    F: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    """Return the Black-76 implied volatility for a single quote.

    Raises
    ------
    ValueError
        If `T <= 0`, if the quoted price is outside no-arbitrage bounds, or if
        the root cannot be bracketed inside [1e-6, 5.0].
    """
    if T <= 0:
        raise ValueError(f"Time to expiry must be positive, got T={T}")

    disc = math.exp(-r * T)
    is_call = option_type.strip().lower() in ("c", "call", "ce")

    # No-arb bounds for a Black-76 option.
    if is_call:
        lower = disc * max(F - K, 0.0)
        upper = disc * F
    else:
        lower = disc * max(K - F, 0.0)
        upper = disc * K

    if price < lower - tol:
        raise ValueError(f"Price {price} below intrinsic {lower:.6f}; no real IV exists.")
    if price > upper + tol:
        raise ValueError(f"Price {price} above upper bound {upper:.6f}; no real IV exists.")

    def objective(sigma: float) -> float:
        return float(bs_price(F, K, T, r, sigma, option_type)) - price

    f_lo = objective(_SIGMA_LO)
    f_hi = objective(_SIGMA_HI)
    if f_lo * f_hi > 0:
        raise ValueError(
            f"Cannot bracket IV in [{_SIGMA_LO}, {_SIGMA_HI}] "
            f"for price={price}, F={F}, K={K}, T={T}, type={option_type}."
        )

    return brentq(objective, _SIGMA_LO, _SIGMA_HI, xtol=tol, maxiter=max_iter)

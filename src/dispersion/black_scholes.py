"""Vectorized Black-Scholes pricer and Greeks for European options.

Follows the standard Black (1976) formulation on the forward price `F`, so the
same functions value index and single-stock options priced on futures. All
inputs broadcast under NumPy rules; `T` is in years, `r` is continuously
compounded, `sigma` is annualized.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

_CALL = ("c", "call", "ce")
_PUT = ("p", "put", "pe")

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _is_call(option_type: str) -> bool:
    t = option_type.strip().lower()
    if t in _CALL:
        return True
    if t in _PUT:
        return False
    raise ValueError(f"Unknown option type: {option_type!r}. Use 'call'/'put' or 'CE'/'PE'.")


def _d1_d2(F, K, T, sigma):
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    # Guard tiny T and sigma to avoid div-by-zero; callers should pass T > 0.
    T_safe = np.maximum(T, 1e-12)
    sig_safe = np.maximum(sigma, 1e-12)
    sqrtT = np.sqrt(T_safe)
    d1 = (np.log(F / K) + 0.5 * sig_safe * sig_safe * T_safe) / (sig_safe * sqrtT)
    d2 = d1 - sig_safe * sqrtT
    return d1, d2, sqrtT, sig_safe


def bs_price(F, K, T, r, sigma, option_type: str = "call"):
    """Black-76 price of a European option on a forward/futures.

    Parameters
    ----------
    F : float or array
        Forward / futures price of the underlying.
    K : float or array
        Strike price.
    T : float or array
        Time to expiry in years.
    r : float or array
        Continuously-compounded risk-free rate.
    sigma : float or array
        Annualized volatility.
    option_type : str
        'call' / 'CE' or 'put' / 'PE'.

    Returns
    -------
    ndarray
        Option price. Intrinsic value is returned when T <= 0.
    """
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    call = _is_call(option_type)
    disc = np.exp(-r * np.maximum(T, 0.0))

    # Intrinsic for expired / zero-vol options.
    intrinsic = disc * np.maximum(F - K, 0.0) if call else disc * np.maximum(K - F, 0.0)

    d1, d2, _, _ = _d1_d2(F, K, T, sigma)
    if call:
        price = disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        price = disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))

    degenerate = (T <= 0) | (sigma <= 0)
    return np.where(degenerate, intrinsic, price)


def delta(F, K, T, r, sigma, option_type: str = "call"):
    """Option delta with respect to the forward price `F`."""
    call = _is_call(option_type)
    d1, _, _, _ = _d1_d2(F, K, T, sigma)
    disc = np.exp(-np.asarray(r, dtype=float) * np.maximum(np.asarray(T, dtype=float), 0.0))
    raw = norm.cdf(d1) if call else (norm.cdf(d1) - 1.0)
    out = disc * raw
    # Degenerate: expired option has delta 0 (OTM) or +/-1 (ITM, discounted).
    T_arr = np.asarray(T, dtype=float)
    F_arr = np.asarray(F, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    itm = (F_arr > K_arr) if call else (F_arr < K_arr)
    sign = 1.0 if call else -1.0
    degenerate = T_arr <= 0
    return np.where(degenerate, np.where(itm, sign * disc, 0.0), out)


def gamma(F, K, T, r, sigma, option_type: str = "call"):
    """Option gamma. Identical for calls and puts; option_type kept for API symmetry."""
    _ = _is_call(option_type)  # validates argument
    d1, _, sqrtT, sig_safe = _d1_d2(F, K, T, sigma)
    disc = np.exp(-np.asarray(r, dtype=float) * np.maximum(np.asarray(T, dtype=float), 0.0))
    F_arr = np.asarray(F, dtype=float)
    pdf = np.exp(-0.5 * d1 * d1) / _SQRT_2PI
    out = disc * pdf / (F_arr * sig_safe * sqrtT)
    return np.where(np.asarray(T, dtype=float) <= 0, 0.0, out)


def vega(F, K, T, r, sigma, option_type: str = "call"):
    """Vega per unit volatility (i.e., per 1.0, not per 1%)."""
    _ = _is_call(option_type)
    d1, _, sqrtT, _ = _d1_d2(F, K, T, sigma)
    disc = np.exp(-np.asarray(r, dtype=float) * np.maximum(np.asarray(T, dtype=float), 0.0))
    F_arr = np.asarray(F, dtype=float)
    pdf = np.exp(-0.5 * d1 * d1) / _SQRT_2PI
    out = disc * F_arr * pdf * sqrtT
    return np.where(np.asarray(T, dtype=float) <= 0, 0.0, out)


def theta(F, K, T, r, sigma, option_type: str = "call"):
    """Theta per year. Divide by 365 for daily decay."""
    call = _is_call(option_type)
    d1, d2, _, sig_safe = _d1_d2(F, K, T, sigma)
    T_arr = np.asarray(T, dtype=float)
    r_arr = np.asarray(r, dtype=float)
    F_arr = np.asarray(F, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    disc = np.exp(-r_arr * np.maximum(T_arr, 0.0))
    pdf = np.exp(-0.5 * d1 * d1) / _SQRT_2PI
    term1 = -disc * F_arr * pdf * sig_safe / (2.0 * np.sqrt(np.maximum(T_arr, 1e-12)))
    if call:
        term2 = r_arr * disc * (F_arr * norm.cdf(d1) - K_arr * norm.cdf(d2))
    else:
        term2 = -r_arr * disc * (K_arr * norm.cdf(-d2) - F_arr * norm.cdf(-d1))
    out = term1 - term2
    return np.where(T_arr <= 0, 0.0, out)


def rho(F, K, T, r, sigma, option_type: str = "call"):
    """Rho under the Black-76 model: rho = -T * price."""
    T_arr = np.asarray(T, dtype=float)
    price = bs_price(F, K, T, r, sigma, option_type)
    return -T_arr * price

"""Ornstein-Uhlenbeck fit for mean-reverting series.

The continuous-time OU process is

    dX_t = kappa * (theta - X_t) dt + sigma dW_t.

Discretized on uniform time steps `dt`, the transition reduces to an AR(1)
regression:

    X_{t+1} = a + b * X_t + eps,
    b = exp(-kappa * dt),
    a = theta * (1 - b),
    Var(eps) = sigma^2 * (1 - b^2) / (2 * kappa).

We fit (a, b) with OLS and back out (kappa, theta, sigma). The half-life
`log(2) / kappa` is the headline statistic: how many time steps the series
takes to close half the distance to its long-run mean. For a signal to be
tradeable, the half-life has to be short enough that a mean-reverting bet
pays before costs eat the edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OUFit:
    kappa: float       # mean-reversion speed (per unit time of `dt`)
    theta: float       # long-run mean
    sigma: float       # diffusion vol
    half_life: float   # log(2) / kappa, in units of `dt`
    r_squared: float   # R^2 of the AR(1) regression


def fit_ou(series: np.ndarray, dt: float = 1.0) -> OUFit:
    """Fit OU parameters by OLS on the AR(1) transition equation.

    Parameters
    ----------
    series : array
        Observed time series (NaNs are dropped). At least 3 observations
        required; realistically 50+ for stable estimates.
    dt : float
        Time step between consecutive observations in the same units you
        want `kappa` reported in (e.g. 1.0 for daily data gives daily
        reversion speed and a half-life in days).

    Raises
    ------
    ValueError
        If fewer than 3 finite observations, or if OLS yields a
        non-reverting (b <= 0 or b >= 1) estimate — the series does not
        support a mean-reverting model under this fit.
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        raise ValueError(f"fit_ou needs at least 3 observations; got {x.size}")

    x_t = x[:-1]
    x_tp1 = x[1:]

    # OLS: x_tp1 = a + b * x_t
    x_bar = x_t.mean()
    y_bar = x_tp1.mean()
    sxx = np.sum((x_t - x_bar) ** 2)
    if sxx == 0:
        raise ValueError("Series has zero variance; cannot fit OU.")
    sxy = np.sum((x_t - x_bar) * (x_tp1 - y_bar))
    b = sxy / sxx
    a = y_bar - b * x_bar

    if not (0.0 < b < 1.0):
        raise ValueError(
            f"OLS slope b={b:.4f} outside (0, 1); series does not look mean-reverting "
            "under an OU AR(1) fit. Rescale or difference the series."
        )

    resid = x_tp1 - (a + b * x_t)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((x_tp1 - y_bar) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    kappa = -np.log(b) / dt
    theta = a / (1.0 - b)
    var_eps = ss_res / max(x_t.size - 2, 1)
    sigma = float(np.sqrt(var_eps * 2.0 * kappa / (1.0 - b ** 2)))
    half_life = float(np.log(2.0) / kappa)

    return OUFit(kappa=float(kappa), theta=float(theta), sigma=sigma, half_life=half_life, r_squared=float(r2))


__all__ = ["OUFit", "fit_ou"]

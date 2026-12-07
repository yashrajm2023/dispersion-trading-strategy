"""Dirty implied correlation and derived signals.

The "dirty" implied correlation of an index relative to its constituents is

    rho_impl = (sigma_I^2 - sum_i w_i^2 sigma_i^2) / (2 * sum_{i<j} w_i w_j sigma_i sigma_j)

where sigma_I is the index implied vol, sigma_i are component implied vols
and w_i are the weights the components enter the index at. It is "dirty"
because it collapses the full pairwise correlation matrix into one number
assuming every off-diagonal pair shares the same correlation.

The strategy trades this quantity's mean reversion.
"""

from __future__ import annotations

import numpy as np


def dirty_implied_correlation(
    index_iv: float | np.ndarray,
    component_ivs: np.ndarray,
    weights: np.ndarray,
) -> float | np.ndarray:
    """Compute the dirty implied correlation.

    Parameters
    ----------
    index_iv : float or array
        Implied vol of the index. If an array, its last axis must align with
        the leading axis of a 2D `component_ivs` (one row per date).
    component_ivs : array
        Implied vols of the components. Shape `(n,)` for a single snapshot or
        `(T, n)` for a time series.
    weights : array
        Component weights, shape `(n,)`. Not required to sum to 1 — a basket
        covering less than the full index just scales the numerator and
        denominator consistently.
    """
    weights = np.asarray(weights, dtype=float)
    component_ivs = np.asarray(component_ivs, dtype=float)
    index_iv = np.asarray(index_iv, dtype=float)

    if component_ivs.shape[-1] != weights.shape[0]:
        raise ValueError(
            f"component_ivs last axis ({component_ivs.shape[-1]}) must match "
            f"weights length ({weights.shape[0]})."
        )

    idx_var = index_iv * index_iv
    own_term = np.sum((weights * weights) * (component_ivs * component_ivs), axis=-1)

    # Cross term: sum_{i != j} w_i w_j sigma_i sigma_j = (sum w_i sigma_i)^2 - sum (w_i sigma_i)^2
    wsig = weights * component_ivs
    sum_wsig = np.sum(wsig, axis=-1)
    cross_full = sum_wsig * sum_wsig - np.sum(wsig * wsig, axis=-1)
    # 2 * sum_{i<j} = sum_{i != j}, so the denominator is `cross_full` as written.
    denom = cross_full

    # Guard against degenerate baskets (all zeros or a single component).
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (idx_var - own_term) / denom
        rho = np.where(np.abs(denom) < 1e-12, np.nan, rho)
    return rho


def zscore(series: np.ndarray, window: int) -> np.ndarray:
    """Rolling z-score of a 1D array over `window` observations.

    NaN until `window - 1` observations have accumulated. Used to drive mean-
    reversion signals on the implied correlation series.
    """
    x = np.asarray(series, dtype=float)
    n = x.shape[0]
    if window < 2:
        raise ValueError("window must be at least 2")
    out = np.full(n, np.nan)
    if n < window:
        return out
    for i in range(window - 1, n):
        w = x[i - window + 1 : i + 1]
        mu = np.nanmean(w)
        sd = np.nanstd(w, ddof=1)
        out[i] = (x[i] - mu) / sd if sd > 0 else 0.0
    return out


__all__ = ["dirty_implied_correlation", "zscore"]

"""Statistical rigor for strategy evaluation.

Four building blocks that separate "I ran a backtest" from "I know whether
the result is real":

- `sharpe_ratio` — annualized Sharpe from a return series.
- `bootstrap_sharpe_ci` — circular-block bootstrap for a non-parametric CI,
  which respects the serial dependence in daily returns (an IID bootstrap
  overstates confidence).
- `probabilistic_sharpe_ratio` (PSR) — the probability that the true Sharpe
  exceeds a reference level, accounting for the sample's skewness and excess
  kurtosis. See Bailey & López de Prado (2012).
- `deflated_sharpe_ratio` (DSR) — PSR adjusted for the number of trials run
  during research. This is the one quant managers actually ask about,
  because it is the only metric that protects against picking the lucky
  parameter set out of many tried. See López de Prado (2014).
- `walk_forward_splits` — iterator over (train, test) index ranges for an
  expanding-window walk-forward evaluation.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from scipy.stats import norm, skew


def sharpe_ratio(
    returns: np.ndarray,
    periods_per_year: int = 252,
    rf_per_period: float = 0.0,
) -> float:
    """Annualized Sharpe of a per-period return series.

    Parameters
    ----------
    returns : array
        Per-period returns (fractional, not percent).
    periods_per_year : int
        252 for daily, 52 for weekly, 12 for monthly.
    rf_per_period : float
        Risk-free rate for one period, in the same units as `returns`.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return float("nan")
    excess = r - rf_per_period
    sd = np.std(excess, ddof=1)
    # Compare against the scale of the series — np.std of nominally constant
    # floats can land at ~1e-19 instead of exact zero.
    if sd <= 1e-12 * max(abs(np.mean(excess)), 1.0):
        return 0.0
    return float(np.mean(excess) / sd * np.sqrt(periods_per_year))


def bootstrap_sharpe_ci(
    returns: np.ndarray,
    periods_per_year: int = 252,
    rf_per_period: float = 0.0,
    n_resamples: int = 2000,
    block_length: int | None = None,
    confidence: float = 0.95,
    rng_seed: int | None = None,
) -> tuple[float, float, float]:
    """Circular-block bootstrap CI for the annualized Sharpe.

    The block length defaults to `ceil(n ** (1/3))` — Politis & Romano's
    rule of thumb for stationary series — which preserves short-run
    autocorrelation that an IID resample would destroy.

    Returns
    -------
    (point_estimate, lower, upper)
        Point estimate on the full sample plus the bootstrap percentile CI.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 10:
        raise ValueError(f"Need at least 10 observations; got {n}")

    if block_length is None:
        block_length = max(1, int(np.ceil(n ** (1 / 3))))

    rng = np.random.default_rng(rng_seed)
    starts = rng.integers(0, n, size=(n_resamples, int(np.ceil(n / block_length))))

    sharps = np.empty(n_resamples)
    for i, row in enumerate(starts):
        # Circular block bootstrap: wrap indices modulo n.
        idx = np.concatenate([(s + np.arange(block_length)) % n for s in row])[:n]
        sharps[i] = sharpe_ratio(r[idx], periods_per_year, rf_per_period)

    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(sharps, [alpha, 1 - alpha])
    point = sharpe_ratio(r, periods_per_year, rf_per_period)
    return float(point), float(lo), float(hi)


def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    sr_benchmark: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Probability that the true (annualized) Sharpe exceeds `sr_benchmark`.

    Adjusts the standard-error of the Sharpe estimate for the sample's
    skewness and excess kurtosis — ignoring either overstates significance
    on return distributions with fat tails or negative skew.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 3:
        return float("nan")

    sr_hat_per_period = sharpe_ratio(r, periods_per_year=1)  # per-period estimate
    sr_bench_per_period = sr_benchmark / np.sqrt(periods_per_year)

    sk = skew(r, bias=False)
    # Pearson excess kurtosis (not Fisher's); subtract 3 to get excess.
    m2 = np.mean((r - r.mean()) ** 2)
    m4 = np.mean((r - r.mean()) ** 4)
    kurt_excess = m4 / (m2 * m2) - 3.0

    denom = np.sqrt(
        (1.0 - sk * sr_hat_per_period + 0.25 * kurt_excess * sr_hat_per_period**2) / (n - 1)
    )
    if denom == 0 or not np.isfinite(denom):
        return float("nan")
    z = (sr_hat_per_period - sr_bench_per_period) / denom
    return float(norm.cdf(z))


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    trial_sharpe_std: float | None = None,
    periods_per_year: int = 252,
) -> float:
    """Deflated Sharpe Ratio: PSR with a trials-adjusted benchmark.

    `n_trials` is the number of independent strategy variants evaluated
    during research (e.g. parameter grid points). The benchmark Sharpe is
    the maximum expected under the null if `n_trials` IID Sharpes with
    cross-sectional standard deviation `trial_sharpe_std` had been drawn.
    When `trial_sharpe_std` is None we fall back to Bailey & López de
    Prado's convention of using the sample's own annualized Sharpe as an
    informal scale — note that this is coarse; supply the real cross-trial
    std if you have one.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be at least 1; got {n_trials}")
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]

    sr_hat = sharpe_ratio(r, periods_per_year=periods_per_year)
    scale = trial_sharpe_std if trial_sharpe_std is not None else abs(sr_hat)
    if scale == 0 or not np.isfinite(scale):
        scale = 1.0

    euler_gamma = 0.5772156649015329
    e = np.e
    # Expected max of n_trials IID standard normals (Mertens 2002 approximation).
    emax = (1.0 - euler_gamma) * norm.ppf(1.0 - 1.0 / n_trials) + euler_gamma * norm.ppf(
        1.0 - 1.0 / (n_trials * e)
    )
    sr_bench = scale * emax
    return probabilistic_sharpe_ratio(r, sr_benchmark=sr_bench, periods_per_year=periods_per_year)


def walk_forward_splits(
    n_obs: int,
    initial_train: int,
    test_size: int,
    expanding: bool = True,
) -> Iterator[tuple[slice, slice]]:
    """Yield (train, test) index slices for walk-forward evaluation.

    An `expanding` window grows the train set each step; set it False to
    use a rolling fixed-size window of length `initial_train` instead.
    """
    if initial_train < 1 or test_size < 1:
        raise ValueError("initial_train and test_size must be positive")
    if initial_train + test_size > n_obs:
        return
    start = 0
    train_end = initial_train
    while train_end + test_size <= n_obs:
        train_start = 0 if expanding else max(0, train_end - initial_train)
        yield slice(train_start, train_end), slice(train_end, train_end + test_size)
        train_end += test_size
        start += test_size


__all__ = [
    "sharpe_ratio",
    "bootstrap_sharpe_ci",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "walk_forward_splits",
]

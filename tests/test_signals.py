"""Tests for dirty implied correlation and rolling z-score."""

from __future__ import annotations

import numpy as np
import pytest

from dispersion.signals import dirty_implied_correlation, zscore


def test_degenerate_identical_vols_give_unit_correlation():
    # With every component vol equal to the index vol, the dirty correlation
    # collapses to 1 regardless of weights (as long as weights sum to 1).
    n = 5
    weights = np.full(n, 1.0 / n)
    sigma = 0.25
    rho = dirty_implied_correlation(sigma, np.full(n, sigma), weights)
    assert rho == pytest.approx(1.0, abs=1e-10)


def test_rho_in_reasonable_range_for_realistic_inputs():
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    comp = np.array([0.22, 0.25, 0.30, 0.28])
    idx = 0.20
    rho = dirty_implied_correlation(idx, comp, weights)
    assert -1.5 <= rho <= 1.5  # deliberately wide; real values live near [0, 1]


def test_vectorized_time_series_shape():
    weights = np.array([0.5, 0.3, 0.2])
    comp = np.array([[0.20, 0.22, 0.24], [0.21, 0.23, 0.25], [0.19, 0.20, 0.23]])
    idx = np.array([0.18, 0.19, 0.17])
    rho = dirty_implied_correlation(idx, comp, weights)
    assert rho.shape == (3,)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        dirty_implied_correlation(0.2, np.array([0.2, 0.3]), np.array([0.5, 0.3, 0.2]))


def test_zscore_rolling_window_shape_and_nans():
    data = np.arange(10, dtype=float)
    z = zscore(data, window=5)
    assert z.shape == (10,)
    assert np.all(np.isnan(z[:4]))
    assert not np.isnan(z[4])


def test_zscore_on_constant_series_is_zero():
    data = np.full(10, 3.14)
    z = zscore(data, window=4)
    # Once the window fills, std is zero → function returns 0 (not NaN).
    assert z[-1] == 0.0

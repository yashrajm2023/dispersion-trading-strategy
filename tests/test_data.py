"""Tests for the data-loading and ATM-selection helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from dispersion.data import atm_rows, filter_by_symbol, next_trading_day


def _make_frame() -> pd.DataFrame:
    rows = []
    # Two trading days, two strikes each, both CE and PE legs.
    for day in ("2024-01-01", "2024-01-02"):
        for strike, close in [(100, 2.0), (105, 1.0), (110, 0.5)]:
            for otype in ("CE", "PE"):
                rows.append(
                    {
                        "Symbol": "XYZ",
                        "Date": pd.Timestamp(day),
                        "Expiry": pd.Timestamp("2024-01-25"),
                        "Option Type": otype,
                        "Strike Price": float(strike),
                        "Close": close,
                        "Open Int": 100,
                        "futures_price": 104.0,  # ATM is 105
                        "time_to_expiry": 24,
                    }
                )
    return pd.DataFrame(rows)


def test_atm_rows_picks_strike_closest_to_futures():
    df = _make_frame()
    out = atm_rows(df)
    assert set(out["Strike Price"].unique()) == {105.0}
    # Both CE and PE legs survive for both days.
    assert len(out) == 4


def test_atm_rows_handles_empty_frame():
    empty = pd.DataFrame(columns=["Date", "Strike Price", "futures_price"])
    assert atm_rows(empty).empty


def test_next_trading_day_returns_next_date_within_window():
    df = _make_frame()
    nxt = next_trading_day(df, pd.Timestamp("2024-01-01"))
    assert nxt == pd.Timestamp("2024-01-02")


def test_next_trading_day_returns_none_when_outside_window():
    df = _make_frame()
    nxt = next_trading_day(df, pd.Timestamp("2024-01-02"), window_days=1)
    assert nxt is None


def test_filter_by_symbol_raises_on_empty_match():
    df = _make_frame()
    with pytest.raises(ValueError):
        filter_by_symbol(df, "NOPE")

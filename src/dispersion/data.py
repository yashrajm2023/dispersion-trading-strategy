"""Option-chain loading, cleaning, and ATM-strike selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_REQUIRED_COLUMNS = (
    "Symbol",
    "Date",
    "Expiry",
    "Option Type",
    "Strike Price",
    "Close",
    "Open Int",
    "futures_price",
)


def load_option_chain(csv_path: str | Path) -> pd.DataFrame:
    """Load a raw EOD option-chain CSV and keep only the columns we use.

    Rows with zero open interest are dropped — the standard way to strip out
    inactive strikes before any aggregation runs on top. Date and Expiry are
    parsed to pandas timestamps and `time_to_expiry` (days) is attached.
    """
    df = pd.read_csv(csv_path)

    missing = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV {csv_path} is missing required columns: {missing}. "
            f"See data/README.md for the expected schema."
        )

    df = df.loc[df["Open Int"] != 0].copy()
    df = df[list(_REQUIRED_COLUMNS)]
    df["Date"] = pd.to_datetime(df["Date"])
    df["Expiry"] = pd.to_datetime(df["Expiry"])
    df["time_to_expiry"] = (df["Expiry"] - df["Date"]).dt.days
    return df


def atm_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows whose strike is closest to the futures price per `Date`.

    The ATM filter runs per (Date) group so a single frame holding both calls
    and puts keeps both legs of the ATM straddle on every day.
    """
    if df.empty:
        return df
    distance = (df["futures_price"] - df["Strike Price"]).abs()
    df = df.assign(_dist=distance)
    min_per_day = df.groupby("Date")["_dist"].transform("min")
    out = df.loc[df["_dist"] == min_per_day].drop(columns="_dist")
    return out.sort_values("Date").reset_index(drop=True)


def next_trading_day(df: pd.DataFrame, trade_date: pd.Timestamp, window_days: int = 20):
    """Return the first `Date` in `df` strictly after `trade_date` within `window_days`.

    Returns None when no subsequent trading day falls inside the window — used
    by the backtester to guard the final rows of the sample.
    """
    future = df[(df["Date"] > trade_date) & (df["Date"] <= trade_date + pd.Timedelta(days=window_days))]
    if future.empty:
        return None
    return future["Date"].min()


def filter_by_symbol(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Narrow a mixed-symbol frame to a single ticker, preserving order."""
    out = df[df["Symbol"] == symbol].copy()
    if out.empty:
        raise ValueError(f"No rows for symbol {symbol!r} in frame.")
    return out


__all__ = [
    "load_option_chain",
    "atm_rows",
    "next_trading_day",
    "filter_by_symbol",
]


# Guards against silent numeric breakage when pandas changes default dtypes.
def _sanity() -> None:
    assert np.issubdtype(pd.Series([1.0]).dtype, np.floating)


_sanity()

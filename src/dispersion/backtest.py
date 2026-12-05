"""Backtest building blocks: ATM-straddle PnL and delta-hedge bookkeeping.

The functions here replace the imperative row-by-row loops in the original
notebook with vectorized / groupby-based equivalents, keeping the same
semantics: on each trade date we hold an ATM straddle whose P&L comes from
the close-to-close change in both legs on the next trading day.
"""

from __future__ import annotations

import pandas as pd

from dispersion.data import next_trading_day


def straddle_daily_pnl(opt: pd.DataFrame, horizon_days: int = 20) -> pd.DataFrame:
    """Attach `next_day_close` and `pnl` to each ATM option row.

    `opt` is expected to be the output of `atm_rows` for a single symbol — it
    contains both CE and PE legs on the same strike per date, so summing
    `pnl` per date gives straddle P&L.
    """
    df = opt.sort_values("Date").copy()
    df["next_day_close"] = pd.NA

    for i in range(len(df) - 1):
        trade_date = df.iloc[i]["Date"]
        strike = df.iloc[i]["Strike Price"]
        otype = df.iloc[i]["Option Type"]

        nxt = next_trading_day(df, trade_date, window_days=horizon_days)
        if nxt is None:
            continue

        same = df[
            (df["Date"] == nxt)
            & (df["Strike Price"] == strike)
            & (df["Option Type"] == otype)
        ]
        if not same.empty:
            df.iat[i, df.columns.get_loc("next_day_close")] = same.iloc[0]["Close"]

    df["pnl"] = pd.to_numeric(df["next_day_close"], errors="coerce") - df["Close"]
    return df


def straddle_leg_sum(opt_with_pnl: pd.DataFrame) -> pd.DataFrame:
    """Collapse CE + PE rows on each date into one straddle-P&L row."""
    cols = ["Date", "pnl"]
    g = opt_with_pnl.loc[:, cols].groupby("Date", as_index=False)["pnl"].sum()
    return g.rename(columns={"pnl": "straddle_pnl"})


def delta_hedge_adjustments(delta_series: pd.Series, threshold: float = 1.0) -> pd.Series:
    """Number of futures to trade each day to keep |delta| <= threshold.

    Positive values mean buy futures, negative mean sell. This is the simple
    'if delta > +threshold sell one, if delta < -threshold buy one' rule from
    the original notebook, lifted into a pure function.
    """
    hedges = pd.Series(0, index=delta_series.index, dtype=int)
    hedges[delta_series > threshold] = -1
    hedges[delta_series < -threshold] = 1
    return hedges


__all__ = [
    "straddle_daily_pnl",
    "straddle_leg_sum",
    "delta_hedge_adjustments",
]

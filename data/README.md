# Data

CSV inputs for the backtest live in this folder. They are **not** checked into
git (see `.gitignore`); drop them here locally.

## Expected files

| File | Description |
|---|---|
| `BankNifty_Options_Data.csv` | Daily EOD option chain for BANKNIFTY and its top-5 constituents. |
| `BankNifty_Preprocessed_Options_Data.csv` | Pre-computed implied volatility and delta per ATM option (optional; otherwise computed from `src/dispersion/black_scholes.py`). |

## Schema

Every row of the raw options CSV must contain at least:

| Column | Type | Notes |
|---|---|---|
| `Symbol` | string | e.g. `BANKNIFTY`, `HDFCBANK`, `ICICIBANK`, `KOTAKBANK`, `SBIN`, `AXISBANK` |
| `Date` | ISO date | Trading date |
| `Expiry` | ISO date | Option expiry date |
| `Option Type` | string | `CE` (call) or `PE` (put) |
| `Strike Price` | float | |
| `Close` | float | Option close price |
| `Open Int` | int | Open interest (rows with 0 OI are dropped) |
| `futures_price` | float | Underlying futures close price on `Date` |

## Where to get the data

NSE publishes end-of-day bhavcopies at <https://www.nseindia.com/all-reports>.
A loader that fetches and normalises them is a planned Tier 2 addition —
until then, place pre-cleaned CSVs here matching the schema above.

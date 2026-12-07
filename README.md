# Dispersion Trading on BankNifty

[![CI](https://github.com/yashrajm2023/dispersion-trading-strategy/actions/workflows/ci.yml/badge.svg)](https://github.com/yashrajm2023/dispersion-trading-strategy/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

A reproducible dispersion-trading research stack built around BankNifty and its
top-5 constituents. The project prices options with a hand-rolled vectorized
Black-76 pricer, inverts implied vol with Brent's method, computes a dirty
implied correlation series, and generates a mean-reversion signal that drives
a long-component-vol / short-index-vol basket trade.

Everything lives in a tested Python package (`src/dispersion/`); the notebook
is a thin walkthrough that imports from it.

## Strategy thesis

The implied correlation embedded in index option prices tends to trade at a
*premium* to the correlation realized by the index's constituents. Market
makers systematically buy correlation to hedge the index skew they take on,
and investors buy index puts for crash protection — both behaviours bid up
index vol relative to the vol of the basket. The premium mean-reverts: over
short windows, extreme readings in the implied correlation revert toward
their rolling mean faster than directional vol does.

A dispersion trade monetizes that premium by selling index variance and
buying constituent variance in a weight-matched basket. The two legs cancel
most of the directional and systematic vol exposure, leaving a cleaner bet on
*correlation* itself. We trade the residual with a z-score signal on the
rolling implied-correlation series.

## Math

The **dirty implied correlation** of an index with respect to its $n$
constituents, with weights $w_i$ and implied vols $\sigma_i$, is

$$
\rho_{\text{impl}} \;=\;
\frac{\sigma_I^2 - \sum_{i=1}^n w_i^2 \sigma_i^2}{2 \sum_{i < j} w_i w_j \sigma_i \sigma_j}
$$

where $\sigma_I$ is the index implied vol. It is "dirty" because every
off-diagonal of the full pairwise correlation matrix is assumed equal — a
scalar proxy for the structure of co-movement. Values near 1 imply the index
is nearly explained by its components moving together; values near 0 imply
much of the index vol is idiosyncratic to its constituents. See Bossu (2014)
and Driessen–Maenhout–Vilkov (2009) for formal treatments.

The ATM straddle leg of each symbol is priced under Black (1976) on the
forward:

$$
C \;=\; e^{-rT}\bigl[F\,\Phi(d_1) - K\,\Phi(d_2)\bigr], \qquad
d_{1,2} = \frac{\ln(F/K) \pm \tfrac{1}{2}\sigma^2 T}{\sigma\sqrt{T}}
$$

## Repo layout

```
dispersion-trading-strategy/
├── src/dispersion/              # Importable package
│   ├── black_scholes.py         # Vectorized Black-76 pricer + Greeks
│   ├── iv_solver.py             # Brent-method IV inversion with no-arb guards
│   ├── data.py                  # CSV loading, ATM selection, calendar helpers
│   ├── signals.py               # Dirty implied correlation, rolling z-score
│   ├── backtest.py              # Straddle PnL, delta-hedge adjustments
│   ├── constants.py             # Basket weights and lot sizes
│   ├── costs.py                 # Transaction cost model (bid-ask, STT, stamp, GST, lot rounding)
│   ├── stats.py                 # Sharpe, bootstrap CI, PSR, Deflated Sharpe, walk-forward
│   ├── ou.py                    # Ornstein-Uhlenbeck fit and half-life
│   └── risk.py                  # Portfolio Greeks, scenario PnL grid
├── tests/                       # pytest suite (83 tests, run in <3s)
├── data/                        # CSV inputs (gitignored; see data/README.md)
├── Dispersion_Trading_Strategy_in_BankNifty_and_its_constituents.ipynb
├── pyproject.toml
├── requirements.txt
└── .github/workflows/ci.yml
```

## Reproducing

```bash
git clone https://github.com/yashrajm2023/dispersion-trading-strategy.git
cd dispersion-trading-strategy
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                 # 48 tests, ~2s
```

To re-run the backtest end-to-end, place the option-chain CSVs described in
[`data/README.md`](./data/README.md) under `data/`, then open
`Dispersion_Trading_Strategy_in_BankNifty_and_its_constituents.ipynb`.

## Evaluation methodology

The results of a dispersion backtest are only meaningful once you can defend
the numbers. This repo ships the machinery for that defence:

### Cost model (`dispersion.costs`)

Every leg pays bid-ask + slippage (bps of premium), exchange transaction
charge, SEBI fee, STT (sell side) or stamp duty (buy side), GST on
chargeable fees, and a flat per-order brokerage. `round_to_lot` snaps
weight-targeted sizes to tradeable integer lots conservatively. Default
schedule is a realistic Indian retail-equivalent — swap values in your
broker's `CostModel` instance.

### Statistical rigor (`dispersion.stats`)

- `sharpe_ratio` — annualized from a per-period return series.
- `bootstrap_sharpe_ci` — circular-block bootstrap CI that preserves serial
  dependence (an IID resample overstates confidence on daily options
  returns). Block length defaults to Politis-Romano's $n^{1/3}$ rule.
- `probabilistic_sharpe_ratio` (PSR) — probability the true Sharpe exceeds
  a benchmark, accounting for skewness and excess kurtosis of the sample
  (Bailey & López de Prado 2012).
- `deflated_sharpe_ratio` (DSR) — PSR with the benchmark raised to the
  expected maximum under $n$ trials. This is what separates "a strategy
  that would clear a 1-trial Sharpe test" from "one you'd still believe in
  after grid-searching parameters." Reference: López de Prado (2014).
- `walk_forward_splits` — expanding- or rolling-window train/test index
  iterator for genuine out-of-sample evaluation.

### Mean-reversion diagnostic (`dispersion.ou`)

`fit_ou` runs a maximum-likelihood OU fit on the dirty-implied-correlation
series and returns $\kappa$, $\theta$, $\sigma$ and the half-life
$\ln 2 / \kappa$. The half-life is the single most important number for a
mean-reversion strategy: if it is longer than your holding horizon, the
signal is not actionable; if the fit is rejected (slope $b$ outside $(0,
1)$), the series is not OU-like at all.

### Risk decomposition (`dispersion.risk`)

`portfolio_greeks` sums delta / gamma / vega / theta across a basket of
`Leg` entries, so you can see the residual exposure after netting index
against components. `scenario_pnl` returns a 2D grid of P&L under joint
spot-move × vol-shock shocks — a quick look at the trade's convexity.

## Results

> **Status (Tier 2 complete):** the full evaluation stack is implemented and
> under test (83 pytest cases, ~2 s). Running the end-to-end backtest on
> real BankNifty option chains is a user-local step — place the CSVs under
> `data/` (see [`data/README.md`](./data/README.md)) and execute the
> notebook. A representative results table will populate here once the run
> completes on your dataset.

| Metric | Value |
|---|---|
| Annualized Sharpe (gross) | *populate from your run* |
| Annualized Sharpe (net of costs via `dispersion.costs`) | *populate from your run* |
| 95% bootstrap Sharpe CI | *populate from `bootstrap_sharpe_ci`* |
| Deflated Sharpe (after parameter search) | *populate from `deflated_sharpe_ratio`* |
| Implied-correlation half-life (days) | *populate from `fit_ou`* |
| Max drawdown | *populate from your run* |
| Walk-forward OOS Sharpe (median) | *populate from `walk_forward_splits`* |

## Assumptions and limitations

Honest list — these matter.

1. **End-of-day data only.** Intraday vol dynamics are invisible; delta
   hedging is implicit, not simulated.
2. **No transaction costs or slippage.** Dispersion strategies are
   extraordinarily cost-sensitive — the leg count multiplies the bid-ask
   bleed. Current PnL is pre-cost.
3. **Lot-size rounding is ignored.** Real basket construction rarely hits
   weight targets exactly because index lot (BankNifty = 40) and component
   lots don't factor evenly.
4. **Top-5 constituents ≠ full index.** The basket covers ~82% of the index
   by weight. The remaining ~18% enters the dirty correlation calc as an
   idiosyncratic residual we can't trade directly.
5. **Dirty correlation is a scalar proxy** — it assumes a single common
   pairwise correlation across the basket. Regime shifts that change the
   *structure* of co-movement (e.g., bank-specific crises) are invisible.
6. **No regime detection.** The current signal is a static z-score; a real
   production version would condition entries on at least a vol-regime
   indicator and an earnings/expiry calendar.
7. **Risk-free rate is treated as a scalar.** In production you'd use the
   term-matched MIBOR or OIS curve per expiry.

## Roadmap

**Tier 2 — complete:** cost model, statistical rigor (bootstrap CI / PSR /
DSR / walk-forward), OU half-life fit, scenario PnL. See
[`dispersion.costs`](./src/dispersion/costs.py),
[`dispersion.stats`](./src/dispersion/stats.py),
[`dispersion.ou`](./src/dispersion/ou.py), and
[`dispersion.risk`](./src/dispersion/risk.py).

**Tier 3 (next):**
- NSE bhavcopy fetcher so the repo bootstraps its own data.
- Baseline comparison: short-index-straddle alone, short-vol carry, random
  entry — the strategy must beat random with costs on.
- Regime detection (vol-regime HMM or a simple realized-vol percentile
  gate) and expiry-calendar awareness for entries.
- Short-form writeup under `docs/writeup.md` with charts and a surprising
  finding.

## References

- Bossu, S. (2014). *Advanced Equity Derivatives: Volatility and Correlation*. Wiley.
- Driessen, J., Maenhout, P. J., & Vilkov, G. (2009). The Price of Correlation Risk: Evidence from Equity Options. *Journal of Finance*, 64(3), 1377–1406.
- Black, F. (1976). The Pricing of Commodity Contracts. *Journal of Financial Economics*, 3(1-2), 167–179.
- López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management*.

## License

[MIT](./LICENSE)

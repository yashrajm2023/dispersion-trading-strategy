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
│   └── constants.py             # Basket weights and lot sizes
├── tests/                       # pytest suite (48 tests, run in <3s)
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

## Results

> **Status (Tier 1):** the package, tests, pricer and signal computation are
> all in place and verified. A full out-of-sample backtest with cost-aware
> metrics is the next milestone (Tier 2, see below). The notebook demonstrates
> every building block on a sample of the data.

| Metric | Value |
|---|---|
| Annualized Sharpe (gross) | *pending Tier 2* |
| Annualized Sharpe (net of costs) | *pending Tier 2* |
| Max drawdown | *pending Tier 2* |
| Hit rate | *pending Tier 2* |
| Turnover | *pending Tier 2* |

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

**Tier 2 (next):**
- Cost-aware backtest engine: bid-ask, slippage, exchange fees, lot-size
  rounding, expiry rolls.
- Statistical rigor: bootstrapped Sharpe CIs, Deflated Sharpe Ratio
  ([López de Prado 2014](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)),
  SPA / white reality check for data snooping, walk-forward OOS split.
- Risk decomposition: vega/gamma/theta per leg, scenario PnL under
  $\pm 2\sigma$ index moves and correlation shocks.
- Half-life estimation of the implied-correlation series (OU fit).

**Tier 3:**
- NSE bhavcopy fetcher so the repo bootstraps its own data.
- Baseline comparison: short-index-straddle alone, short-vol carry, random
  entry — the strategy must beat random with costs on.
- Short-form writeup under `docs/writeup.md` with charts and a surprising
  finding.

## References

- Bossu, S. (2014). *Advanced Equity Derivatives: Volatility and Correlation*. Wiley.
- Driessen, J., Maenhout, P. J., & Vilkov, G. (2009). The Price of Correlation Risk: Evidence from Equity Options. *Journal of Finance*, 64(3), 1377–1406.
- Black, F. (1976). The Pricing of Commodity Contracts. *Journal of Financial Economics*, 3(1-2), 167–179.
- López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management*.

## License

[MIT](./LICENSE)

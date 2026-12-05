"""Static constants: BankNifty top-5 constituent weights and lot sizes.

Weights are the approximate market-cap weights used to construct the
dispersion basket; they cover ~82% of the index. Values are kept here (not
hardcoded in the notebook) so they can be swapped for a different universe or
a weights-over-time table without touching the strategy code.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Constituent:
    symbol: str
    weight: float
    lot_size: int


BANKNIFTY_INDEX = Constituent(symbol="BANKNIFTY", weight=1.0, lot_size=40)

CONSTITUENTS: tuple[Constituent, ...] = (
    Constituent("HDFCBANK", 0.2752, 500),
    Constituent("ICICIBANK", 0.2384, 2500),
    Constituent("SBIN", 0.1033, 3000),
    Constituent("KOTAKBANK", 0.1016, 800),
    Constituent("AXISBANK", 0.1014, 1200),
)

# Sanity: component weights should not exceed 1.
assert sum(c.weight for c in CONSTITUENTS) <= 1.0 + 1e-9

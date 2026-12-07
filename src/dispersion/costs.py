"""Transaction cost model for Indian index/stock option trading.

Costs matter more than signal strength for dispersion. A trade touches at
least (1 index straddle) + (5 component straddles) = 12 legs on every entry
and 12 more on every exit, so a 2-rupee per-contract bleed compounds hard.

All fees are expressed as rates and modelled per-contract (not per-notional
on the premium) because that is how NSE and SEBI publish them. The numbers
below are reasonable retail-equivalent defaults current as of 2024-25; swap
them for your broker's published schedule.

References
----------
- NSE circular on transaction charges for the derivatives segment.
- SEBI Securities Transaction Tax (STT) rates on options sell-side premium.
- Exchange turnover and clearing fees are rate-based on premium turnover.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    """Per-contract and per-notional transaction cost schedule.

    Attributes
    ----------
    bid_ask_bps : float
        Half-spread paid on crossing, in basis points of the option premium.
    slippage_bps : float
        Additional slippage beyond the quoted half-spread, in bps of premium.
    exchange_bps : float
        NSE transaction charge on premium turnover, in bps.
    stt_sell_bps : float
        Securities Transaction Tax on the sell leg's premium, in bps.
    stamp_buy_bps : float
        Stamp duty on the buy leg's premium, in bps.
    sebi_bps : float
        SEBI turnover fee, in bps.
    gst_rate : float
        Goods & Services Tax applied to (exchange + brokerage + sebi), as a
        fraction (not bps).
    brokerage_flat : float
        Per-order flat brokerage in rupees (0 for zero-brokerage brokers).
    """

    bid_ask_bps: float = 5.0
    slippage_bps: float = 2.0
    exchange_bps: float = 0.53
    stt_sell_bps: float = 10.0
    stamp_buy_bps: float = 0.3
    sebi_bps: float = 0.01
    gst_rate: float = 0.18
    brokerage_flat: float = 20.0


DEFAULT = CostModel()


def round_to_lot(target_qty: float, lot_size: int) -> int:
    """Round a fractional target quantity to the nearest whole lot.

    Positive values round down (be conservative on longs); negative values
    round up toward zero (be conservative on shorts). Zero stays zero.
    """
    if lot_size <= 0:
        raise ValueError(f"lot_size must be positive, got {lot_size}")
    if target_qty == 0:
        return 0
    lots = target_qty / lot_size
    rounded_lots = math.floor(lots) if lots > 0 else math.ceil(lots)
    return int(rounded_lots * lot_size)


def leg_cost(
    premium: float,
    qty: int,
    side: str,
    model: CostModel = DEFAULT,
) -> float:
    """Total cost in rupees to open or close ONE option leg.

    Parameters
    ----------
    premium : float
        Option premium per unit (not per lot).
    qty : int
        Number of contracts (positive integer, already lot-rounded).
    side : str
        'buy' or 'sell'. STT falls on the sell side only; stamp duty on the
        buy side only — standard Indian market plumbing.
    model : CostModel
        Fee schedule.
    """
    if qty < 0:
        raise ValueError(f"qty must be non-negative in leg_cost; got {qty}")
    if premium < 0:
        raise ValueError(f"premium must be non-negative; got {premium}")

    turnover = premium * qty
    bps = 1e-4

    spread_cost = (model.bid_ask_bps + model.slippage_bps) * bps * turnover
    exchange = model.exchange_bps * bps * turnover
    sebi = model.sebi_bps * bps * turnover

    side_norm = side.strip().lower()
    if side_norm == "sell":
        stt = model.stt_sell_bps * bps * turnover
        stamp = 0.0
    elif side_norm == "buy":
        stt = 0.0
        stamp = model.stamp_buy_bps * bps * turnover
    else:
        raise ValueError(f"side must be 'buy' or 'sell'; got {side!r}")

    gst = model.gst_rate * (exchange + sebi + model.brokerage_flat)
    return spread_cost + exchange + sebi + stt + stamp + model.brokerage_flat + gst


def round_trip_cost(
    premium: float,
    qty: int,
    model: CostModel = DEFAULT,
) -> float:
    """Cost of opening AND closing one leg (buy then sell, or sell then buy)."""
    return leg_cost(premium, qty, "buy", model) + leg_cost(premium, qty, "sell", model)


__all__ = ["CostModel", "DEFAULT", "round_to_lot", "leg_cost", "round_trip_cost"]

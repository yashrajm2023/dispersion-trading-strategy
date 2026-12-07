"""Tests for the transaction cost model."""

from __future__ import annotations

import pytest

from dispersion.costs import DEFAULT, CostModel, leg_cost, round_to_lot, round_trip_cost


def test_round_to_lot_positive_rounds_down():
    assert round_to_lot(102.0, 40) == 80
    assert round_to_lot(39.9, 40) == 0


def test_round_to_lot_negative_rounds_toward_zero():
    assert round_to_lot(-102.0, 40) == -80
    assert round_to_lot(-39.9, 40) == 0


def test_round_to_lot_zero_passes_through():
    assert round_to_lot(0, 50) == 0


def test_round_to_lot_rejects_bad_lot_size():
    with pytest.raises(ValueError):
        round_to_lot(100, 0)
    with pytest.raises(ValueError):
        round_to_lot(100, -40)


def test_leg_cost_rejects_negative_inputs():
    with pytest.raises(ValueError):
        leg_cost(premium=10.0, qty=-1, side="buy")
    with pytest.raises(ValueError):
        leg_cost(premium=-10.0, qty=1, side="buy")


def test_leg_cost_rejects_bad_side():
    with pytest.raises(ValueError):
        leg_cost(premium=10.0, qty=1, side="hold")


def test_sell_leg_pays_stt_buy_leg_pays_stamp():
    premium = 100.0
    qty = 40
    sell = leg_cost(premium, qty, "sell", DEFAULT)
    buy = leg_cost(premium, qty, "buy", DEFAULT)
    # STT on sell (10 bps) is an order of magnitude bigger than stamp on buy (0.3 bps).
    assert sell > buy


def test_round_trip_is_sum_of_both_legs():
    premium, qty = 50.0, 40
    rt = round_trip_cost(premium, qty, DEFAULT)
    buy_sell = leg_cost(premium, qty, "buy", DEFAULT) + leg_cost(premium, qty, "sell", DEFAULT)
    assert rt == pytest.approx(buy_sell)


def test_zero_notional_still_pays_brokerage_and_gst():
    # Even a tiny / zero-premium leg still eats the per-order flat brokerage.
    model = CostModel(brokerage_flat=20.0)
    c = leg_cost(premium=0.0, qty=0, side="buy", model=model)
    # brokerage + GST on brokerage only, nothing else.
    assert c == pytest.approx(20.0 * (1.0 + 0.18))


def test_higher_slippage_increases_cost():
    tight = CostModel(slippage_bps=1.0)
    loose = CostModel(slippage_bps=10.0)
    assert leg_cost(100.0, 40, "buy", loose) > leg_cost(100.0, 40, "buy", tight)

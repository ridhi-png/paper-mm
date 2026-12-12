"""Every expected value below is hand-computed in the comment next to it."""
import pytest

from pnl import PnLTracker


def test_open_long_sets_cost_and_inventory():
    p = PnLTracker()
    p.on_fill("buy", 100.0, 2.0)
    # Flat -> long 2 @ 100. Nothing closed, so realized = 0.
    assert p.inventory == 2.0
    assert p.avg_cost == 100.0
    assert p.realized == 0.0


def test_adding_to_long_averages_cost():
    p = PnLTracker()
    p.on_fill("buy", 100.0, 2.0)
    p.on_fill("buy", 110.0, 2.0)
    # avg = (2*100 + 2*110) / 4 = 420 / 4 = 105
    assert p.inventory == 4.0
    assert p.avg_cost == pytest.approx(105.0)
    assert p.realized == 0.0


def test_adding_to_short_averages_cost():
    p = PnLTracker()
    p.on_fill("sell", 100.0, 1.0)
    p.on_fill("sell", 130.0, 2.0)
    # avg = (1*100 + 2*130) / 3 = 360 / 3 = 120
    assert p.inventory == -3.0
    assert p.avg_cost == pytest.approx(120.0)


def test_partial_close_of_long_keeps_avg_cost():
    p = PnLTracker()
    p.on_fill("buy", 100.0, 4.0)
    p.on_fill("sell", 110.0, 1.0)
    # Close 1 @ 110 vs cost 100: realized = (110 - 100) * 1 = 10
    # Remaining long 3 still at avg cost 100.
    assert p.inventory == 3.0
    assert p.avg_cost == pytest.approx(100.0)
    assert p.realized == pytest.approx(10.0)
    # Unrealized at mark 104: 3 * (104 - 100) = 12; total = 10 + 12 = 22
    assert p.unrealized(104.0) == pytest.approx(12.0)
    assert p.total(104.0) == pytest.approx(22.0)


def test_full_close_of_long_returns_flat():
    p = PnLTracker()
    p.on_fill("buy", 100.0, 2.0)
    p.on_fill("buy", 110.0, 2.0)   # long 4 @ 105
    p.on_fill("sell", 120.0, 4.0)
    # realized = (120 - 105) * 4 = 60
    assert p.inventory == 0.0
    assert p.avg_cost == 0.0
    assert p.realized == pytest.approx(60.0)
    assert p.unrealized(999.0) == 0.0


def test_partial_close_of_short():
    p = PnLTracker()
    p.on_fill("sell", 200.0, 3.0)
    p.on_fill("buy", 190.0, 1.0)
    # Short: realized = (avg - price) * closed = (200 - 190) * 1 = 10
    assert p.inventory == -2.0
    assert p.avg_cost == pytest.approx(200.0)
    assert p.realized == pytest.approx(10.0)
    # Unrealized at 205: -2 * (205 - 200) = -10; total = 10 - 10 = 0
    assert p.total(205.0) == pytest.approx(0.0)


def test_flip_long_to_short():
    p = PnLTracker()
    p.on_fill("buy", 100.0, 2.0)   # long 2 @ 100
    p.on_fill("sell", 90.0, 5.0)
    # Closes 2 @ 90: realized = (90 - 100) * 2 = -20
    # Leftover 3 opens short @ 90.
    assert p.inventory == pytest.approx(-3.0)
    assert p.avg_cost == pytest.approx(90.0)
    assert p.realized == pytest.approx(-20.0)
    # Unrealized at 85: -3 * (85 - 90) = +15; total = -20 + 15 = -5
    assert p.unrealized(85.0) == pytest.approx(15.0)
    assert p.total(85.0) == pytest.approx(-5.0)
    p.on_fill("buy", 80.0, 2.0)
    # Covers 2 of the short: (90 - 80) * 2 = +20 -> realized = -20 + 20 = 0
    # Remaining short 1 @ 90.
    assert p.realized == pytest.approx(0.0)
    assert p.inventory == pytest.approx(-1.0)
    assert p.avg_cost == pytest.approx(90.0)


def test_flip_short_to_long():
    p = PnLTracker()
    p.on_fill("sell", 50.0, 1.0)   # short 1 @ 50
    p.on_fill("buy", 40.0, 3.0)
    # Covers 1 @ 40: (50 - 40) * 1 = +10. Leftover long 2 @ 40.
    assert p.inventory == pytest.approx(2.0)
    assert p.avg_cost == pytest.approx(40.0)
    assert p.realized == pytest.approx(10.0)


def test_fees_reduce_net_realized_and_total():
    p = PnLTracker(fee_rate=0.001)  # 10 bps
    p.on_fill("buy", 100.0, 2.0)
    # fee = 100 * 2 * 0.001 = 0.2
    assert p.fees == pytest.approx(0.2)
    p.on_fill("sell", 110.0, 2.0)
    # fee = 110 * 2 * 0.001 = 0.22; cumulative = 0.42
    # gross realized = (110 - 100) * 2 = 20; net = 20 - 0.42 = 19.58
    assert p.fees == pytest.approx(0.42)
    assert p.realized == pytest.approx(20.0)
    assert p.net_realized == pytest.approx(19.58)
    assert p.total(500.0) == pytest.approx(19.58)  # flat, so mark is irrelevant


def test_fees_charged_on_flip_fill_notional():
    p = PnLTracker(fee_rate=0.01)
    p.on_fill("buy", 10.0, 1.0)    # fee 0.10
    p.on_fill("sell", 12.0, 3.0)   # fee 12 * 3 * 0.01 = 0.36; cumulative 0.46
    # realized gross = (12 - 10) * 1 = 2; short 2 @ 12
    # total at 12 = (2 - 0.46) + (-2 * (12 - 12)) = 1.54
    assert p.total(12.0) == pytest.approx(1.54)


def test_float_round_off_snaps_to_flat():
    p = PnLTracker()
    for _ in range(10):
        p.on_fill("buy", 100.0, 0.1)   # 10 * 0.1 is not exactly 1.0 in floats
    p.on_fill("sell", 100.0, 1.0)
    assert p.inventory == 0.0
    assert p.avg_cost == 0.0


@pytest.mark.parametrize(
    "side, price, qty",
    [("hold", 100.0, 1.0), ("buy", 0.0, 1.0), ("buy", -1.0, 1.0), ("sell", 100.0, 0.0), ("sell", 100.0, -1.0)],
)
def test_invalid_fill_raises(side, price, qty):
    with pytest.raises(ValueError):
        PnLTracker().on_fill(side, price, qty)

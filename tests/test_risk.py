import pytest

from risk import KillSwitch, data_stale, drawdown_breached, position_ok


# ---- position_ok -----------------------------------------------------------
def test_buy_allowed_up_to_limit():
    assert position_ok(0.004, "buy", limit=0.005, qty=0.001)       # lands exactly on limit
    assert not position_ok(0.005, "buy", limit=0.005, qty=0.001)   # would exceed


def test_sell_symmetric_floor_by_default():
    assert position_ok(-0.004, "sell", limit=0.005, qty=0.001)
    assert not position_ok(-0.005, "sell", limit=0.005, qty=0.001)


def test_no_short_floor_blocks_selling_from_flat():
    assert not position_ok(0.0, "sell", limit=0.005, qty=0.001, floor=0.0)
    assert position_ok(0.001, "sell", limit=0.005, qty=0.001, floor=0.0)


def test_float_accumulation_does_not_block_last_lot():
    inv = sum([0.001] * 4)  # 0.004000000000000001 in floats
    assert position_ok(inv, "buy", limit=0.005, qty=0.001)


@pytest.mark.parametrize("side, limit, qty", [("hold", 1.0, 0.1), ("buy", -1.0, 0.1), ("buy", 1.0, 0.0)])
def test_position_ok_validates(side, limit, qty):
    with pytest.raises(ValueError):
        position_ok(0.0, side, limit, qty)


# ---- drawdown_breached -----------------------------------------------------
def test_drawdown_breach_is_strict():
    assert not drawdown_breached(peak=100.0, equity=75.0, max_dd=25.0)  # exactly at limit: ok
    assert drawdown_breached(peak=100.0, equity=74.9, max_dd=25.0)


def test_drawdown_negative_equity_from_zero_peak():
    assert drawdown_breached(peak=0.0, equity=-30.0, max_dd=25.0)


# ---- data_stale ------------------------------------------------------------
def test_data_stale():
    assert data_stale(None, now=100.0, max_age=10.0)
    assert not data_stale(95.0, now=100.0, max_age=10.0)
    assert data_stale(89.0, now=100.0, max_age=10.0)


# ---- KillSwitch ------------------------------------------------------------
def test_kill_switch_drawdown_uses_running_peak():
    ks = KillSwitch(max_drawdown=10.0, max_broker_errors=3)
    for eq in [0.0, 5.0, 12.0, 3.0]:
        ks.update_equity(eq)
    assert not ks.tripped          # 12 -> 3 is a 9 drop
    ks.update_equity(1.0)          # 12 -> 1 is an 11 drop
    assert ks.tripped and "drawdown" in ks.reason


def test_kill_switch_broker_errors_must_be_consecutive():
    ks = KillSwitch(max_drawdown=10.0, max_broker_errors=3)
    ks.broker_failed(); ks.broker_failed(); ks.broker_ok(); ks.broker_failed()
    assert not ks.tripped
    ks.broker_failed(); ks.broker_failed()
    assert ks.tripped and "broker" in ks.reason


def test_kill_switch_keeps_first_reason():
    ks = KillSwitch(max_drawdown=1.0, max_broker_errors=1)
    ks.update_data(stale=True)
    ks.broker_failed()
    assert ks.reason == "stale market data"

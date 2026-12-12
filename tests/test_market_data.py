import asyncio
from types import SimpleNamespace

import pytest

from market_data import MarketData


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_no_data_is_stale():
    md = MarketData(clock=FakeClock())
    assert md.mid() is None
    assert md.is_stale(10.0)


def test_mid_and_fresh_after_quote():
    clock = FakeClock()
    md = MarketData(clock=clock)
    assert md.update_quote(99.0, 101.0)
    assert md.mid() == pytest.approx(100.0)
    clock.t += 5.0
    assert md.age() == pytest.approx(5.0)
    assert not md.is_stale(10.0)


def test_becomes_stale_after_max_age():
    clock = FakeClock()
    md = MarketData(clock=clock)
    md.update_quote(99.0, 101.0)
    clock.t += 10.0
    assert not md.is_stale(10.0)   # exactly at the limit is still fresh
    clock.t += 0.01
    assert md.is_stale(10.0)


def test_new_quote_resets_staleness():
    clock = FakeClock()
    md = MarketData(clock=clock)
    md.update_quote(99.0, 101.0)
    clock.t += 30.0
    md.update_quote(100.0, 102.0)
    assert not md.is_stale(10.0)
    assert md.mid() == pytest.approx(101.0)


@pytest.mark.parametrize("bid, ask", [(0.0, 101.0), (99.0, 0.0), (102.0, 101.0), (-1.0, 1.0)])
def test_bad_quotes_are_ignored(bid, ask):
    clock = FakeClock()
    md = MarketData(clock=clock)
    md.update_quote(99.0, 101.0)
    assert not md.update_quote(bid, ask)
    assert md.mid() == pytest.approx(100.0)


def test_async_handlers_use_alpaca_field_names():
    md = MarketData(clock=FakeClock())
    asyncio.run(md.on_quote(SimpleNamespace(bid_price=90_000.0, ask_price=90_010.0)))
    asyncio.run(md.on_trade(SimpleNamespace(price=90_004.0)))
    assert md.mid() == pytest.approx(90_005.0)
    assert md.last_trade_price == pytest.approx(90_004.0)

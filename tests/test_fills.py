import asyncio
from types import SimpleNamespace

import pytest
from alpaca.trading.enums import OrderSide, TradeEvent

from fills import FillListener, parse_trade_update


def update(event=TradeEvent.FILL, side=OrderSide.BUY, cid="mm-r1-5-buy", symbol="BTC/USD",
           price=90_000.0, qty=0.001, exec_id="e1"):
    order = SimpleNamespace(symbol=symbol, client_order_id=cid, side=side)
    return SimpleNamespace(event=event, order=order, price=price, qty=qty, execution_id=exec_id)


def test_parse_fill():
    f = parse_trade_update(update(), "BTC/USD", "mm-r1-")
    assert (f.client_order_id, f.side, f.price, f.qty, f.fully_filled) == ("mm-r1-5-buy", "buy", 90_000.0, 0.001, True)


def test_parse_partial_fill_and_string_events():
    f = parse_trade_update(update(event="partial_fill", side="sell", qty=0.0004), "BTC/USD", "mm-r1-")
    assert f.side == "sell" and f.qty == pytest.approx(0.0004) and not f.fully_filled


@pytest.mark.parametrize("kw", [
    {"event": TradeEvent.NEW}, {"event": TradeEvent.CANCELED},
    {"symbol": "ETH/USD"}, {"cid": "someone-else"}, {"price": None},
])
def test_irrelevant_updates_ignored(kw):
    assert parse_trade_update(update(**kw), "BTC/USD", "mm-r1-") is None


def test_listener_forwards_once_per_execution():
    got = []
    listener = FillListener("BTC/USD", "mm-r1-", got.append)
    asyncio.run(listener.handle(update(exec_id="e1")))
    asyncio.run(listener.handle(update(exec_id="e1")))   # replay after reconnect
    asyncio.run(listener.handle(update(exec_id="e2")))
    assert len(got) == 2


def test_listener_survives_callback_error():
    def boom(_):
        raise RuntimeError("db locked")
    listener = FillListener("BTC/USD", "mm-r1-", boom)
    asyncio.run(listener.handle(update()))   # must not raise

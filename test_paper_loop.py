"""run_paper with a fake feed, fake clock and mocked broker: no network."""
import sqlite3
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from bot import run_paper
from broker import Broker
from config import Config
from fills import FillEvent
from store import read_table


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeMarket:
    """mid follows a scripted path, one value per loop iteration; can go silent."""

    def __init__(self, clock, path, silent_after=None):
        self.clock, self.path, self.silent_after = clock, path, silent_after
        self.i = 0
        self.updated_at = 0.0

    def advance(self):
        self.i = min(self.i + 1, len(self.path) - 1)
        if self.silent_after is None or self.i < self.silent_after:
            self.updated_at = self.clock()

    def mid(self):
        return self.path[self.i]

    def is_stale(self, max_age):
        return self.clock() - self.updated_at > max_age


def make_env(tmp_path, path, silent_after=None, **cfg_kw):
    clock = FakeClock()
    market = FakeMarket(clock, path, silent_after)

    def sleep(s):
        clock.t += s
        if s >= 1.0:
            market.advance()

    cfg = replace(Config(), db_path=str(tmp_path / "p.db"), **cfg_kw)
    return cfg, clock, market, sleep


def mock_broker(position=0.0):
    client = MagicMock()
    client.submit_order.side_effect = lambda order_data: SimpleNamespace(id=f"oid-{order_data.client_order_id}")
    client.get_asset.return_value = SimpleNamespace(min_order_size=0.0001, min_trade_increment=0.0001,
                                                   price_increment=1.0)
    client.get_open_position.return_value = SimpleNamespace(qty=str(position))
    return Broker(client, "BTC/USD", attempts=2, base_delay=0.0, sleep=lambda s: None), client


def rows(cfg, run_id, table):
    return read_table(sqlite3.connect(cfg.db_path), table, run_id)


def test_dry_run_logs_orders_and_sends_nothing(tmp_path):
    cfg, clock, market, sleep = make_env(tmp_path, [90_000.0] * 20)
    run_id = run_paper(cfg, market=market, broker=None, dry_run=True, steps=10, clock=clock, sleep=sleep)
    orders = rows(cfg, run_id, "orders")
    assert orders and all(o["status"] == "dry_run" for o in orders)
    # flat + no shorting -> only bids are quoted
    assert {o["side"] for o in orders if o["action"] == "new"} == {"buy"}
    assert len(rows(cfg, run_id, "equity")) == 11  # 10 steps + final "stopped" row
    assert rows(cfg, run_id, "equity")[-1]["status"] == "stopped"


def test_requotes_only_on_move_or_age(tmp_path):
    # flat mid for 10 steps, then a $10 jump
    path = [90_000.0] * 10 + [90_010.0] * 10
    cfg, clock, market, sleep = make_env(tmp_path, path, quote_max_age_s=1000.0)
    run_id = run_paper(cfg, market=market, broker=None, dry_run=True, steps=15, clock=clock, sleep=sleep)
    new_steps = [o["step"] for o in rows(cfg, run_id, "orders") if o["action"] == "new"]
    assert new_steps == [1, 11]   # first quote, then only after the threshold move


def test_requote_when_quotes_get_old(tmp_path):
    cfg, clock, market, sleep = make_env(tmp_path, [90_000.0] * 30, quote_max_age_s=5.0)
    run_id = run_paper(cfg, market=market, broker=None, dry_run=True, steps=13, clock=clock, sleep=sleep)
    new_steps = [o["step"] for o in rows(cfg, run_id, "orders") if o["action"] == "new"]
    assert new_steps == [1, 7, 13]


def test_stale_feed_kills_and_cancels(tmp_path):
    cfg, clock, market, sleep = make_env(tmp_path, [90_000.0] * 100, silent_after=3, max_data_age_s=5.0)
    broker, client = mock_broker()
    run_id = run_paper(cfg, market=market, broker=broker, dry_run=False, steps=50, clock=clock, sleep=sleep)
    eq = rows(cfg, run_id, "equity")
    assert eq[-1]["status"] == "killed: stale market data"
    assert len(eq) < 50
    assert client.cancel_orders.call_count == 2   # once at start (clean book), once on kill


def test_broker_errors_trip_kill_switch(tmp_path):
    cfg, clock, market, sleep = make_env(tmp_path, [90_000.0 + i * 10 for i in range(50)], max_broker_errors=3)
    broker, client = mock_broker()
    client.submit_order.side_effect = ConnectionError("down")
    run_id = run_paper(cfg, market=market, broker=broker, dry_run=False, steps=40, clock=clock, sleep=sleep)
    assert rows(cfg, run_id, "equity")[-1]["status"] == "killed: 3 consecutive broker errors"
    assert client.cancel_orders.call_count == 2


def test_ctrl_c_cancels_open_orders(tmp_path):
    cfg, clock, market, sleep = make_env(tmp_path, [90_000.0] * 50)
    broker, client = mock_broker()
    calls = {"n": 0}

    def interrupting_sleep(s):
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt
        sleep(s)

    run_paper(cfg, market=market, broker=broker, dry_run=False, steps=0, clock=clock, sleep=interrupting_sleep)
    assert client.cancel_orders.call_count == 2


def test_fill_updates_pnl_and_enables_ask(tmp_path):
    cfg, clock, market, sleep = make_env(tmp_path, [90_000.0] * 50)
    broker, client = mock_broker()
    captured = {}

    def factory(prefix, on_fill):
        captured["prefix"], captured["on_fill"] = prefix, on_fill
        return MagicMock()

    def sleep_and_fill(s):
        sleep(s)
        if market.i == 3 and "done" not in captured:
            captured["done"] = True
            bid = client.submit_order.call_args.kwargs["order_data"]
            captured["on_fill"](FillEvent(bid.client_order_id, "buy", bid.limit_price, 0.001, True,
                                          position_qty=0.0009985))

    run_id = run_paper(cfg, market=market, broker=broker, dry_run=False, steps=6, clock=clock,
                       sleep=sleep_and_fill, fill_listener_factory=factory)
    fills = rows(cfg, run_id, "fills")
    assert len(fills) == 1 and fills[0]["side"] == "buy"
    assert fills[0]["fee"] == pytest.approx(fills[0]["price"] * 0.001 * 0.0015)
    sells = [c.kwargs["order_data"] for c in client.submit_order.call_args_list
             if c.kwargs["order_data"].side.value == "sell"]
    assert sells and sells[0].qty == pytest.approx(0.0009)   # sized to what we hold after the BTC fee
    assert rows(cfg, run_id, "equity")[-2]["inventory"] == pytest.approx(0.001)


def test_reconcile_reads_broker_position(tmp_path, caplog):
    cfg, clock, market, sleep = make_env(tmp_path, [90_000.0] * 50, reconcile_every=5)
    broker, client = mock_broker(position=0.0)
    client.get_open_position.side_effect = [SimpleNamespace(qty="0"), SimpleNamespace(qty="0.004")]
    with caplog.at_level("WARNING"):
        run_paper(cfg, market=market, broker=broker, dry_run=False, steps=6, clock=clock, sleep=sleep)
    assert client.get_open_position.call_count == 2   # startup + step 5
    assert "POSITION DRIFT" in caplog.text

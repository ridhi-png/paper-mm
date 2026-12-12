from unittest.mock import MagicMock, call, patch

import pytest
from alpaca.common.exceptions import APIError
from alpaca.trading.enums import OrderSide, OrderType, TimeInForce

import broker as broker_mod
from broker import Broker, QuoteManager, should_requote, with_retries


class HTTPErr(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def make_broker(client=None):
    client = client or MagicMock()
    client.submit_order.side_effect = lambda order_data: MagicMock(id=f"oid-{order_data.client_order_id}")
    return Broker(client, "BTC/USD", attempts=3, base_delay=0.1, sleep=lambda s: None), client


# ---- paper-only guard ------------------------------------------------------
def test_paper_constant_is_true():
    assert broker_mod.PAPER is True


def test_from_keys_builds_paper_client():
    with patch("alpaca.trading.client.TradingClient") as tc:
        tc.return_value._base_url = "https://paper-api.alpaca.markets"
        Broker.from_keys("k", "s")
    assert tc.call_args.kwargs["paper"] is True


def test_from_keys_real_client_points_at_paper_endpoint():
    b = Broker.from_keys("dummy-key", "dummy-secret")  # no network on construction
    assert "paper-api" in str(b.client._base_url.value)


def test_from_keys_refuses_live_endpoint():
    with patch("alpaca.trading.client.TradingClient") as tc:
        tc.return_value._base_url = "https://api.alpaca.markets"
        with pytest.raises(RuntimeError):
            Broker.from_keys("k", "s")


# ---- order payloads ----------------------------------------------------------
def test_place_limit_payload():
    b, client = make_broker()
    oid = b.place_limit("buy", 90_000.0, 0.001, "mm-run-1-buy")
    req = client.submit_order.call_args.kwargs["order_data"]
    assert req.symbol == "BTC/USD"
    assert req.side == OrderSide.BUY
    assert req.type == OrderType.LIMIT
    assert req.time_in_force == TimeInForce.GTC
    assert req.limit_price == 90_000.0
    assert req.qty == 0.001
    assert req.client_order_id == "mm-run-1-buy"
    assert oid == "oid-mm-run-1-buy"


def test_place_limit_sell_side():
    b, client = make_broker()
    b.place_limit("sell", 90_010.0, 0.001, "x")
    assert client.submit_order.call_args.kwargs["order_data"].side == OrderSide.SELL


@pytest.mark.parametrize("side, price, qty", [("hold", 1.0, 1.0), ("buy", 0.0, 1.0), ("buy", 1.0, 0.0)])
def test_place_limit_validates(side, price, qty):
    b, client = make_broker()
    with pytest.raises(ValueError):
        b.place_limit(side, price, qty, "x")
    client.submit_order.assert_not_called()


def test_get_position_uses_symbol_without_slash_and_404_is_flat():
    b, client = make_broker()
    client.get_open_position.return_value = MagicMock(qty="0.003")
    assert b.get_position() == pytest.approx(0.003)
    client.get_open_position.assert_called_with("BTCUSD")
    client.get_open_position.side_effect = HTTPErr(404)
    assert b.get_position() == 0.0


def test_cancel_already_gone_returns_false():
    b, client = make_broker()
    client.cancel_order_by_id.side_effect = HTTPErr(422)
    assert b.cancel("abc") is False


# ---- retries -----------------------------------------------------------------
def test_retry_then_success_with_exponential_backoff():
    sleeps = []
    fn = MagicMock(side_effect=[ConnectionError("down"), HTTPErr(503), "ok"])
    assert with_retries(fn, what="t", attempts=4, base_delay=0.5, sleep=sleeps.append) == "ok"
    assert sleeps == [0.5, 1.0]


def test_retry_gives_up_and_reraises():
    sleeps = []
    fn = MagicMock(side_effect=HTTPErr(500))
    with pytest.raises(HTTPErr):
        with_retries(fn, what="t", attempts=3, base_delay=0.1, sleep=sleeps.append)
    assert fn.call_count == 3
    assert sleeps == pytest.approx([0.1, 0.2])


def test_rate_limit_is_retried():
    fn = MagicMock(side_effect=[HTTPErr(429), "ok"])
    assert with_retries(fn, what="t", sleep=lambda s: None) == "ok"


def test_client_errors_fail_fast():
    fn = MagicMock(side_effect=HTTPErr(403))
    with pytest.raises(HTTPErr):
        with_retries(fn, what="t", attempts=5, sleep=lambda s: None)
    assert fn.call_count == 1


def test_alpaca_api_error_without_http_is_not_retried():
    fn = MagicMock(side_effect=APIError('{"code": 40310000, "message": "insufficient balance"}'))
    with pytest.raises(APIError):
        with_retries(fn, what="t", attempts=3, sleep=lambda s: None)
    assert fn.call_count == 1


def test_broker_place_retries_transient_failures():
    b, client = make_broker()
    client.submit_order.side_effect = [TimeoutError("slow"), MagicMock(id="oid-1")]
    assert b.place_limit("buy", 1.0, 1.0, "c") == "oid-1"
    assert client.submit_order.call_count == 2


# ---- cancel-and-replace ------------------------------------------------------
def test_requote_cancels_old_orders_before_placing_new():
    b, client = make_broker()
    calls = MagicMock()
    client.cancel_order_by_id.side_effect = lambda oid: calls.cancel(oid)
    orig = client.submit_order.side_effect
    client.submit_order.side_effect = lambda order_data: (calls.place(order_data.client_order_id), orig(order_data))[1]
    qm = QuoteManager(b, run_id="r1")
    qm.requote(1, 99.0, 101.0, 0.001)
    qm.requote(2, 98.0, 100.0, 0.001)
    assert calls.mock_calls == [
        call.place("mm-r1-1-buy"), call.place("mm-r1-1-sell"),
        call.cancel("oid-mm-r1-1-buy"), call.cancel("oid-mm-r1-1-sell"),
        call.place("mm-r1-2-buy"), call.place("mm-r1-2-sell"),
    ]
    assert {s: o.price for s, o in qm.live.items()} == {"buy": 98.0, "sell": 100.0}


def test_requote_with_one_side_blocked_leaves_no_stale_order():
    b, client = make_broker()
    qm = QuoteManager(b, run_id="r1")
    qm.requote(1, 99.0, 101.0, 0.001)
    qm.requote(2, 99.0, None, 0.001)      # e.g. no inventory to sell
    assert set(qm.live) == {"buy"}
    client.cancel_order_by_id.assert_any_call("oid-mm-r1-1-sell")


def test_filled_order_is_not_cancelled_again():
    b, client = make_broker()
    qm = QuoteManager(b, run_id="r1")
    qm.requote(1, 99.0, 101.0, 0.001)
    qm.on_filled("mm-r1-1-buy", fully=True)
    qm.requote(2, 99.0, 101.0, 0.001)
    cancelled = [c.args[0] for c in client.cancel_order_by_id.call_args_list]
    assert cancelled == ["oid-mm-r1-1-sell"]


def test_dry_run_never_touches_broker_and_logs_intent():
    logged = []
    qm = QuoteManager(None, run_id="r1", dry_run=True, on_order=lambda **kw: logged.append(kw))
    qm.requote(1, 99.0, 101.0, 0.001)
    qm.requote(2, 98.0, 100.0, 0.001)
    qm.cancel_all(3)
    assert [(r["action"], r["side"], r["status"]) for r in logged] == [
        ("new", "buy", "dry_run"), ("new", "sell", "dry_run"),
        ("cancel", "buy", "dry_run"), ("cancel", "sell", "dry_run"),
        ("new", "buy", "dry_run"), ("new", "sell", "dry_run"),
        ("cancel", "buy", "dry_run"), ("cancel", "sell", "dry_run"),
    ]
    assert qm.live == {}


def test_cancel_all_calls_broker():
    b, client = make_broker()
    qm = QuoteManager(b, run_id="r1")
    qm.requote(1, 99.0, 101.0, 0.001)
    qm.cancel_all(2)
    client.cancel_orders.assert_called_once()
    assert qm.live == {}


# ---- should_requote ----------------------------------------------------------
def test_should_requote_rules():
    assert should_requote(None, 100.0, None, 0.0, 5.0, 30.0)                 # never quoted
    assert not should_requote(100.0, 104.0, 0.0, 10.0, 5.0, 30.0)           # small move, fresh
    assert should_requote(100.0, 105.5, 0.0, 10.0, 5.0, 30.0)               # moved > threshold
    assert should_requote(100.0, 100.0, 0.0, 30.5, 5.0, 30.0)               # too old


# ---- sell sizing -------------------------------------------------------------
from broker import sell_qty  # noqa: E402


def test_sell_qty_full_lot_when_held():
    assert sell_qty(0.001, 0.003, 0.0001, 0.0001) == pytest.approx(0.001)


def test_sell_qty_shrinks_to_holdings_after_btc_fee():
    # bought 0.001, 0.15% fee taken in BTC -> hold 0.0009985 -> sell 0.0009 on a 0.0001 grid
    assert sell_qty(0.001, 0.0009985, 0.0001, 0.0001) == pytest.approx(0.0009)


def test_sell_qty_zero_when_below_minimum_or_flat():
    assert sell_qty(0.001, 0.00005, 0.0001, 0.0001) == 0.0
    assert sell_qty(0.001, 0.0, 0.0001, 0.0001) == 0.0


def test_requote_uses_separate_ask_qty():
    b, client = make_broker()
    QuoteManager(b, run_id="r").requote(1, 99.0, 101.0, 0.001, ask_qty=0.0009)
    sizes = {c.kwargs["order_data"].side: c.kwargs["order_data"].qty for c in client.submit_order.call_args_list}
    assert sizes == {OrderSide.BUY: 0.001, OrderSide.SELL: 0.0009}

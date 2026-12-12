"""Alpaca PAPER trading: place / cancel limit orders and read the position.

Safety: the only way to build a real client is Broker.from_keys(), which hardcodes
paper=True and then checks the client really points at the paper endpoint.
There is no flag to turn this off.

Every network call goes through with_retries(): exponential backoff on transient
errors (network failures, HTTP 429 and 5xx); 4xx business errors fail fast. After
the last attempt the error is logged and re-raised so the caller's kill switch sees it.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

log = logging.getLogger("broker")

PAPER = True  # hard rule: never trade real money. Do not change.

T = TypeVar("T")


def is_transient(exc: Exception) -> bool:
    """Retry network-level failures, rate limits and server errors; not 4xx rejections."""
    status = getattr(exc, "status_code", None)
    if status is None:
        # Network failures carry no HTTP status. requests' ConnectionError and Timeout
        # both subclass OSError, as do the built-in ConnectionError and TimeoutError.
        return isinstance(exc, OSError)
    return status == 429 or status >= 500


def with_retries(fn: Callable[[], T], *, what: str, attempts: int = 4, base_delay: float = 0.5,
                 sleep: Callable[[float], None] = time.sleep,
                 retryable: Callable[[Exception], bool] = is_transient) -> T:
    """Call fn(); on a retryable error wait base_delay * 2**i and try again.

    Delays for attempts=4, base_delay=0.5: 0.5s, 1s, 2s (then give up).
    """
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - we re-raise below
            last = i == attempts - 1
            if last or not retryable(exc):
                log.error("%s failed (attempt %d/%d): %r", what, i + 1, attempts, exc)
                raise
            delay = base_delay * 2**i
            log.warning("%s failed (attempt %d/%d): %r; retrying in %.2fs", what, i + 1, attempts, exc, delay)
            sleep(delay)
    raise AssertionError("unreachable")


@dataclass
class OpenOrder:
    order_id: str
    client_order_id: str
    side: str
    price: float
    qty: float
    step: int


class Broker:
    def __init__(self, client: Any, symbol: str = "BTC/USD", attempts: int = 4, base_delay: float = 0.5,
                 sleep: Callable[[float], None] = time.sleep):
        self.client = client
        self.symbol = symbol
        self.position_symbol = symbol.replace("/", "")  # positions endpoint uses BTCUSD
        self._retry = dict(attempts=attempts, base_delay=base_delay, sleep=sleep)

    @classmethod
    def from_keys(cls, api_key: str, secret_key: str, symbol: str = "BTC/USD") -> Broker:
        from alpaca.trading.client import TradingClient

        client = TradingClient(api_key, secret_key, paper=True)  # hard rule: paper only
        base_url = getattr(client, "_base_url", "")
        if "paper-api" not in str(getattr(base_url, "value", base_url)):
            raise RuntimeError("Refusing to run: trading client is not on the paper endpoint")
        return cls(client, symbol)

    def place_limit(self, side: str, price: float, qty: float, client_order_id: str) -> str:
        """Submit a GTC limit order; returns Alpaca's order id."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest

        if side not in ("buy", "sell") or not price > 0 or not qty > 0:
            raise ValueError(f"bad order: {side} {qty} @ {price}")
        request = LimitOrderRequest(
            symbol=self.symbol,
            qty=qty,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.GTC,   # crypto supports gtc and ioc only
            limit_price=price,
            client_order_id=client_order_id,
        )
        order = with_retries(lambda: self.client.submit_order(order_data=request),
                             what=f"place {side} {qty}@{price}", **self._retry)
        return str(order.id)

    def cancel(self, order_id: str) -> bool:
        """Cancel one order. Returns False if it was already gone (filled/cancelled: 404/422)."""
        try:
            with_retries(lambda: self.client.cancel_order_by_id(order_id), what=f"cancel {order_id}", **self._retry)
            return True
        except Exception as exc:
            if getattr(exc, "status_code", None) in (404, 422):
                log.info("cancel %s: order no longer open (%s)", order_id, exc)
                return False
            raise

    def cancel_all(self) -> None:
        with_retries(self.client.cancel_orders, what="cancel_all", **self._retry)

    def asset_increments(self) -> tuple[float | None, float | None, float | None]:
        """(min_order_size, min_trade_increment, price_increment) from Alpaca's asset record."""
        asset = with_retries(lambda: self.client.get_asset(self.symbol), what="get_asset", **self._retry)
        return asset.min_order_size, asset.min_trade_increment, asset.price_increment

    def get_position(self) -> float:
        """Signed BTC position; 0.0 when Alpaca reports no position (404)."""
        try:
            pos = with_retries(lambda: self.client.get_open_position(self.position_symbol),
                               what="get_position", **self._retry)
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                return 0.0
            raise
        return float(pos.qty)


@dataclass
class QuoteManager:
    """Keeps at most one resting bid and one resting ask; requotes by cancel-then-place.

    In dry-run mode it records what it *would* send and never touches the broker.
    """

    broker: Broker | None
    run_id: str
    dry_run: bool = False
    on_order: Callable[..., None] | None = None   # store.log_order-compatible callback
    live: dict[str, OpenOrder] = field(default_factory=dict)  # side -> order
    by_client_id: dict[str, OpenOrder] = field(default_factory=dict)

    def client_order_id(self, step: int, side: str) -> str:
        return f"mm-{self.run_id}-{step}-{side}"

    def _log(self, **kw) -> None:
        if self.on_order:
            self.on_order(**kw)

    def cancel_side(self, side: str, step: int) -> None:
        order = self.live.pop(side, None)
        if order is None:
            return
        if not self.dry_run:
            self.broker.cancel(order.order_id)
        self._log(step=step, client_order_id=order.client_order_id, action="cancel",
                  status="dry_run" if self.dry_run else "sent", side=side, price=order.price, qty=order.qty)

    def requote(self, step: int, bid: float | None, ask: float | None, qty: float,
                ask_qty: float | None = None) -> None:
        """Cancel both resting quotes first (never leave stale prices), then post the new ones.

        ask_qty defaults to qty; paper mode passes a smaller one when fees (charged in BTC)
        leave us holding slightly less than a full lot.
        """
        for side in ("buy", "sell"):
            self.cancel_side(side, step)
        for side, price, qty in (("buy", bid, qty), ("sell", ask, qty if ask_qty is None else ask_qty)):
            if price is None:
                continue
            cid = self.client_order_id(step, side)
            order_id = f"dry-{cid}" if self.dry_run else self.broker.place_limit(side, price, qty, cid)
            order = OpenOrder(order_id, cid, side, price, qty, step)
            self.live[side] = order
            self.by_client_id[cid] = order
            self._log(step=step, client_order_id=cid, action="new",
                      status="dry_run" if self.dry_run else "sent", side=side, price=price, qty=qty)

    def on_filled(self, client_order_id: str, fully: bool) -> None:
        """Forget a resting order once it is completely filled."""
        order = self.by_client_id.get(client_order_id)
        if order and fully and self.live.get(order.side) is order:
            del self.live[order.side]

    def cancel_all(self, step: int) -> None:
        if not self.dry_run and self.broker is not None:
            self.broker.cancel_all()
        for side in list(self.live):
            order = self.live.pop(side)
            self._log(step=step, client_order_id=order.client_order_id, action="cancel",
                      status="dry_run" if self.dry_run else "sent", side=side, price=order.price, qty=order.qty)


def should_requote(last_mid: float | None, mid: float, quoted_at: float | None, now: float,
                   threshold: float, max_age: float) -> bool:
    """Requote if we have never quoted, the mid moved more than threshold, or quotes are too old."""
    if last_mid is None or quoted_at is None:
        return True
    return abs(mid - last_mid) > threshold or now - quoted_at > max_age


def sell_qty(order_qty: float, held: float, increment: float, min_qty: float) -> float:
    """Largest sell size <= order_qty that we actually hold, on the quantity grid; 0 if too small.

    Alpaca charges crypto fees in the asset received, so buying 0.001 BTC leaves slightly
    less than 0.001 BTC in the account, and a full-lot sell would be rejected.
    """
    if not increment > 0:
        raise ValueError("increment must be > 0")
    qty = math.floor(min(order_qty, max(held, 0.0)) / increment + 1e-9) * increment
    qty = round(qty, 12)
    return qty if qty >= min_qty - 1e-12 else 0.0

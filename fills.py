"""Alpaca trade-updates stream -> our PnL tracker and SQLite store.

Only fill / partial_fill events for our symbol and our client_order_id prefix are used.
Each execution is processed once (de-duplicated by execution_id), because a reconnecting
WebSocket can replay events. The stream runs in its own thread; on_fill callbacks must be
thread-safe (bot.py takes a lock).
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass

log = logging.getLogger("fills")

FILL_EVENTS = ("fill", "partial_fill")


@dataclass(frozen=True)
class FillEvent:
    client_order_id: str
    side: str
    price: float
    qty: float           # quantity of *this* execution, not cumulative
    fully_filled: bool
    position_qty: float | None = None   # account position after this fill, as Alpaca reports it


def _value(x) -> str:
    """Enums (OrderSide.BUY, TradeEvent.FILL) and plain strings -> lowercase string."""
    return str(getattr(x, "value", x)).lower()


def parse_trade_update(update, symbol: str, prefix: str) -> FillEvent | None:
    """Turn an alpaca TradeUpdate into a FillEvent, or None if it is not one of our fills."""
    event = _value(update.event)
    order = update.order
    if event not in FILL_EVENTS:
        return None
    if order.symbol != symbol or not str(order.client_order_id).startswith(prefix):
        return None
    if update.price is None or update.qty is None:
        log.warning("fill event without price/qty: %r", update)
        return None
    return FillEvent(
        client_order_id=order.client_order_id,
        side=_value(order.side),
        price=float(update.price),
        qty=float(update.qty),
        fully_filled=event == "fill",
        position_qty=None if getattr(update, "position_qty", None) is None else float(update.position_qty),
    )


class FillListener:
    def __init__(self, symbol: str, prefix: str, on_fill: Callable[[FillEvent], None]):
        self.symbol = symbol
        self.prefix = prefix
        self.on_fill = on_fill
        self._seen: set[str] = set()
        self._stream = None
        self._thread: threading.Thread | None = None

    async def handle(self, update) -> None:
        exec_id = str(update.execution_id) if getattr(update, "execution_id", None) else None
        if exec_id and exec_id in self._seen:
            return
        fill = parse_trade_update(update, self.symbol, self.prefix)
        if fill is None:
            return
        if exec_id:
            self._seen.add(exec_id)
        try:
            self.on_fill(fill)
        except Exception:  # never let a bug kill the stream thread silently
            log.exception("on_fill callback failed for %s", fill)

    def start(self, api_key: str, secret_key: str) -> None:
        from alpaca.trading.stream import TradingStream

        self._stream = TradingStream(api_key, secret_key, paper=True)  # hard rule: paper only
        self._stream.subscribe_trade_updates(self.handle)
        self._thread = threading.Thread(target=self._stream.run, name="trade-updates", daemon=True)
        self._thread.start()
        log.info("trade-updates stream started")

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
        if self._thread is not None:
            self._thread.join(timeout=5)

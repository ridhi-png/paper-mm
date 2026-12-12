"""Live BTC/USD market data from Alpaca's crypto WebSocket (alpaca-py CryptoDataStream).

The stream runs its own asyncio loop in a background thread (CryptoDataStream.run()).
Handlers write the latest quote under a lock; the bot thread reads it with mid() and
checks freshness with is_stale(). The clock is injectable so staleness is unit-testable.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

log = logging.getLogger("market_data")


@dataclass(frozen=True)
class Snapshot:
    bid: float
    ask: float
    mid: float
    updated_at: float  # clock() time of the last quote we accepted


class MarketData:
    def __init__(self, symbol: str = "BTC/USD", clock: Callable[[], float] = time.monotonic):
        self.symbol = symbol
        self.clock = clock
        self._lock = threading.Lock()
        self._snapshot: Snapshot | None = None
        self.last_trade_price: float | None = None
        self._stream = None
        self._thread: threading.Thread | None = None

    # --- handlers (called on the stream's event loop) -------------------
    async def on_quote(self, q) -> None:
        self.update_quote(float(q.bid_price), float(q.ask_price))

    async def on_trade(self, t) -> None:
        with self._lock:
            self.last_trade_price = float(t.price)

    def update_quote(self, bid: float, ask: float) -> bool:
        """Accept a top-of-book quote. Rejects one-sided, non-positive or crossed books."""
        if not (bid > 0 and ask > 0 and ask >= bid):
            log.debug("ignored bad quote bid=%s ask=%s", bid, ask)
            return False
        with self._lock:
            self._snapshot = Snapshot(bid, ask, (bid + ask) / 2.0, self.clock())
        return True

    # --- readers (called from the bot thread) ---------------------------
    def snapshot(self) -> Snapshot | None:
        with self._lock:
            return self._snapshot

    def mid(self) -> float | None:
        snap = self.snapshot()
        return snap.mid if snap else None

    def age(self) -> float | None:
        snap = self.snapshot()
        return None if snap is None else self.clock() - snap.updated_at

    def is_stale(self, max_age_seconds: float) -> bool:
        """True if we have never had a quote, or the last one is older than max_age_seconds."""
        age = self.age()
        return age is None or age > max_age_seconds

    # --- lifecycle --------------------------------------------------------
    def start(self, api_key: str, secret_key: str) -> None:
        """Connect and subscribe in a daemon thread. Returns immediately."""
        from alpaca.data.live import CryptoDataStream

        self._stream = CryptoDataStream(api_key, secret_key)
        self._stream.subscribe_quotes(self.on_quote, self.symbol)
        self._stream.subscribe_trades(self.on_trade, self.symbol)
        self._thread = threading.Thread(target=self._stream.run, name="market-data", daemon=True)
        self._thread.start()
        log.info("market data stream started for %s", self.symbol)

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
        if self._thread is not None:
            self._thread.join(timeout=5)

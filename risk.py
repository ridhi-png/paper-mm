"""Risk checks. Pure functions plus a tiny state holder; no I/O."""
from __future__ import annotations

from dataclasses import dataclass

_EPS = 1e-12


def position_ok(inventory: float, side: str, limit: float, qty: float, floor: float | None = None) -> bool:
    """Can we post `qty` on `side` without breaching the inventory band if it fills?

    The band is [floor, limit]; floor defaults to -limit (symmetric). Use floor=0.0
    where short selling is not allowed (Alpaca crypto).
    """
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    if limit < 0 or qty <= 0:
        raise ValueError("limit must be >= 0 and qty > 0")
    lower = -limit if floor is None else floor
    if side == "buy":
        return inventory + qty <= limit + _EPS
    return inventory - qty >= lower - _EPS


def drawdown_breached(peak: float, equity: float, max_dd: float) -> bool:
    """True when equity has fallen more than max_dd below its running peak."""
    if max_dd < 0:
        raise ValueError("max_dd must be >= 0")
    return peak - equity > max_dd


def data_stale(last_update: float | None, now: float, max_age: float) -> bool:
    """True when we have no data yet, or the last update is older than max_age seconds."""
    return last_update is None or now - last_update > max_age


@dataclass
class KillSwitch:
    """Tracks the running equity peak and consecutive broker errors; reports why to stop."""

    max_drawdown: float
    max_broker_errors: int
    peak: float = float("-inf")
    broker_errors: int = 0
    reason: str | None = None

    def update_equity(self, equity: float) -> None:
        self.peak = max(self.peak, equity)
        if self.reason is None and drawdown_breached(self.peak, equity, self.max_drawdown):
            self.reason = f"drawdown {self.peak - equity:.2f} > {self.max_drawdown:.2f}"

    def update_data(self, stale: bool) -> None:
        if self.reason is None and stale:
            self.reason = "stale market data"

    def broker_ok(self) -> None:
        self.broker_errors = 0

    def broker_failed(self) -> None:
        self.broker_errors += 1
        if self.reason is None and self.broker_errors >= self.max_broker_errors:
            self.reason = f"{self.broker_errors} consecutive broker errors"

    @property
    def tripped(self) -> bool:
        return self.reason is not None

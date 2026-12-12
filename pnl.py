"""Average-cost PnL accounting. Pure state machine, no I/O.

Conventions
-----------
* inventory is signed: long > 0, short < 0 (base units, e.g. BTC).
* avg_cost is the average entry price of the *open* position (0 when flat).
* realized is trading PnL from closed quantity, *before* fees.
* fees is the cumulative fee paid (positive = cost; a maker rebate would be negative).
* net_realized = realized - fees.
* unrealized(mark) = inventory * (mark - avg_cost).
* total(mark) = net_realized + unrealized(mark).

On each fill:
  1. Same direction as the position (or flat): blend avg_cost by quantity.
  2. Opposite direction: close min(qty, |inventory|) at avg_cost, book realized PnL.
     If qty exceeds |inventory| the position flips; the leftover opens at the fill price.
"""
from __future__ import annotations

from dataclasses import dataclass

_EPS = 1e-12  # treat |inventory| below this as flat (float round-off)


@dataclass
class PnLTracker:
    fee_rate: float = 0.0  # fraction of notional charged per fill
    inventory: float = 0.0
    avg_cost: float = 0.0
    realized: float = 0.0
    fees: float = 0.0

    def on_fill(self, side: str, price: float, qty: float) -> None:
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        if not price > 0:
            raise ValueError(f"price must be > 0, got {price}")
        if not qty > 0:
            raise ValueError(f"qty must be > 0, got {qty}")

        self.fees += price * qty * self.fee_rate
        signed_qty = qty if side == "buy" else -qty

        same_direction = self.inventory == 0 or (self.inventory > 0) == (signed_qty > 0)
        if same_direction:
            new_inventory = self.inventory + signed_qty
            self.avg_cost = (abs(self.inventory) * self.avg_cost + qty * price) / abs(new_inventory)
            self.inventory = new_inventory
            return

        # Opposite direction: close what we can at the average cost.
        closed = min(qty, abs(self.inventory))
        direction = 1.0 if self.inventory > 0 else -1.0  # +1 long, -1 short
        self.realized += direction * (price - self.avg_cost) * closed

        self.inventory += signed_qty
        if abs(self.inventory) < _EPS:
            self.inventory = 0.0
            self.avg_cost = 0.0
        elif (self.inventory > 0) != (direction > 0):
            # Sign flipped: the leftover quantity is a fresh position opened at this price.
            self.avg_cost = price
        # else: partial close, avg_cost of the remaining position is unchanged.

    @property
    def net_realized(self) -> float:
        return self.realized - self.fees

    def unrealized(self, mark: float) -> float:
        return self.inventory * (mark - self.avg_cost)

    def total(self, mark: float) -> float:
        return self.net_realized + self.unrealized(mark)

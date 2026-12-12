"""Seeded offline market: an arithmetic random-walk mid plus a Poisson fill model.

Fill model (the one Avellaneda-Stoikov assume):
    A resting quote at distance delta from the mid is hit by market orders with
    intensity lambda(delta) = A * exp(-k * delta). Over one step of length dt the
    fill probability is 1 - exp(-lambda * dt).
    In addition, if the mid moves *through* our price we are always filled
    (trade-through), because a real book would have executed against us.

Known simplifications (see docs/METHODOLOGY.md): no queue position, no latency,
no partial fills, fills at our limit price, the mid is not affected by our orders.
"""
from __future__ import annotations

import math

import numpy as np


class MarketSimulator:
    def __init__(self, start_mid: float, sigma: float, dt: float, arrival_a: float, arrival_k: float, seed: int):
        if sigma < 0 or dt <= 0 or arrival_a < 0 or arrival_k <= 0:
            raise ValueError("invalid simulator parameters")
        self.mid = start_mid
        self.sigma = sigma
        self.dt = dt
        self.arrival_a = arrival_a
        self.arrival_k = arrival_k
        self.rng = np.random.default_rng(seed)

    def step(self) -> float:
        """Advance one step: mid += sigma * sqrt(dt) * N(0, 1)."""
        self.mid += self.sigma * math.sqrt(self.dt) * self.rng.standard_normal()
        return self.mid

    def fill_probability(self, distance: float) -> float:
        """P(at least one hit in dt) for a quote `distance` USD away from the mid."""
        intensity = self.arrival_a * math.exp(-self.arrival_k * max(distance, 0.0))
        return 1.0 - math.exp(-intensity * self.dt)

    def match(self, bid: float | None, ask: float | None, mid_before: float, mid_after: float) -> tuple[bool, bool]:
        """Decide whether our resting bid/ask were filled during the step just taken.

        Distances are measured from the mid at the time we quoted (mid_before).
        A side that is None (not posted) is never filled. Random draws are taken for
        both sides every step so the RNG sequence does not depend on what we posted.
        """
        u_bid, u_ask = self.rng.random(), self.rng.random()
        bid_filled = bid is not None and (
            mid_after <= bid or u_bid < self.fill_probability(mid_before - bid)
        )
        ask_filled = ask is not None and (
            mid_after >= ask or u_ask < self.fill_probability(ask - mid_before)
        )
        return bid_filled, ask_filled

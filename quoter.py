"""Avellaneda-Stoikov quoting: pure math, no I/O.

Notation (Avellaneda & Stoikov, 2008):
    s      mid price
    q      inventory, signed (long > 0), in base units (BTC)
    gamma  risk aversion (> 0)
    sigma  volatility of the mid, in price units per sqrt(time unit) (>= 0)
    tau    time remaining, T - t, in the same time unit as sigma
    k      order-arrival decay: fill intensity lambda(delta) = A * exp(-k * delta)

    reservation price  r = s - q * gamma * sigma^2 * tau
    optimal spread     delta = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)
    quotes             bid = r - delta / 2,  ask = r + delta / 2
"""
from __future__ import annotations

import math


def _validate(gamma: float, sigma: float, tau: float, k: float | None = None) -> None:
    # Written as "not x > 0" so that NaN is rejected too (NaN comparisons are False).
    if not gamma > 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    if k is not None and not k > 0:
        raise ValueError(f"k must be > 0, got {k}")
    if not sigma >= 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if not tau >= 0:
        raise ValueError(f"tau must be >= 0, got {tau}")


def reservation_price(mid: float, inventory: float, gamma: float, sigma: float, tau: float) -> float:
    """Mid shifted against inventory: long -> lower (eager to sell), short -> higher."""
    _validate(gamma, sigma, tau)
    return mid - inventory * gamma * sigma**2 * tau


def optimal_spread(gamma: float, sigma: float, tau: float, k: float) -> float:
    """Total bid-ask width (ask - bid)."""
    _validate(gamma, sigma, tau, k)
    return gamma * sigma**2 * tau + (2.0 / gamma) * math.log(1.0 + gamma / k)


def quotes(
    mid: float, inventory: float, gamma: float, sigma: float, tau: float, k: float
) -> tuple[float, float]:
    """Return (bid, ask) placed symmetrically around the reservation price."""
    _validate(gamma, sigma, tau, k)
    r = reservation_price(mid, inventory, gamma, sigma, tau)
    half = optimal_spread(gamma, sigma, tau, k) / 2.0
    return r - half, r + half


def round_to_tick(bid: float, ask: float, tick: float) -> tuple[float, float]:
    """Snap quotes to the exchange tick, always *away* from the mid (never tighter).

    bid rounds down, ask rounds up. A tiny epsilon stops values like 100.0000000001
    from being pushed a whole tick by float noise.
    """
    if not tick > 0:
        raise ValueError(f"tick must be > 0, got {tick}")
    eps = 1e-9
    rounded_bid = math.floor(bid / tick + eps) * tick
    rounded_ask = math.ceil(ask / tick - eps) * tick
    if rounded_ask <= rounded_bid:  # only possible for a zero-width input
        rounded_ask = rounded_bid + tick
    return rounded_bid, rounded_ask

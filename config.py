"""All tunable parameters in one frozen dataclass.

Units (used everywhere in the code):
    time       seconds
    price      USD
    inventory  BTC in the PnL tracker; *lots* (multiples of order_qty) inside the quoter
    sigma      USD per sqrt(second)
    k          1 / USD    (fill intensity lambda(delta) = A * exp(-k * delta))
    gamma      risk aversion applied to inventory measured in lots
"""
from __future__ import annotations

import os
from dataclasses import dataclass

SECONDS_PER_YEAR = 365 * 24 * 3600  # crypto trades 24/7


@dataclass(frozen=True)
class Config:
    # --- Market ---------------------------------------------------------
    symbol: str = "BTC/USD"
    tick_size: float = 1.0           # price increment; bid rounds down, ask rounds up
    qty_increment: float = 0.0001    # BTC quantity step     } defaults; paper mode replaces
    min_order_qty: float = 0.0001    # smallest BTC order    } these with the live asset values

    # --- Avellaneda-Stoikov model ---------------------------------------
    gamma: float = 0.001             # risk aversion
    k: float = 0.1                   # order-arrival decay per USD of distance from mid
    tau_seconds: float = 60.0        # rolling horizon T - t
    sigma_window: int = 120          # number of mid changes in the rolling sigma estimate
    sigma_default: float = 8.0       # USD/sqrt(s), used until the window is full

    # --- Sizing and risk ------------------------------------------------
    order_qty: float = 0.001         # BTC per quote (one lot)
    max_inventory_lots: int = 5      # long limit
    min_inventory_lots: int = -5     # short limit (paper mode overrides to 0: no crypto shorting)
    max_drawdown_usd: float = 25.0   # kill switch: peak-to-current equity drop
    max_data_age_s: float = 10.0     # kill switch: market data older than this
    max_broker_errors: int = 5       # kill switch: consecutive broker failures
    fee_rate: float = 0.0015         # Alpaca crypto tier-1 maker fee (0.15% of notional), paper mode

    # --- Offline simulator ----------------------------------------------
    sim_start_mid: float = 90_000.0
    sim_sigma: float = 8.0           # true USD/sqrt(s) of the simulated mid
    sim_dt: float = 1.0              # seconds per step
    sim_arrival_A: float = 0.5       # fill intensity at zero distance, per second
    sim_arrival_k: float = 0.1       # true decay of the simulated fill intensity, per USD
    sim_fee_rate: float = 0.0        # fee-free by default so the sim isolates the model's edge;
                                     # run with --fee-rate 0.0015 to see Alpaca's fee drag

    # --- Live paper loop ------------------------------------------------
    loop_interval_s: float = 1.0
    requote_threshold_usd: float = 5.0   # requote when mid moves more than this
    quote_max_age_s: float = 30.0        # ...or when resting quotes are older than this
    reconcile_every: int = 60            # steps between position checks against the broker

    db_path: str = "paper_mm.db"

    def __post_init__(self) -> None:
        if not self.gamma > 0 or not self.k > 0:
            raise ValueError("gamma and k must be > 0")
        if not self.order_qty > 0:
            raise ValueError("order_qty must be > 0")
        if self.min_inventory_lots > 0 or self.max_inventory_lots < 0:
            raise ValueError("inventory limits must bracket zero")
        if not (0 <= self.fee_rate < 0.01 and 0 <= self.sim_fee_rate < 0.01):
            raise ValueError("fee_rate looks wrong (expected a fraction like 0.0015)")
        if self.sigma_window < 2:
            raise ValueError("sigma_window must be >= 2")

    @property
    def max_inventory(self) -> float:
        return self.max_inventory_lots * self.order_qty

    @property
    def min_inventory(self) -> float:
        return self.min_inventory_lots * self.order_qty


def load_alpaca_keys() -> tuple[str, str]:
    """Read Alpaca PAPER keys from the environment (.env is loaded via python-dotenv).

    Keys are never hardcoded or logged. Raises a clear error if either is missing.
    """
    from dotenv import load_dotenv

    load_dotenv()
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret or "your_paper" in key:
        raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (see .env.example)")
    return key, secret

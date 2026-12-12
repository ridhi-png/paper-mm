"""Main loop.

    python bot.py --mode sim --steps 5000 --seed 42      # offline, seeded
    python bot.py --mode paper --dry-run                  # live feed, log orders only
    python bot.py --mode paper                            # Alpaca PAPER account

Each step: estimate sigma -> quote -> apply position limits -> (market moves, fills)
-> update PnL -> log -> check kill switches.
"""
from __future__ import annotations

import argparse
import logging
import signal
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

from calibrate import estimate_sigma
from config import Config
from pnl import PnLTracker
from quoter import quotes, reservation_price, round_to_tick
from broker import Broker, QuoteManager, sell_qty, should_requote
from risk import KillSwitch, position_ok
from simulator import MarketSimulator
from store import Store

log = logging.getLogger("bot")


@dataclass(frozen=True)
class QuoteDecision:
    reservation: float
    bid: float | None   # None = side not posted (position limit)
    ask: float | None


def current_sigma(cfg: Config, mids: deque[float], dt: float) -> float:
    """Rolling sigma once the window is full; the configured default before that."""
    if len(mids) < cfg.sigma_window + 1:
        return cfg.sigma_default
    return estimate_sigma(list(mids), cfg.sigma_window, dt)


def decide_quotes(cfg: Config, mid: float, inventory: float, sigma: float, floor: float) -> QuoteDecision:
    """Model quotes, snapped to the tick, with sides dropped if a fill would breach limits.

    The quoter sees inventory in lots (inventory / order_qty) so gamma is independent of
    the order size.
    """
    q_lots = inventory / cfg.order_qty
    raw_bid, raw_ask = quotes(mid, q_lots, cfg.gamma, sigma, cfg.tau_seconds, cfg.k)
    bid, ask = round_to_tick(raw_bid, raw_ask, cfg.tick_size)
    r = reservation_price(mid, q_lots, cfg.gamma, sigma, cfg.tau_seconds)
    can_buy = position_ok(inventory, "buy", cfg.max_inventory, cfg.order_qty, floor)
    can_sell = position_ok(inventory, "sell", cfg.max_inventory, cfg.order_qty, floor)
    return QuoteDecision(r, bid if can_buy else None, ask if can_sell else None)


def record_fill(store: Store, pnl: PnLTracker, step: int, side: str, price: float, qty: float,
                mid: float | None, client_order_id: str | None) -> None:
    fees_before = pnl.fees
    pnl.on_fill(side, price, qty)
    store.log_fill(step, side, price, qty, pnl.fees - fees_before, mid, client_order_id)


def run_sim(cfg: Config, steps: int, seed: int) -> str:
    sim = MarketSimulator(cfg.sim_start_mid, cfg.sim_sigma, cfg.sim_dt,
                          cfg.sim_arrival_A, cfg.sim_arrival_k, seed)
    sim_time = [0.0]  # simulated clock so timestamps (and Sharpe annualization) are in sim seconds
    store = Store(cfg.db_path, "sim", repr(cfg), clock=lambda: sim_time[0])
    pnl = PnLTracker(cfg.sim_fee_rate)
    kill = KillSwitch(cfg.max_drawdown_usd, cfg.max_broker_errors)
    mids: deque[float] = deque([sim.mid], maxlen=cfg.sigma_window + 1)

    step = 0
    for step in range(1, steps + 1):
        mid = sim.mid
        sigma = current_sigma(cfg, mids, cfg.sim_dt)
        store.log_tick(step, mid, sigma)

        d = decide_quotes(cfg, mid, pnl.inventory, sigma, cfg.min_inventory)
        store.log_quote(step, mid, d.reservation, d.bid, d.ask, pnl.inventory, sigma)
        for side, px in (("buy", d.bid), ("sell", d.ask)):
            if px is not None:
                store.log_order(step, f"{store.run_id}-{step}-{side}", "new", "sim", side, px, cfg.order_qty)

        new_mid = sim.step()
        sim_time[0] += cfg.sim_dt
        mids.append(new_mid)
        bid_hit, ask_hit = sim.match(d.bid, d.ask, mid, new_mid)
        if bid_hit:
            record_fill(store, pnl, step, "buy", d.bid, cfg.order_qty, mid, f"{store.run_id}-{step}-buy")
        if ask_hit:
            record_fill(store, pnl, step, "sell", d.ask, cfg.order_qty, mid, f"{store.run_id}-{step}-sell")

        total = pnl.total(new_mid)
        kill.update_equity(total)
        store.log_equity(step, new_mid, pnl.inventory, pnl.avg_cost, pnl.realized, pnl.fees,
                         pnl.unrealized(new_mid), total, f"killed: {kill.reason}" if kill.tripped else "ok")
        if kill.tripped:
            log.warning("Kill switch at step %d: %s", step, kill.reason)
            break

    store.close()
    log.info("Sim done: %d steps, run %s, inventory %.4f BTC, total PnL %.4f USD (fees %.4f)",
             step, store.run_id, pnl.inventory, pnl.total(sim.mid), pnl.fees)
    return store.run_id


def run_paper(cfg: Config, *, market, broker: Broker | None, dry_run: bool, steps: int,
              clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
              fill_listener_factory: Callable | None = None) -> str:
    """Live loop against the Alpaca feed and (unless dry_run) the Alpaca PAPER account.

    market:  object with mid() and is_stale(max_age) (market_data.MarketData)
    broker:  broker.Broker, or None in dry-run
    steps:   loop iterations; 0 = until Ctrl+C or a kill switch
    fill_listener_factory(prefix, on_fill) -> started listener with stop(); None in dry-run

    Alpaca crypto cannot be shorted, so the inventory floor is 0 and the ask is only
    posted when we hold at least one lot.
    """
    store = Store(cfg.db_path, "paper-dry" if dry_run else "paper", repr(cfg))
    pnl = PnLTracker(cfg.fee_rate)
    kill = KillSwitch(cfg.max_drawdown_usd, cfg.max_broker_errors)
    lock = threading.RLock()   # guards pnl, quote manager and store between loop and fill thread
    if not dry_run:
        min_size, qty_inc, px_inc = broker.asset_increments()
        cfg = replace(cfg, min_order_qty=min_size or cfg.min_order_qty,
                      qty_increment=qty_inc or cfg.qty_increment, tick_size=px_inc or cfg.tick_size)
        log.info("Asset increments: min qty %s, qty step %s, tick %s", cfg.min_order_qty,
                 cfg.qty_increment, cfg.tick_size)
    qm = QuoteManager(broker, store.run_id, dry_run=dry_run, on_order=store.log_order)
    mids: deque[float] = deque(maxlen=cfg.sigma_window + 1)
    floor = 0.0
    state = {"step": 0, "held": 0.0}   # held = BTC actually in the account (broker's number)
    listener = None

    def on_fill(fill) -> None:
        with lock:
            record_fill(store, pnl, state["step"], fill.side, fill.price, fill.qty, market.mid(), fill.client_order_id)
            qm.on_filled(fill.client_order_id, fill.fully_filled)
            state["held"] = fill.position_qty if fill.position_qty is not None else pnl.inventory
            store.commit()
        log.info("FILL %s %.6f @ %.2f -> inventory %.6f", fill.side, fill.qty, fill.price, pnl.inventory)

    def broker_call(fn, *args) -> bool:
        try:
            fn(*args)
            kill.broker_ok()
            return True
        except Exception as exc:  # noqa: BLE001 - counted by the kill switch, then we carry on
            log.error("broker error: %r", exc)
            kill.broker_failed()
            return False

    def reconcile() -> None:
        """Refresh the broker's position; warn if our books drifted (e.g. a missed fill event).

        A drift of a few hundredths of a lot is expected: Alpaca takes the fee in BTC on buys.
        """
        try:
            held = broker.get_position()
            kill.broker_ok()
        except Exception as exc:  # noqa: BLE001
            log.error("reconcile failed: %r", exc)
            kill.broker_failed()
            return
        with lock:
            state["held"] = held
            if abs(held - pnl.inventory) > cfg.order_qty / 2:
                log.warning("POSITION DRIFT: broker %.6f vs tracked %.6f BTC", held, pnl.inventory)

    last_mid = quoted_at = last_inventory = None
    mid = None
    try:
        if not dry_run:
            broker.cancel_all()  # start from a clean book
            start_pos = broker.get_position()
            if start_pos > 0:
                log.warning("Existing position %.6f BTC: tracked from the first mid as its cost", start_pos)
        else:
            start_pos = 0.0
        if fill_listener_factory is not None:
            listener = fill_listener_factory(f"mm-{store.run_id}-", on_fill)

        # Wait for the first quote (counts against the stale-data limit).
        deadline = clock() + cfg.max_data_age_s
        while market.mid() is None and clock() < deadline:
            sleep(0.1)
        if start_pos > 0 and market.mid() is not None:
            pnl.inventory, pnl.avg_cost = start_pos, market.mid()
        state["held"] = start_pos

        while steps == 0 or state["step"] < steps:
            state["step"] += 1
            step, now = state["step"], clock()
            kill.update_data(market.is_stale(cfg.max_data_age_s))
            if kill.tripped:
                break
            mid = market.mid()
            mids.append(mid)
            sigma = current_sigma(cfg, mids, cfg.loop_interval_s)
            if not dry_run and step % cfg.reconcile_every == 0:
                reconcile()
            with lock:
                store.log_tick(step, mid, sigma)
                inventory = pnl.inventory
                d = decide_quotes(cfg, mid, inventory, sigma, floor)
                ask_size = sell_qty(cfg.order_qty, state["held"], cfg.qty_increment, cfg.min_order_qty)
                if ask_size == 0.0:
                    d = replace(d, ask=None)
                if should_requote(last_mid, mid, quoted_at, now, cfg.requote_threshold_usd,
                                  cfg.quote_max_age_s) or inventory != last_inventory:
                    store.log_quote(step, mid, d.reservation, d.bid, d.ask, inventory, sigma)
                    if broker_call(qm.requote, step, d.bid, d.ask, cfg.order_qty, ask_size):
                        last_mid, quoted_at, last_inventory = mid, now, inventory
                total = pnl.total(mid)
                kill.update_equity(total)
                store.log_equity(step, mid, pnl.inventory, pnl.avg_cost, pnl.realized, pnl.fees,
                                 pnl.unrealized(mid), total, f"killed: {kill.reason}" if kill.tripped else "ok")
                store.commit()
            if kill.tripped:
                break
            sleep(cfg.loop_interval_s)
    except KeyboardInterrupt:
        log.info("Ctrl+C: shutting down")
    finally:
        if kill.tripped:
            log.warning("KILL SWITCH: %s", kill.reason)
        with lock:
            try:
                qm.cancel_all(state["step"])  # never leave quotes on the book
                log.info("All open orders cancelled")
            except Exception:
                log.exception("cancel_all failed on shutdown: check the Alpaca dashboard for open orders")
            if mid is not None:
                status = f"killed: {kill.reason}" if kill.tripped else "stopped"
                store.log_equity(state["step"], mid, pnl.inventory, pnl.avg_cost, pnl.realized, pnl.fees,
                                 pnl.unrealized(mid), pnl.total(mid), status)
        if listener is not None:
            listener.stop()
        store.close()
    return store.run_id


def _raise_keyboard_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def _paper_main(cfg: Config, dry_run: bool, steps: int) -> int:
    from config import load_alpaca_keys
    from fills import FillListener
    from market_data import MarketData

    key, secret = load_alpaca_keys()
    market = MarketData(cfg.symbol)
    market.start(key, secret)
    broker = None if dry_run else Broker.from_keys(key, secret, cfg.symbol)

    def listener_factory(prefix, on_fill):
        listener = FillListener(cfg.symbol, prefix, on_fill)
        listener.start(key, secret)
        return listener

    # Treat SIGTERM like Ctrl+C so `kill <pid>` also cancels orders before exit.
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        run_paper(cfg, market=market, broker=broker, dry_run=dry_run, steps=steps,
                  fill_listener_factory=None if dry_run else listener_factory)
    finally:
        market.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Avellaneda-Stoikov market maker (paper only)")
    parser.add_argument("--mode", choices=["sim", "paper"], default="sim")
    parser.add_argument("--dry-run", action="store_true", help="paper mode: log orders, send nothing")
    parser.add_argument("--steps", type=int, default=5000, help="loop iterations (0 = run until stopped, paper only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--db", default=Config.db_path)
    parser.add_argument("--fee-rate", type=float, default=None,
                        help="sim only: override the fee rate (e.g. 0.0015 for Alpaca tier 1)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = replace(Config(), db_path=args.db)
    if args.fee_rate is not None:
        cfg = replace(cfg, sim_fee_rate=args.fee_rate)
    if args.mode == "sim":
        if args.steps <= 0:
            parser.error("--steps must be > 0 in sim mode")
        run_sim(cfg, args.steps, args.seed)
        print(f"Done. Next: python metrics.py --db {args.db}")
        return 0
    try:
        return _paper_main(cfg, args.dry_run, args.steps)
    except RuntimeError as exc:   # missing keys or non-paper endpoint
        log.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

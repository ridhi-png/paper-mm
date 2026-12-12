"""Performance metrics for the market maker. Pure functions, no I/O.

Sign conventions
----------------
* markout > 0 means the fill made money against the later mid; markout < 0 is adverse selection.
* max_drawdown is reported as a positive number (size of the worst peak-to-trough fall).
"""
from __future__ import annotations

import argparse
import math
import sqlite3
import statistics
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np


class Fill(NamedTuple):
    step: int      # index of the tick at which the fill happened
    side: str      # "buy" or "sell" (our side)
    price: float
    qty: float


def fill_rate(n_fills: int, n_quotes: int) -> float:
    """Fraction of posted quotes that were filled. 0.0 when nothing was posted."""
    if n_fills < 0 or n_quotes < 0:
        raise ValueError("counts must be non-negative")
    if n_fills > n_quotes:
        raise ValueError("cannot have more fills than quotes")
    return n_fills / n_quotes if n_quotes else 0.0


def markout(fills: Sequence[Fill], mids: Mapping[int, float] | Sequence[float], horizon: int) -> float:
    """Quantity-weighted average markout per unit, in price units.

    For each fill at step t:
        buy:  mid[t + horizon] - price
        sell: price - mid[t + horizon]
    Fills whose step + horizon is past the end of the data are skipped.
    Returns NaN if no fill can be evaluated.
    """
    if horizon < 0:
        raise ValueError("horizon must be >= 0")
    total, weight = 0.0, 0.0
    for f in fills:
        later = f.step + horizon
        if isinstance(mids, Mapping):
            if later not in mids:
                continue
            future_mid = mids[later]
        else:
            if later >= len(mids):
                continue
            future_mid = mids[later]
        if f.side == "buy":
            pnl_per_unit = future_mid - f.price
        elif f.side == "sell":
            pnl_per_unit = f.price - future_mid
        else:
            raise ValueError(f"bad side {f.side!r}")
        total += pnl_per_unit * f.qty
        weight += f.qty
    return total / weight if weight else math.nan


def max_drawdown(equity: Sequence[float]) -> float:
    """Largest peak-to-trough decline of an equity curve, as a positive number."""
    peak = -math.inf
    worst = 0.0
    for x in equity:
        peak = max(peak, x)
        worst = max(worst, peak - x)
    return worst


def sharpe(returns: Sequence[float], periods_per_year: float) -> float:
    """Annualized Sharpe ratio (risk-free rate = 0) of per-period returns or PnL changes.

    sharpe = mean / stdev * sqrt(periods_per_year), with the sample stdev (ddof=1).
    Returns NaN when it is undefined (fewer than 2 points or zero variance).
    """
    if not periods_per_year > 0:
        raise ValueError("periods_per_year must be > 0")
    r = np.asarray(returns, dtype=float)
    if r.size < 2:
        return math.nan
    sd = r.std(ddof=1)
    if sd == 0:
        return math.nan
    return float(r.mean() / sd * math.sqrt(periods_per_year))


def regime_split(returns: Sequence[float], vol: Sequence[float], n_bins: int = 3) -> list[dict]:
    """Split returns into equal-count volatility regimes (low -> high) and summarize each.

    Observations are ranked by vol and cut into n_bins groups of (near) equal size, so ties
    and skewed vol distributions never produce empty bins.
    Each dict has: bin, n, vol_min, vol_max, mean, total.
    """
    r = np.asarray(returns, dtype=float)
    v = np.asarray(vol, dtype=float)
    if r.shape != v.shape:
        raise ValueError("returns and vol must have the same length")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if r.size < n_bins:
        raise ValueError("need at least n_bins observations")
    order = np.argsort(v, kind="stable")
    out = []
    for i, idx in enumerate(np.array_split(order, n_bins)):
        out.append(
            {
                "bin": i,
                "n": int(idx.size),
                "vol_min": float(v[idx].min()),
                "vol_max": float(v[idx].max()),
                "mean": float(r[idx].mean()),
                "total": float(r[idx].sum()),
            }
        )
    return out


# ---------------------------------------------------------------------------
# CLI report: the only part of this module that does I/O.
# ---------------------------------------------------------------------------
def _fmt(x: float, spec: str = ".4f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def report(db_path: str, run_id: str | None = None, horizons: Sequence[int] = (1, 10, 60)) -> str:
    from store import latest_run_id, read_table  # local import keeps the pure functions dependency-free

    from config import SECONDS_PER_YEAR

    con = sqlite3.connect(db_path)
    run_id = run_id or latest_run_id(con)
    if run_id is None:
        return "No runs in database."
    mode = con.execute("SELECT mode FROM runs WHERE run_id = ?", (run_id,)).fetchone()[0]
    ticks = read_table(con, "ticks", run_id)
    quotes = read_table(con, "quotes", run_id)
    fills_rows = read_table(con, "fills", run_id)
    equity = read_table(con, "equity", run_id)
    con.close()
    if not equity:
        return f"Run {run_id}: no equity rows yet."

    mids = {r["step"]: r["mid"] for r in ticks}
    fills = [Fill(r["step"], r["side"], r["price"], r["qty"]) for r in fills_rows]
    n_posted = sum((q["bid"] is not None) + (q["ask"] is not None) for q in quotes)
    curve = [r["total"] for r in equity]
    pnl_changes = [b - a for a, b in zip(curve, curve[1:])]
    ts = [r["ts"] for r in equity]
    dts = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    periods_per_year = SECONDS_PER_YEAR / statistics.median(dts) if dts else float("nan")
    last = equity[-1]
    inv = [abs(r["inventory"]) for r in equity]
    sigma_by_step = {q["step"]: q["sigma"] for q in quotes}

    lines = [
        f"Run {run_id} ({mode}), {len(equity)} steps, status: {last['status']}",
        f"Quotes posted (sides):   {n_posted}",
        f"Fills:                   {len(fills)}  (buys {sum(f.side == 'buy' for f in fills)}, "
        f"sells {sum(f.side == 'sell' for f in fills)})",
        f"Fill rate:               {fill_rate(len(fills), n_posted):.2%}",
    ]
    for h in horizons:
        lines.append(f"Markout @{h:>3} steps:     {_fmt(markout(fills, mids, h))} USD/BTC")
    lines += [
        f"Gross realized PnL:      {last['realized']:.4f} USD",
        f"Fees paid:               {last['fees']:.4f} USD",
        f"Unrealized PnL:          {last['unrealized']:.4f} USD",
        f"Total PnL (net):         {last['total']:.4f} USD",
        f"Max drawdown:            {max_drawdown(curve):.4f} USD",
        f"Sharpe (annualized):     {_fmt(sharpe(pnl_changes, periods_per_year) if dts else math.nan, '.2f')}"
        f"   [periods/yr = {_fmt(periods_per_year, '.0f')}; short samples make this noisy]",
        f"Mean |inventory|:        {statistics.mean(inv):.4f} BTC",
        f"Max |inventory|:         {max(inv):.4f} BTC",
    ]
    vols = [sigma_by_step.get(r["step"], math.nan) for r in equity[1:]]
    pairs = [(p, v) for p, v in zip(pnl_changes, vols) if not math.isnan(v)]
    if len(pairs) >= 3:
        lines.append("PnL by volatility regime (sigma tercile, low -> high):")
        for b in regime_split([p for p, _ in pairs], [v for _, v in pairs], 3):
            lines.append(f"  bin {b['bin']}: n={b['n']:>5}  sigma {b['vol_min']:.2f}-{b['vol_max']:.2f}  "
                         f"total {b['total']:+.4f}  mean/step {b['mean']:+.6f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print a performance report for one bot run")
    parser.add_argument("--db", default="paper_mm.db")
    parser.add_argument("--run", default=None, help="run_id (default: latest)")
    args = parser.parse_args(argv)
    print(report(args.db, args.run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

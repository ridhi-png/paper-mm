"""Parameter estimation from data. Pure functions, no I/O.

estimate_sigma: rolling volatility of the mid, in the units the quoter needs.
fit_kappa:      fill-intensity decay from fill rates vs quote distance.
"""
from __future__ import annotations

import math
import argparse
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from config import SECONDS_PER_YEAR


def estimate_sigma(mids: Sequence[float], window: int, dt: float = 1.0, annualize: bool = False) -> float:
    """Volatility of the mid from the last `window` price changes.

    sigma = stdev(mid[i] - mid[i-1]) / sqrt(dt)            -> USD per sqrt(second)

    This is the *arithmetic* (USD) volatility that Avellaneda-Stoikov uses, because the
    model's mid is Brownian in price units. With annualize=True the result is scaled by
    sqrt(SECONDS_PER_YEAR) (crypto trades 24/7/365), giving USD per sqrt(year); divide by
    the price level to compare with a quoted percentage vol.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    if not dt > 0:
        raise ValueError("dt must be > 0")
    if len(mids) < window + 1:
        raise ValueError(f"need at least window + 1 = {window + 1} mids, got {len(mids)}")
    recent = np.asarray(mids[-(window + 1):], dtype=float)
    per_step = float(np.diff(recent).std(ddof=1))
    per_second = per_step / math.sqrt(dt)
    return per_second * math.sqrt(SECONDS_PER_YEAR) if annualize else per_second


@dataclass(frozen=True)
class KappaFit:
    kappa: float      # decay per USD of distance
    A: float          # intensity at zero distance (fills per unit of exposure)
    r_squared: float  # of the log-linear regression
    n_points: int     # distance buckets used (zero-count buckets are dropped)


def fit_kappa(fill_distances: Sequence[float], fill_counts: Sequence[float],
              exposure: Sequence[float] | None = None) -> KappaFit:
    """Fit lambda(delta) = A * exp(-kappa * delta) by least squares on log(lambda).

        rate_i = fill_counts_i / exposure_i         (exposure defaults to 1: counts are rates)
        log(rate_i) = log(A) - kappa * delta_i     -> ordinary least squares in (delta, log rate)

    Buckets with zero fills are dropped because log(0) is undefined; this biases the fit
    at large distances, so use buckets with enough exposure to see fills.
    """
    d = np.asarray(fill_distances, dtype=float)
    c = np.asarray(fill_counts, dtype=float)
    e = np.ones_like(c) if exposure is None else np.asarray(exposure, dtype=float)
    if not (d.shape == c.shape == e.shape):
        raise ValueError("inputs must have the same length")
    if np.any(c < 0) or np.any(e <= 0):
        raise ValueError("counts must be >= 0 and exposure > 0")
    keep = c > 0
    d, rate = d[keep], c[keep] / e[keep]
    if d.size < 2 or np.ptp(d) == 0:
        raise ValueError("need at least two distinct distances with fills")
    y = np.log(rate)
    slope, intercept = np.polyfit(d, y, 1)
    resid = y - (intercept + slope * d)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else 1.0
    return KappaFit(kappa=float(-slope), A=float(math.exp(intercept)), r_squared=r2, n_points=int(d.size))


def intensity_by_distance(distances: Sequence[float], filled: Sequence[bool], dt: float,
                          bin_width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bucket quote observations by distance and estimate the fill intensity in each bucket.

    Each observation is one quote resting for dt seconds. In a bucket with fill fraction p,
    P(fill) = 1 - exp(-lambda * dt)  =>  lambda = -ln(1 - p) / dt.
    Returns (bucket centers, lambda estimates, observations per bucket); buckets with p == 1
    are dropped (lambda unbounded).
    """
    if not dt > 0 or not bin_width > 0:
        raise ValueError("dt and bin_width must be > 0")
    dist = np.asarray(distances, dtype=float)
    hit = np.asarray(filled, dtype=bool)
    idx = np.floor(dist / bin_width).astype(int)
    centers, lambdas, counts = [], [], []
    for b in np.unique(idx):
        m = idx == b
        p = hit[m].mean()
        if p >= 1.0:
            continue
        centers.append((b + 0.5) * bin_width)
        lambdas.append(-math.log(1.0 - p) / dt)
        counts.append(int(m.sum()))
    return np.array(centers), np.array(lambdas), np.array(counts)


def main(argv: list[str] | None = None) -> int:
    """Calibrate sigma and kappa from a logged run: python calibrate.py --db paper_mm.db"""
    from store import latest_run_id, read_table

    parser = argparse.ArgumentParser(description="Estimate sigma and kappa from a bot run")
    parser.add_argument("--db", default="paper_mm.db")
    parser.add_argument("--run", default=None)
    parser.add_argument("--bin-width", type=float, default=2.0, help="USD per distance bucket")
    parser.add_argument("--min-obs", type=int, default=50, help="drop buckets with fewer observations")
    args = parser.parse_args(argv)

    con = sqlite3.connect(args.db)
    run_id = args.run or latest_run_id(con)
    if run_id is None:
        print("No runs in database.")
        return 1
    ticks = read_table(con, "ticks", run_id)
    quotes = read_table(con, "quotes", run_id)
    fills = read_table(con, "fills", run_id)
    ts = [r["ts"] for r in ticks]
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
    mids = [r["mid"] for r in ticks]
    if len(mids) > 2:
        window = len(mids) - 1
        s = estimate_sigma(mids, window, dt)
        ann_pct = estimate_sigma(mids, window, dt, annualize=True) / float(np.mean(mids)) * 100
        print(f"Run {run_id}: sigma = {s:.3f} USD/sqrt(s) over {window} changes "
              f"(~{ann_pct:.1f}% annualized at the average price)")

    # One observation per posted side per step (sim: every quote rests exactly one step).
    filled = {(f["step"], f["side"]) for f in fills}
    dist, hit = [], []
    for q in quotes:
        if q["bid"] is not None:
            dist.append(q["mid"] - q["bid"]); hit.append((q["step"], "buy") in filled)
        if q["ask"] is not None:
            dist.append(q["ask"] - q["mid"]); hit.append((q["step"], "sell") in filled)
    centers, lambdas, n = intensity_by_distance(dist, hit, dt, args.bin_width)
    keep = n >= args.min_obs
    if keep.sum() < 2:
        print("Not enough distance buckets to fit kappa (need 2 with enough observations).")
        return 1
    fit = fit_kappa(centers[keep], lambdas[keep])
    print(f"kappa = {fit.kappa:.4f} per USD, A = {fit.A:.4f} per s, R^2 = {fit.r_squared:.3f}, "
          f"buckets = {fit.n_points}, observations = {int(n[keep].sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

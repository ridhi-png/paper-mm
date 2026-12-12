import math

import numpy as np
import pytest

from calibrate import estimate_sigma
from config import SECONDS_PER_YEAR


def test_sigma_hand_computed():
    # diffs: +1, -1, +1, -1 -> mean 0, sample var = 4/3 -> sd = 1.1547
    mids = [100, 101, 100, 101, 100]
    assert estimate_sigma(mids, window=4) == pytest.approx(math.sqrt(4 / 3))


def test_sigma_uses_only_last_window():
    mids = [0, 1000, 100, 101, 100, 101, 100]   # the huge jump is outside the window
    assert estimate_sigma(mids, window=4) == pytest.approx(math.sqrt(4 / 3))


def test_sigma_scales_with_dt():
    mids = [100, 101, 100, 101, 100]
    # same price path observed every 4 seconds -> per-second vol is half
    assert estimate_sigma(mids, 4, dt=4.0) == pytest.approx(estimate_sigma(mids, 4) / 2)


def test_sigma_annualization_is_sqrt_seconds_per_year():
    mids = [100, 101, 100, 101, 100]
    assert estimate_sigma(mids, 4, annualize=True) == pytest.approx(
        estimate_sigma(mids, 4) * math.sqrt(SECONDS_PER_YEAR)
    )


def test_sigma_recovers_simulated_vol():
    rng = np.random.default_rng(0)
    true_sigma, dt = 8.0, 2.0
    mids = 90_000 + np.cumsum(true_sigma * math.sqrt(dt) * rng.standard_normal(20_001))
    assert estimate_sigma(list(mids), 20_000, dt=dt) == pytest.approx(true_sigma, rel=0.02)


def test_sigma_needs_enough_data():
    with pytest.raises(ValueError):
        estimate_sigma([1, 2, 3], window=5)


# ---- fit_kappa ---------------------------------------------------------------
from calibrate import fit_kappa, intensity_by_distance  # noqa: E402
from simulator import MarketSimulator  # noqa: E402


def test_fit_kappa_exact_data():
    d = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    rate = 2.0 * np.exp(-0.3 * d)
    fit = fit_kappa(d, rate)
    assert fit.kappa == pytest.approx(0.3)
    assert fit.A == pytest.approx(2.0)
    assert fit.r_squared == pytest.approx(1.0)
    assert fit.n_points == 5


def test_fit_kappa_with_exposure_and_poisson_noise():
    rng = np.random.default_rng(1)
    d = np.linspace(0, 20, 21)
    exposure = np.full_like(d, 5_000.0)              # seconds quoted at each distance
    counts = rng.poisson(0.5 * np.exp(-0.15 * d) * exposure)
    fit = fit_kappa(d, counts, exposure)
    assert fit.kappa == pytest.approx(0.15, rel=0.05)
    assert fit.A == pytest.approx(0.5, rel=0.1)
    assert fit.r_squared > 0.98


def test_fit_kappa_drops_zero_counts():
    fit = fit_kappa([0.0, 1.0, 2.0, 50.0], [10.0, 10 * math.exp(-1), 10 * math.exp(-2), 0.0])
    assert fit.n_points == 3 and fit.kappa == pytest.approx(1.0)


@pytest.mark.parametrize("d, c", [([1.0], [1.0]), ([1.0, 1.0], [2.0, 3.0]), ([1.0, 2.0], [1.0, -1.0])])
def test_fit_kappa_rejects_bad_input(d, c):
    with pytest.raises(ValueError):
        fit_kappa(d, c)


def test_recovers_simulator_kappa_from_quote_observations():
    # Quotes at random distances, filled with the simulator's own probability (no trade-through).
    sim = MarketSimulator(100.0, 0.0, 1.0, arrival_a=0.5, arrival_k=0.1, seed=0)
    rng = np.random.default_rng(2)
    dist = rng.uniform(0, 30, 200_000)
    filled = rng.random(dist.size) < np.array([sim.fill_probability(x) for x in dist])
    centers, lambdas, n = intensity_by_distance(dist, filled, dt=1.0, bin_width=2.0)
    fit = fit_kappa(centers, lambdas)
    assert fit.kappa == pytest.approx(0.1, rel=0.05)
    assert fit.A == pytest.approx(0.5, rel=0.1)


def test_intensity_inverts_fill_probability():
    # p = 1 - exp(-lambda dt): 3 fills out of 4 with dt = 2 -> lambda = ln(4) / 2
    c, lam, n = intensity_by_distance([1.0] * 4, [True, True, True, False], dt=2.0, bin_width=5.0)
    assert lam[0] == pytest.approx(math.log(4) / 2) and n[0] == 4 and c[0] == pytest.approx(2.5)

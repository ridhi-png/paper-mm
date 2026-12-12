import math

import pytest

from simulator import MarketSimulator


def make(seed=1, sigma=8.0):
    return MarketSimulator(90_000.0, sigma, 1.0, arrival_a=0.5, arrival_k=0.1, seed=seed)


def test_same_seed_same_path():
    a, b = make(7), make(7)
    assert [a.step() for _ in range(50)] == [b.step() for _ in range(50)]


def test_zero_sigma_mid_is_constant():
    s = make(sigma=0.0)
    assert s.step() == 90_000.0


def test_fill_probability_formula_and_monotonic():
    s = make()
    # distance 0: 1 - exp(-0.5) = 0.3935
    assert s.fill_probability(0.0) == pytest.approx(1 - math.exp(-0.5))
    assert s.fill_probability(10.0) == pytest.approx(1 - math.exp(-0.5 * math.exp(-1.0)))
    assert s.fill_probability(5.0) > s.fill_probability(50.0)


def test_trade_through_always_fills():
    s = make()
    for _ in range(100):
        bid_hit, ask_hit = s.match(99_990.0, 100_010.0, mid_before=100_000.0, mid_after=99_980.0)
        assert bid_hit  # mid fell through our bid: always filled


def test_unposted_side_never_fills():
    s = make()
    for _ in range(200):
        assert s.match(None, None, 100.0, 50.0) == (False, False)


def test_empirical_fill_rate_matches_probability():
    s = make(seed=3)
    n, hits = 20_000, 0
    for _ in range(n):
        hit, _ = s.match(99_990.0, None, 100_000.0, 100_000.0)  # 10 away, never crossed
        hits += hit
    assert hits / n == pytest.approx(s.fill_probability(10.0), abs=0.01)

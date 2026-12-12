import math

import pytest

from quoter import optimal_spread, quotes, reservation_price, round_to_tick

# Common parameters: mid 100, sigma 2, gamma 0.1, k 1.5, tau 1
MID, SIGMA, GAMMA, K, TAU = 100.0, 2.0, 0.1, 1.5, 1.0


def test_zero_inventory_is_centered_on_mid():
    bid, ask = quotes(MID, 0.0, GAMMA, SIGMA, TAU, K)
    assert (bid + ask) / 2 == pytest.approx(MID)
    assert bid < MID < ask


def test_long_inventory_shifts_both_quotes_down():
    b0, a0 = quotes(MID, 0.0, GAMMA, SIGMA, TAU, K)
    b1, a1 = quotes(MID, 2.0, GAMMA, SIGMA, TAU, K)
    assert b1 < b0 and a1 < a0
    # Shift = q * gamma * sigma^2 * tau = 2 * 0.1 * 4 * 1 = 0.8
    assert b0 - b1 == pytest.approx(0.8)
    assert a0 - a1 == pytest.approx(0.8)


def test_short_inventory_shifts_quotes_up():
    b0, _ = quotes(MID, 0.0, GAMMA, SIGMA, TAU, K)
    b1, _ = quotes(MID, -2.0, GAMMA, SIGMA, TAU, K)
    assert b1 > b0


def test_inventory_does_not_change_spread():
    b0, a0 = quotes(MID, 0.0, GAMMA, SIGMA, TAU, K)
    b1, a1 = quotes(MID, 3.0, GAMMA, SIGMA, TAU, K)
    assert a1 - b1 == pytest.approx(a0 - b0)


def test_higher_volatility_widens_spread():
    b0, a0 = quotes(MID, 0.0, GAMMA, 1.0, TAU, K)
    b1, a1 = quotes(MID, 0.0, GAMMA, 3.0, TAU, K)
    assert (a1 - b1) > (a0 - b0)


def test_spread_matches_closed_form():
    # 0.1 * 2^2 * 1 + (2 / 0.1) * ln(1 + 0.1 / 1.5) = 0.4 + 20 * ln(1.0666...) = 1.690770...
    expected = 0.1 * 4 * 1 + 20 * math.log(1 + 0.1 / 1.5)
    assert optimal_spread(GAMMA, SIGMA, TAU, K) == pytest.approx(expected)
    assert expected == pytest.approx(1.690770, rel=1e-6)
    bid, ask = quotes(MID, 0.0, GAMMA, SIGMA, TAU, K)
    assert ask - bid == pytest.approx(expected)


def test_reservation_price_closed_form():
    # 100 - 1.5 * 0.1 * 4 * 1 = 99.4
    assert reservation_price(MID, 1.5, GAMMA, SIGMA, TAU) == pytest.approx(99.4)


def test_zero_sigma_leaves_only_intensity_term():
    expected = (2 / GAMMA) * math.log(1 + GAMMA / K)
    assert optimal_spread(GAMMA, 0.0, TAU, K) == pytest.approx(expected)


@pytest.mark.parametrize(
    "gamma, sigma, tau, k",
    [
        (0.0, SIGMA, TAU, K),           # gamma = 0
        (-0.1, SIGMA, TAU, K),          # gamma < 0
        (GAMMA, SIGMA, TAU, 0.0),       # k = 0
        (GAMMA, SIGMA, TAU, -1.0),      # k < 0
        (GAMMA, -0.1, TAU, K),          # sigma < 0
        (GAMMA, SIGMA, -1.0, K),        # tau < 0
        (GAMMA, float("nan"), TAU, K),  # NaN sigma
    ],
)
def test_invalid_inputs_raise(gamma, sigma, tau, k):
    with pytest.raises(ValueError):
        quotes(MID, 0.0, gamma, sigma, tau, k)


# ---- round_to_tick ---------------------------------------------------------
def test_round_to_tick_moves_away_from_mid():
    assert round_to_tick(99.6, 100.4, 1.0) == (99.0, 101.0)


def test_round_to_tick_keeps_exact_ticks():
    assert round_to_tick(99.0, 101.0, 1.0) == (99.0, 101.0)
    # float noise just above/below an exact tick must not cost a whole tick
    assert round_to_tick(99.0 + 1e-12, 101.0 - 1e-12, 1.0) == (99.0, 101.0)


def test_round_to_tick_fractional_tick():
    bid, ask = round_to_tick(100.123, 100.127, 0.01)
    assert bid == pytest.approx(100.12) and ask == pytest.approx(100.13)


def test_round_to_tick_never_crosses():
    bid, ask = round_to_tick(100.0, 100.0, 1.0)
    assert ask - bid == pytest.approx(1.0)


def test_round_to_tick_rejects_bad_tick():
    with pytest.raises(ValueError):
        round_to_tick(99.0, 101.0, 0.0)

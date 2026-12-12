import math

import pytest

from metrics import Fill, fill_rate, markout, max_drawdown, regime_split, sharpe


# ---- fill_rate -------------------------------------------------------------
def test_fill_rate_basic():
    assert fill_rate(3, 12) == pytest.approx(0.25)


def test_fill_rate_no_quotes_is_zero():
    assert fill_rate(0, 0) == 0.0


def test_fill_rate_rejects_impossible_counts():
    with pytest.raises(ValueError):
        fill_rate(5, 4)


# ---- markout ---------------------------------------------------------------
def test_markout_buy_then_price_falls_is_negative():
    # Bought at 100, mid 10 steps later is 99: 99 - 100 = -1 (adverse)
    fills = [Fill(1, "buy", 100.0, 1.0)]
    assert markout(fills, {1: 100.0, 11: 99.0}, 10) == pytest.approx(-1.0)


def test_markout_sell_then_price_falls_is_positive():
    # Sold at 100, mid later 97: 100 - 97 = +3 (favorable)
    fills = [Fill(0, "sell", 100.0, 1.0)]
    assert markout(fills, [100.0, 98.0, 97.0], 2) == pytest.approx(3.0)


def test_markout_sell_then_price_rises_is_negative():
    fills = [Fill(0, "sell", 100.0, 1.0)]
    assert markout(fills, [100.0, 104.0], 1) == pytest.approx(-4.0)


def test_markout_includes_spread_capture_at_horizon_zero():
    # Buy at 99.5 when mid is 100: captured half-spread of +0.5
    fills = [Fill(0, "buy", 99.5, 1.0)]
    assert markout(fills, [100.0], 0) == pytest.approx(0.5)


def test_markout_is_quantity_weighted_and_skips_out_of_range():
    mids = [100.0, 101.0, 102.0]
    fills = [
        Fill(0, "buy", 100.0, 3.0),   # 101 - 100 = +1, weight 3
        Fill(1, "sell", 101.0, 1.0),  # 101 - 102 = -1, weight 1
        Fill(2, "buy", 102.0, 5.0),   # step 3 does not exist: skipped
    ]
    # (3*1 + 1*(-1)) / 4 = 0.5
    assert markout(fills, mids, 1) == pytest.approx(0.5)


def test_markout_nan_when_nothing_evaluable():
    assert math.isnan(markout([], [100.0], 1))


# ---- max_drawdown ----------------------------------------------------------
def test_max_drawdown_peak_to_trough():
    # Peaks 5 then 8; worst fall is 8 -> 2 = 6
    assert max_drawdown([0, 5, 3, 8, 2, 4]) == pytest.approx(6.0)


def test_max_drawdown_monotonic_up_is_zero():
    assert max_drawdown([1, 2, 3]) == 0.0


def test_max_drawdown_from_start():
    assert max_drawdown([10, 7, 9]) == pytest.approx(3.0)


# ---- sharpe ----------------------------------------------------------------
def test_sharpe_hand_computed():
    # returns 1, 2, 3: mean 2, sample sd 1 -> 2 * sqrt(4) = 4
    assert sharpe([1.0, 2.0, 3.0], periods_per_year=4) == pytest.approx(4.0)


def test_sharpe_negative_mean_is_negative():
    assert sharpe([-1.0, -2.0, -3.0], 1) == pytest.approx(-2.0)


def test_sharpe_scales_with_sqrt_periods():
    r = [0.1, -0.05, 0.2, 0.0]
    assert sharpe(r, 400) == pytest.approx(sharpe(r, 100) * 2)


def test_sharpe_undefined_is_nan():
    assert math.isnan(sharpe([1.0, 1.0, 1.0], 252))
    assert math.isnan(sharpe([1.0], 252))


def test_sharpe_rejects_bad_periods():
    with pytest.raises(ValueError):
        sharpe([1.0, 2.0], 0)


# ---- regime_split ----------------------------------------------------------
def test_regime_split_orders_by_vol():
    vol = [0.3, 0.1, 0.2, 0.6, 0.5, 0.4]
    ret = [3.0, 1.0, 2.0, 6.0, 5.0, 4.0]
    bins = regime_split(ret, vol, n_bins=3)
    # Lowest vol pair {0.1, 0.2} -> returns {1, 2}; middle {0.3, 0.4} -> {3, 4}; high -> {5, 6}
    assert [b["n"] for b in bins] == [2, 2, 2]
    assert [b["mean"] for b in bins] == pytest.approx([1.5, 3.5, 5.5])
    assert [b["total"] for b in bins] == pytest.approx([3.0, 7.0, 11.0])
    assert bins[0]["vol_max"] <= bins[1]["vol_min"] <= bins[2]["vol_min"]


def test_regime_split_uneven_counts_cover_everything():
    bins = regime_split(list(range(7)), [float(i) for i in range(7)], n_bins=3)
    assert sum(b["n"] for b in bins) == 7


def test_regime_split_validates_inputs():
    with pytest.raises(ValueError):
        regime_split([1.0, 2.0], [1.0], 1)
    with pytest.raises(ValueError):
        regime_split([1.0], [1.0], 3)

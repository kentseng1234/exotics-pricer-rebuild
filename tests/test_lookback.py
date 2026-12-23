import numpy as np
import pytest

from pricers.bs import bs_put
from pricers.lookback import lookback_put_closed_form, lookback_put_mc

S0, R, Q, SIGMA, T = 100.0, 0.05, 0.0, 0.25, 1.0


def test_base_case():
    assert lookback_put_closed_form(S0, R, Q, SIGMA, T) == pytest.approx(18.72, abs=0.005)


def test_worth_more_than_the_at_the_money_put():
    # The payoff M - S_T is never below max(S0 - S_T, 0), since M >= S0 and M >= S_T.
    assert lookback_put_closed_form(S0, R, Q, SIGMA, T) > bs_put(S0, S0, R, Q, SIGMA, T)


def test_goes_to_zero_as_vol_vanishes():
    # With r > q and no vol the stock rises steadily, so the max is the final price.
    assert lookback_put_closed_form(S0, R, Q, 1e-4, T) == pytest.approx(0.0, abs=1e-4)


def test_goes_to_zero_as_expiry_shrinks():
    assert lookback_put_closed_form(S0, R, Q, SIGMA, 1e-8) == pytest.approx(0.0, abs=0.01)


def test_smooth_through_r_equals_q():
    below = lookback_put_closed_form(S0, R, R - 1e-4, SIGMA, T)
    at = lookback_put_closed_form(S0, R, R, SIGMA, T)
    above = lookback_put_closed_form(S0, R, R + 1e-4, SIGMA, T)
    assert np.isfinite(at)
    assert min(below, above) < at < max(below, above)


def test_higher_running_max_is_worth_more():
    prices = [lookback_put_closed_form(S0, R, Q, SIGMA, T, s_max=m) for m in (100, 110, 130)]
    assert prices[0] < prices[1] < prices[2]


def test_very_high_running_max_is_a_forward():
    # If M is far above the stock it will almost surely stay the max: payoff M - S_T,
    # worth M e^{-rT} - S0 e^{-qT}.
    m = 1000.0
    expected = m * np.exp(-R * T) - S0 * np.exp(-Q * T)
    assert lookback_put_closed_form(S0, R, Q, SIGMA, T, s_max=m) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("bad", [{"S0": 0.0}, {"sigma": 0.0}, {"T": -1.0}, {"s_max": 90.0}])
def test_rejects_bad_inputs(bad):
    args = {"S0": S0, "r": R, "q": Q, "sigma": SIGMA, "T": T} | bad
    with pytest.raises(ValueError):
        lookback_put_closed_form(**args)


def test_one_fixing_is_the_at_the_money_put():
    # max(S0, S_T) - S_T = max(S0 - S_T, 0)
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings=1, n_paths=200_000, seed=11)
    assert abs(price - bs_put(S0, S0, R, Q, SIGMA, T)) < 2 * se


def test_price_rises_with_the_number_of_fixings():
    prices = [lookback_put_mc(S0, R, Q, SIGMA, T, n, 50_000, seed=11)[0] for n in (1, 2, 4, 12, 52)]
    assert all(a < b for a, b in zip(prices, prices[1:]))


def test_monthly_fixings():
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings=12, n_paths=200_000, seed=11)
    assert abs(price - 14.29) < 3 * se


def test_daily_fixings_sit_below_the_continuous_formula():
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings=252, n_paths=100_000, seed=11)
    closed = lookback_put_closed_form(S0, R, Q, SIGMA, T)
    assert abs(price - 17.67) < 3 * se
    assert price + 3 * se < closed
    assert 1 - price / closed == pytest.approx(0.056, abs=0.003)


@pytest.mark.parametrize("n_fixings", [1, 12, 52])
def test_bridge_recovers_the_continuous_formula_at_any_grid_size(n_fixings):
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings, 200_000, seed=11, bridge=True)
    assert abs(price - lookback_put_closed_form(S0, R, Q, SIGMA, T)) < 2 * se


@pytest.mark.parametrize("n_fixings", [1, 12, 52])
def test_without_the_bridge_the_formula_is_never_reached(n_fixings):
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings, 200_000, seed=11)
    assert price + 2 * se < lookback_put_closed_form(S0, R, Q, SIGMA, T)


def test_bridge_max_is_never_below_the_grid_max():
    # Same seed, same grid: the bridge can only add peaks between fixings.
    plain, _ = lookback_put_mc(S0, R, Q, SIGMA, T, 12, 20_000, seed=5)
    bridged, _ = lookback_put_mc(S0, R, Q, SIGMA, T, 12, 20_000, seed=5, bridge=True)
    assert bridged > plain

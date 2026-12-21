import numpy as np
import pytest

from pricers.bs import bs_call, bs_put
from pricers.tree import crr_vanilla

S0, K, R, Q, SIGMA, T = 100.0, 100.0, 0.05, 0.0, 0.25, 1.0
BS_PUT = bs_put(S0, K, R, Q, SIGMA, T)


def test_european_put_within_two_cents_at_500_steps():
    assert crr_vanilla(S0, K, R, Q, SIGMA, T, 500) == pytest.approx(BS_PUT, abs=0.02)


def test_european_call_within_two_cents_at_500_steps():
    tree = crr_vanilla(S0, K, R, Q, SIGMA, T, 500, kind="call")
    assert tree == pytest.approx(bs_call(S0, K, R, Q, SIGMA, T), abs=0.02)


def test_put_error_shrinks_as_steps_grow():
    errors = [abs(crr_vanilla(S0, K, R, Q, SIGMA, T, n) - BS_PUT) for n in (50, 200, 800)]
    assert errors[0] > errors[1] > errors[2]


def test_one_step_tree_by_hand():
    # One step: u = e^0.25, d = 1/u, the put only pays in the down state.
    u = np.exp(0.25)
    d = 1 / u
    p = (np.exp(0.05) - d) / (u - d)
    expected = np.exp(-0.05) * (1 - p) * (K - S0 * d)
    assert crr_vanilla(S0, K, R, Q, SIGMA, T, 1) == pytest.approx(expected, abs=1e-12)


def test_american_put_worth_more_than_european():
    european = crr_vanilla(S0, K, R, Q, SIGMA, T, 500)
    american = crr_vanilla(S0, K, R, Q, SIGMA, T, 500, american=True)
    assert american > european + 0.1


def test_american_call_without_dividends_never_exercised_early():
    european = crr_vanilla(S0, K, R, 0.0, SIGMA, T, 500, kind="call")
    american = crr_vanilla(S0, K, R, 0.0, SIGMA, T, 500, kind="call", american=True)
    assert american == pytest.approx(european, abs=1e-12)


def test_american_call_with_dividends_can_be_worth_more():
    european = crr_vanilla(S0, K, R, 0.08, SIGMA, T, 500, kind="call")
    american = crr_vanilla(S0, K, R, 0.08, SIGMA, T, 500, kind="call", american=True)
    assert american > european


def test_rejects_probability_outside_zero_one():
    # Drift per step (0.5) beats the up-move (0.01), so p > 1.
    with pytest.raises(ValueError):
        crr_vanilla(S0, K, 0.5, 0.0, 0.01, T, 1)


def test_rejects_unknown_kind():
    with pytest.raises(ValueError):
        crr_vanilla(S0, K, R, Q, SIGMA, T, 10, kind="straddle")

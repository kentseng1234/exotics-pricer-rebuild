import numpy as np
import pytest

from pricers.bs import bs_call, bs_delta, bs_gamma, bs_put, bs_rho, bs_theta, bs_vega

# Math 4560 base case
S0, K, R, Q, SIGMA, T = 100.0, 100.0, 0.05, 0.0, 0.25, 1.0


def test_call_base_case():
    assert bs_call(S0, K, R, Q, SIGMA, T) == pytest.approx(12.34, abs=0.005)


def test_put_base_case():
    assert bs_put(S0, K, R, Q, SIGMA, T) == pytest.approx(7.46, abs=0.005)


def test_put_call_parity():
    lhs = bs_call(S0, K, R, Q, SIGMA, T) - bs_put(S0, K, R, Q, SIGMA, T)
    rhs = S0 - K * np.exp(-R * T)
    assert lhs == pytest.approx(rhs, abs=1e-10)
    assert rhs == pytest.approx(4.88, abs=0.005)


@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_call_tends_to_intrinsic_as_expiry_shrinks(strike):
    # At the money the time value only dies like sqrt(T): about S sigma sqrt(T / 2 pi),
    # which is 1e-4 at T = 1e-10. Hence the looser tolerance.
    assert bs_call(S0, strike, R, Q, SIGMA, 1e-10) == pytest.approx(max(S0 - strike, 0.0), abs=1e-3)


@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_call_tends_to_discounted_intrinsic_as_vol_shrinks(strike):
    expected = max(S0 - strike * np.exp(-R * T), 0.0)
    assert bs_call(S0, strike, R, Q, 1e-10, T) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "bad",
    [
        {"S": 0.0},
        {"K": -100.0},
        {"sigma": 0.0},
        {"T": -1.0},
    ],
)
def test_rejects_non_positive_inputs(bad):
    args = {"S": S0, "K": K, "r": R, "q": Q, "sigma": SIGMA, "T": T} | bad
    with pytest.raises(ValueError):
        bs_call(**args)
    with pytest.raises(ValueError):
        bs_put(**args)


def test_prices_a_strike_array_in_one_call():
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    calls = bs_call(S0, strikes, R, Q, SIGMA, T)
    puts = bs_put(S0, strikes, R, Q, SIGMA, T)
    assert calls.shape == strikes.shape
    for k, c, p in zip(strikes, calls, puts):
        assert c == pytest.approx(bs_call(S0, k, R, Q, SIGMA, T), abs=1e-12)
        assert p == pytest.approx(bs_put(S0, k, R, Q, SIGMA, T), abs=1e-12)
    # Calls fall and puts rise as the strike goes up.
    assert np.all(np.diff(calls) < 0)
    assert np.all(np.diff(puts) > 0)


@pytest.mark.parametrize("kind, pricer", [("call", bs_call), ("put", bs_put)])
def test_delta_matches_a_finite_difference(kind, pricer):
    h = 1e-4
    bumped = (pricer(S0 + h, K, R, Q, SIGMA, T) - pricer(S0 - h, K, R, Q, SIGMA, T)) / (2 * h)
    assert bs_delta(S0, K, R, Q, SIGMA, T, kind) == pytest.approx(bumped, abs=1e-7)


def test_call_delta_minus_put_delta_is_the_dividend_discount():
    q = 0.02
    gap = bs_delta(S0, K, R, q, SIGMA, T, "call") - bs_delta(S0, K, R, q, SIGMA, T, "put")
    assert gap == pytest.approx(np.exp(-q * T), abs=1e-12)


@pytest.mark.parametrize("pricer", [bs_call, bs_put])
def test_vega_matches_a_finite_difference(pricer):
    h = 1e-5
    bumped = (pricer(S0, K, R, Q, SIGMA + h, T) - pricer(S0, K, R, Q, SIGMA - h, T)) / (2 * h)
    assert bs_vega(S0, K, R, Q, SIGMA, T) == pytest.approx(bumped, abs=1e-6)


def test_vega_is_largest_near_the_money():
    strikes = np.array([60.0, 80.0, 100.0, 120.0, 140.0])
    vegas = bs_vega(S0, strikes, R, Q, SIGMA, T)
    assert np.argmax(vegas) == 2


@pytest.mark.parametrize("kind", ["call", "put"])
def test_gamma_matches_a_finite_difference_of_delta(kind):
    h = 1e-4
    bumped = (bs_delta(S0 + h, K, R, Q, SIGMA, T, kind) - bs_delta(S0 - h, K, R, Q, SIGMA, T, kind)) / (2 * h)
    assert bs_gamma(S0, K, R, Q, SIGMA, T) == pytest.approx(bumped, abs=1e-8)


def test_gamma_and_vega_are_linked():
    # Both come from phi(d1): vega = gamma * S^2 * sigma * T.
    gamma = bs_gamma(S0, K, R, Q, SIGMA, T)
    assert bs_vega(S0, K, R, Q, SIGMA, T) == pytest.approx(gamma * S0**2 * SIGMA * T, rel=1e-12)


@pytest.mark.parametrize("kind, pricer", [("call", bs_call), ("put", bs_put)])
def test_theta_matches_a_finite_difference(kind, pricer):
    h = 1e-5
    q = 0.02
    bumped = -(pricer(S0, K, R, q, SIGMA, T + h) - pricer(S0, K, R, q, SIGMA, T - h)) / (2 * h)
    assert bs_theta(S0, K, R, q, SIGMA, T, kind) == pytest.approx(bumped, abs=1e-6)


@pytest.mark.parametrize("kind, pricer", [("call", bs_call), ("put", bs_put)])
def test_greeks_satisfy_the_black_scholes_equation(kind, pricer):
    # theta + (r - q) S delta + 1/2 sigma^2 S^2 gamma = r V
    q = 0.02
    lhs = (
        bs_theta(S0, K, R, q, SIGMA, T, kind)
        + (R - q) * S0 * bs_delta(S0, K, R, q, SIGMA, T, kind)
        + 0.5 * SIGMA**2 * S0**2 * bs_gamma(S0, K, R, q, SIGMA, T)
    )
    assert lhs == pytest.approx(R * pricer(S0, K, R, q, SIGMA, T), abs=1e-10)


@pytest.mark.parametrize("kind, pricer", [("call", bs_call), ("put", bs_put)])
def test_rho_matches_a_finite_difference(kind, pricer):
    h = 1e-6
    bumped = (pricer(S0, K, R + h, Q, SIGMA, T) - pricer(S0, K, R - h, Q, SIGMA, T)) / (2 * h)
    assert bs_rho(S0, K, R, Q, SIGMA, T, kind) == pytest.approx(bumped, abs=1e-5)


def test_call_rho_minus_put_rho_comes_from_parity():
    # call - put = S e^{-qT} - K e^{-rT}, and the derivative in r is K T e^{-rT}.
    gap = bs_rho(S0, K, R, Q, SIGMA, T, "call") - bs_rho(S0, K, R, Q, SIGMA, T, "put")
    assert gap == pytest.approx(K * T * np.exp(-R * T), abs=1e-10)

import numpy as np
import pytest

from pricers.bs import bs_call, bs_put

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

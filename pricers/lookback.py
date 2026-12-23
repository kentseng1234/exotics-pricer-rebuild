"""Floating-strike lookback put: closed form under Black-Scholes, continuous monitoring."""

import numpy as np
from scipy.stats import norm

from pricers.mc import mc_estimate, simulate_gbm

# How far q is moved away from r when they are (almost) equal, to avoid dividing by zero.
_RATE_NUDGE = 1e-6


def lookback_put_closed_form(S0, r, q, sigma, T, s_max=None):
    """Goldman-Sosin-Gatto price of a floating-strike lookback put (Hull, exotic options chapter).

    The payoff at T is M - S_T, where M is the highest price over the option's life.
    s_max is the maximum observed so far; at inception it is S0 (the default).

        b1 = [ln(M/S0) + (-r + q + sigma^2/2) T] / (sigma sqrt T)
        b2 = b1 - sigma sqrt T
        b3 = [ln(M/S0) + (r - q - sigma^2/2) T] / (sigma sqrt T)
        Y2 = 2 (r - q - sigma^2/2) ln(M/S0) / sigma^2
        a  = sigma^2 / (2 (r - q))

        price = M e^{-rT} [N(b1) - a e^{Y2} N(-b3)] + S0 e^{-qT} a N(-b2) - S0 e^{-qT} N(b2)

    The a = sigma^2 / (2 (r - q)) term blows up when r = q, so q is nudged slightly.
    """
    for name, value in (("S0", S0), ("sigma", sigma), ("T", T)):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    M = S0 if s_max is None else s_max
    if M < S0:
        raise ValueError(f"s_max ({M}) cannot be below the current price S0 ({S0})")
    if abs(r - q) < _RATE_NUDGE:
        q = r - _RATE_NUDGE

    vol_sqrt_t = sigma * np.sqrt(T)
    log_m = np.log(M / S0)
    b1 = (log_m + (-r + q + 0.5 * sigma**2) * T) / vol_sqrt_t
    b2 = b1 - vol_sqrt_t
    b3 = (log_m + (r - q - 0.5 * sigma**2) * T) / vol_sqrt_t
    y2 = 2.0 * (r - q - 0.5 * sigma**2) * log_m / sigma**2
    a = sigma**2 / (2.0 * (r - q))

    return (
        M * np.exp(-r * T) * (norm.cdf(b1) - a * np.exp(y2) * norm.cdf(-b3))
        + S0 * np.exp(-q * T) * a * norm.cdf(-b2)
        - S0 * np.exp(-q * T) * norm.cdf(b2)
    )


def lookback_put_mc(S0, r, q, sigma, T, n_fixings, n_paths, seed):
    """Monte Carlo price of a floating-strike lookback put with discrete monitoring.

    The maximum is taken over S0 and the n_fixings equally spaced dates T/n, 2T/n, ..., T.
    Payoff max(S) - S_T, discounted and averaged. Returns (price, standard error).

    With one fixing the max is max(S0, S_T), so the payoff is max(S0 - S_T, 0): an
    at-the-money European put. More fixings can only raise the max, and as the
    number of fixings grows the price climbs towards the continuous closed form.
    """
    log_paths = simulate_gbm(S0, r, q, sigma, T, n_fixings, n_paths, seed)
    payoff = np.exp(log_paths.max(axis=1)) - np.exp(log_paths[:, -1])
    return mc_estimate(payoff, discount=np.exp(-r * T))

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


def lookback_put_mc(S0, r, q, sigma, T, n_fixings, n_paths, seed, bridge=False):
    """Monte Carlo price of a floating-strike lookback put. Returns (price, standard error).

    bridge=False: discrete monitoring. The maximum is taken over S0 and the n_fixings
    equally spaced dates T/n, ..., T. With one fixing the max is max(S0, S_T), so the
    payoff is max(S0 - S_T, 0): an at-the-money European put. More fixings raise the max.

    bridge=True: continuous monitoring. Between consecutive grid log-prices a and b, a
    distance dt apart, the path is a Brownian bridge, and the maximum of a Brownian bridge
    has a known distribution. Sampling U uniform on (0, 1),

        segment max = (a + b + sqrt((b - a)^2 - 2 sigma^2 dt log U)) / 2

    is an exact draw of that maximum. Taking the largest segment max over the path gives
    the true running max, so the price matches the closed form at any grid size.
    """
    log_paths = simulate_gbm(S0, r, q, sigma, T, n_fixings, n_paths, seed)
    if bridge:
        a, b = log_paths[:, :-1], log_paths[:, 1:]
        dt = T / n_fixings
        # A separate stream for the uniforms, so the paths are the same with or without the bridge.
        u = np.random.default_rng([seed, 1]).random(a.shape)
        u = 1.0 - u  # in (0, 1], so log(u) is finite
        segment_max = 0.5 * (a + b + np.sqrt((b - a) ** 2 - 2.0 * sigma**2 * dt * np.log(u)))
        log_max = segment_max.max(axis=1)
    else:
        log_max = log_paths.max(axis=1)
    payoff = np.exp(log_max) - np.exp(log_paths[:, -1])
    return mc_estimate(payoff, discount=np.exp(-r * T))

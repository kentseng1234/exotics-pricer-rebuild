# Notes

## 2026-12-07

Step 1: repo set up. `pytest` with no tests exits with code 5 ("no tests ran"), not 0.

Step 2: Black-Scholes. Base case call 12.336, put 7.459, parity gap 4.877. Surprise: the T -> 0 limit converges fast away from the money but only like sqrt(T) at the money (time value is about S sigma sqrt(T/2pi)), so an ATM test with T = 1e-10 still shows 1e-4 of value.

## 2026-12-20

Black-Scholes Greeks (`bs_delta`, `bs_gamma`, `bs_vega`, `bs_theta`), base case:

| Greek | Call | Put | Meaning |
|---|---|---|---|
| Delta | 0.627 | -0.373 | price change per $1 move in the stock |
| Gamma | 0.0151 | 0.0151 | change in delta per $1 move |
| Vega | 37.8 | 37.8 | per unit of sigma, so about 0.38 per vol point |
| Theta | -7.25 | -2.49 | per year, so about -0.020 and -0.007 per day |

Gamma and vega are the same for calls and puts because put-call parity says call minus put is linear in S and doesn't depend on sigma. The check I like most: plugging theta, delta and gamma into the Black-Scholes equation, theta + (r - q) S delta + 1/2 sigma^2 S^2 gamma = r V, holds to 1e-10. A delta-hedged option earns exactly the risk-free rate, and the four functions agree with each other.

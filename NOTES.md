# Notes

## 2026-12-07

Step 1: repo set up. `pytest` with no tests exits with code 5 ("no tests ran"), not 0.

Step 2: Black-Scholes. Base case call 12.336, put 7.459, parity gap 4.877. Surprise: the T -> 0 limit converges fast away from the money but only like sqrt(T) at the money (time value is about S sigma sqrt(T/2pi)), so an ATM test with T = 1e-10 still shows 1e-4 of value.

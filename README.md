# Exotics pricer

[![tests](https://github.com/kentseng1234/exotics-pricer-rebuild/actions/workflows/tests.yml/badge.svg)](https://github.com/kentseng1234/exotics-pricer-rebuild/actions/workflows/tests.yml)

A pricing engine, written in Python from a blank folder, for three exotic equity options: a floating-strike lookback put, a ratchet put, and an autocallable note. Each is priced with up to three methods (Black-Scholes, a CRR binomial tree extended with a running-maximum state, and Monte Carlo), and each pricer is pinned by tests to a known answer. The thread running through the project: a vanilla option's value depends only on where the stock ends, so Black-Scholes is a formula; once the payoff depends on the path, the formula goes away, the tree needs extra state, and eventually only simulation works.

## Running the tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

`pytest.ini` puts the repo root on the import path, so the tests can `import pricers` without needing `python -m pytest`.

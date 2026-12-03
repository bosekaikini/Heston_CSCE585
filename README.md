# Heston neural surrogate: fast option prices, implied vols and Greeks

A neural network that replaces the semi-analytic Heston stochastic-volatility pricer. Given a contract
(log-moneyness `k`, maturity `T`) and Heston parameters `(v0, kappa, theta, xi, rho)` it returns the implied
volatility in microseconds, prices come from a closed-form Black-Scholes layer, and delta, gamma and
vega (w.r.t. initial variance) come from automatic differentiation. It is tested against three baselines and
a pre-registered acceptance gate, and the whole pipeline is deterministic.

The question is whether a network can reproduce the Heston model's implied vols, prices and Greeks across its
parameter range, faster than the exact pricer. Ground truth is the exact Heston pricer itself. Importantly, we do not need to use real option prices in this testing for the findings to be accurate. We are measuring the accuracy differential based off mock option chains parametrized from real ETF closes. This does not attempt to be a better model than the Heston.

This problem targets supervised learning with clean labels and involves a trivial-baseline comparisonn. Evaluation and training also takes minutes, not hours. This is excellent for iteration. The RQs are the following: accuracy (H1) and
Greek variance vs Monte Carlo (H2).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_experiment.py --profile smoke       # ~1 min, checks the pipeline (accuracy not representative)
python scripts/run_experiment.py --profile standard    # ~8 min on 2 CPU cores: the headline result + gate
python scripts/make_report.py results/standard/results.json   # REPORT.md + figures
pytest -q                                              # unit tests (~15 s)
python scripts/verify_reproducibility.py               # two from-scratch smoke runs must match bit for bit
```

Optional live data (needs internet; run during US market hours; not part of the reported results):

```bash
python scripts/fetch_market.py --prices                # ETF adjusted closes -> data/market/adjusted_close.csv
python scripts/fetch_market.py --chain SPY             # option-chain snapshot (spot, T-bill rate, 8 expiries)
python scripts/calibrate_market.py data/market/SPY_<stamp>_chain.csv --model results/standard/surrogate_seed0.pt
```

`data/market/adjusted_close.csv` (20 ETFs, 2021-10 to 2026-10) is included; it is used to estimate realistic
Heston parameter ranges (`etf_params.py`) and for the real-parameter test.

## Learnings

* **Input (7 features, scaled to [-1,1])**: z = k / sqrt(vbar T) (standardised moneyness), sqrt(v0), sqrt(theta), log kappa, xi, rho, log T.
* **Output**: implied vol sigma. Price = BS(sigma) so price errors are controlled by vol errors here.
* **Forward normalisation**: c = e^{rT} C / F depends only on (k, T, params), so r, q and S are not network inputs.
* **Domain** (`domain.py`): sqrt(v0), sqrt(theta) in [0.05, 0.5]; kappa in [0.3, 20]; xi in [0.1, 1.5]; rho in [-0.95, 0.30]; T in [0.03, 2]; |z| <= 2.5; Feller ratio xi^2/(2 kappa theta) <= 10. Chosen so around 90% of parameters estimated from real ETF returns fall inside.
* **Labels**: Fourier integral with the numerically stable  and so-called little Heston trap characteristic function, OTM options, composite Gauss-Legendre quadrature to u = 6000, implied-vol inversion and scrambled Sobol sampling. Contracts with price < 1e-7 of the forward are excluded (below any tradable quote).
* **Network / training** (`model.py`, `train.py`): 4x256 SiLU MLP, AdamW, warm-up + cosine LR, batch 1024, 60 epochs, MSE on standardised vol, best-validation checkpoint; 200k training labels.

## Baselines (`baselines.py`)

1. **Flat average-variance Black-Scholes** - classical analytic approximation, no smile.
2. **Gradient-boosted trees** on exactly the same data and features, no difference.
3. **QE Monte Carlo**, common random numbers for bump Greeks + martingale control variate - for the greeks.
4. **Exact quadrature** (full and a fast 112-node variant) - for speed and as the calibration reference.

## Pre-registered acceptance gate (in `acceptance.py`)

Ten criteria (A1-A10) were written before the final test numbers were examined. The hyper-parameters were tuned on the validation split only. `results/<profile>/results.json` holds every number and `REPORT.md` is generated from it.

## Notes

* **Live option data is an optional extra, not part of the reported results.** `market.py` and `calibrate_market.py` were tested only on a mock option chain created from yfinance ETF data. Real option data is difficult to come by.
* **Gamma is the weakest Greek** (dominated by short-dated near-ATM contracts). Delta and vega are good; gamma needs a Sobolev (derivative-matching) loss if we want to rely on it.
* Speed numbers are 2-core CPU timings. The comparison is against the same-accuracy numpy quadrature. With GPU or clous usage this gap would widen.
* This does not change any innate Heston pricing issues, it is essentially a fast calculator.

## Layout

```
src/heston_nn/  heston.py (exact pricer) domain.py (box, sampling, labels) model.py train.py baselines.py
                evaluate.py acceptance.py pipeline.py report.py calibrate.py market.py etf_params.py profiles.py
scripts/        run_experiment.py make_report.py fetch_market.py calibrate_market.py verify_reproducibility.py
tests/          pytest suite     data/market/adjusted_close.csv     results/  (generated)
```

## Reproducibility

Seeds fixed everywhere: `torch.use_deterministic_algorithms(True)`; labels are fingerprinted (SHA-256) and the
trained weights hashed. On the same machine/library versions two independent runs give identical hashes
(`verify_reproducibility.py`); across different hardware or BLAS builds may be minute differences in accuracy due to floating point multiplication, storage or rounding presets.

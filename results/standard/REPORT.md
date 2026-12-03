# Heston neural surrogate - results (standard profile)

Gate: **PASSED** (10/10 criteria). Total run time 7.8 min on 2 CPU threads (torch 2.15.0+cu132, numpy 2.5.3).

## Acceptance gate (pre-registered thresholds)

| ID | Criterion | Result | Threshold | Pass |
|---|---|---|---|---|
| A1 | Implied-vol RMSE on in-domain test <= 0.15 vol pts (median over seeds) | 0.07406 | <= 0.15 | yes |
| A2 | 99th-percentile implied-vol error <= 0.60 vol pts | 0.2385 | <= 0.6 | yes |
| A3 | Surrogate RMSE <= 0.25 x flat-vol baseline RMSE | 0.01789 | <= 0.25 | yes |
| A4 | Surrogate/GBM RMSE ratio: upper end of paired-bootstrap 95% CI < 0.5 | 0.1235 | < 0.5 | yes |
| A5 | Delta relative RMSE vs exact <= 2% | 0.005482 | <= 0.02 | yes |
| A6 | Monte Carlo (QE, CRN bumps) needs >= 100x the surrogate's wall-clock per contract to match its delta and vega error | 959.9 | >= 100.0 | yes |
| A7 | Surrogate >= 20x faster than the exact quadrature pricer (same CPU) | 54.01 | >= 20.0 | yes |
| A8 | Surface calibration: surrogate surface error <= 0.5 vol pts and >= 3x faster than exact | 1 | == 1.0 | yes |
| A9 | Real-ETF-parameter test RMSE <= 0.30 vol pts | 0.03718 | <= 0.3 | yes |
| A10 | Seed-to-seed std of RMSE <= 25% of its mean | 0.03644 | <= 0.25 | yes |

## Accuracy on 20,000 unseen in-domain contracts (exact Heston labels)

| Model | IV RMSE (vp) | IV MAE | IV p99 | IV max | median price rel. err | price RMSE (bp of forward) |
|---|---|---|---|---|---|---|
| Neural surrogate | 0.071 | 0.047 | 0.238 | 1.722 | 0.37% | 1.05 |
| Gradient boosting (same data) | 0.604 | 0.459 | 1.750 | 4.747 | 4.24% | 9.87 |
| Flat average-variance BS | 3.971 | 2.577 | 13.901 | 25.309 | 18.47% | 49.36 |

Surrogate/GBM RMSE ratio 0.118 (paired-bootstrap 95% CI 0.113-0.124); surrogate/flat ratio 0.0179. 1 vol pt = 0.01 absolute implied vol.

Seeds: seed 0: 0.0764 vp, seed 1: 0.0741 vp, seed 2: 0.0710 vp (CV 3.6%). The reported model is the seed with best *validation* error; the gate uses the median over seeds.

![regimes](figures/error_by_regime.png)

## Greeks (exact reference: central differences of the exact pricer)

Relative RMSE over 300 random contracts (surrogate) and the first 60 of them (Monte Carlo):

| | price | delta | gamma | vega (dV/dv0) |
|---|---|---|---|---|
| Surrogate, all points | 0.08% | 0.55% | 14.27% | 5.57% |
| Surrogate, MC subset | 0.06% | 0.74% | 1.52% | 4.69% |
| Monte Carlo 100,000 paths | 0.10% | 0.17% | 1.84% | 10.66% |

Monte Carlo costs 0.76 s per contract; the surrogate 42 microseconds. To match the surrogate's delta error MC needs about 960x its wall-clock. The surrogate is deterministic, so it has zero run-to-run variance; MC delta varies by 0.22% (relative std over 6 seeds), gamma 2.4%, vega 1.2%.

**Weak spot:** gamma. The surrogate's gamma error is dominated by a few short-maturity near-the-money contracts where the true gamma is very large; over all contracts it is 14%. Do not use it as a gamma engine without a Sobolev-loss retrain.

![greeks](figures/greeks.png)

## Speed (same machine, CPU only)

- Surrogate implied vols: 493,090/s; with price + delta + gamma + vega by autograd: 22,144/s.
- Exact quadrature (this repo, full accuracy): 9,129/s -> surrogate 54x faster.
- Exact quadrature, fast mode (0.028 vp error): 35,589/s -> surrogate 14x faster.

## Calibration (synthetic chains, known truth, 0.25 vp noise)

Median surface error vs the noise-free truth: surrogate 0.079 vp, exact pricer 0.066 vp. Median calibration time: surrogate 0.15s, exact 0.53s (4.2x). (8 chains; identical optimiser, starts and bounds.) The speed-up is modest because the exact reference already uses the fast quadrature.

## Robustness

- Real-ETF parameters (60 estimates; 92% of raw estimates fall inside the training box, the rest are clipped to it): surrogate RMSE 0.037 vp (GBM 0.443, flat 0.834). Realistic parameters sit in the easier part of the box, so this is better than the uniform-box number; it is a sanity check, not a market test.
- Out of domain (box widened 1.3x, 6,425 contracts outside the training box): surrogate 0.467 vp vs GBM 2.253 vp. Accuracy degrades outside the training box, as expected - the surrogate must not be used there.
- No-arbitrage: negative butterfly density at 0.00% of 2000 contracts; calendar-spread violations 0.00% of 2984 pairs. These are diagnostics, not constraints imposed in training.

## Reproducibility

Dataset fingerprints (SHA-256 of the labels): train=7ccc53276737, val=e095fb1675d7, test=421a5a67ffb4. Weights hashes: seed 0=21b2f9a505e515b9, seed 1=9fa64fdf32bacb39, seed 2=bd544e6e9a6432b8.

![training](figures/training_curves.png)

#!/usr/bin/env python
"""Calibrate Heston to a saved option-chain snapshot with the surrogate AND the exact pricer.

  python scripts/calibrate_market.py data/market/SPY_<stamp>_chain.csv --model results/standard/surrogate_seed0.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heston_nn import calibrate, heston, market  # noqa: E402
from heston_nn.train import load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("chain_csv")
ap.add_argument("--model", required=True)
a = ap.parse_args()

chain, meta = market.load_snapshot(a.chain_csv)
surf = market.surface_from_chain(chain, meta["spot"], meta["rate"], meta["asof_utc"])
print(f"{meta['ticker']} spot={meta['spot']:.2f} r={meta['rate']:.4f}: {len(surf)} clean OTM quotes, "
      f"{surf['expiry'].nunique()} expiries")
k, T, iv = surf["k"].to_numpy(), surf["T"].to_numpy(), surf["iv"].to_numpy()
model = load_checkpoint(a.model)
for name, res in (("surrogate", calibrate.fit_surrogate(model, k, T, iv)), ("exact", calibrate.fit_exact(k, T, iv, fast=True))):
    v0, ka, th, xi, rho = res.params
    chk = heston.heston_implied_vol(k, T, v0, ka, th, xi, rho)
    print(f"{name:9s} v0={v0:.4f} kappa={ka:.2f} theta={th:.4f} xi={xi:.3f} rho={rho:.3f} | "
          f"fit RMSE (exact repricing) {100*np.sqrt(np.nanmean((chk-iv)**2)):.3f} vp | {res.seconds:.2f}s")

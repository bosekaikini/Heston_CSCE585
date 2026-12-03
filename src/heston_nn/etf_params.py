"""Empirically-motivated Heston parameter sets from real ETF price history (yfinance data).

Purpose: check that the surrogate's training box covers *real-world* volatility regimes, and test the
surrogate on parameter sets that come from actual markets rather than from the training sampler.

Method (deliberately simple moment matching on non-overlapping blocks; these are PHYSICAL-measure
estimates, so xi and kappa are typically lower than option-implied (risk-neutral) values):
  * split daily log returns into non-overlapping blocks of ``block`` trading days (default 21);
  * nu_j = annualised realised variance in block j;  R_j = block log return;
  * theta = mean(nu);  v0 = nu of the last block;
  * kappa = -ln(phi)/dt, phi = AR(1) slope of nu_{j+1} on nu_j, dt = block/252 (clipped to [0.05, 20]);
  * xi    = std(AR(1) residual) / sqrt(mean(nu) * dt);
  * rho   = corr(R_j, nu_j - nu_{j-1}).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import domain as D


def estimate_one(prices: pd.Series, block: int = 21):
    r = np.log(prices.dropna()).diff().dropna().to_numpy()
    nb = len(r) // block
    if nb < 12:
        return None
    r = r[len(r) - nb * block:].reshape(nb, block)
    nu = 252.0 / block * (r ** 2).sum(axis=1)
    R = r.sum(axis=1)
    dt = block / 252.0
    x, y = nu[:-1], nu[1:]
    phi = np.cov(x, y)[0, 1] / max(x.var(ddof=1), 1e-12)
    phi = float(np.clip(phi, 1e-3, 0.999))
    kappa = -math.log(phi) / dt
    resid = y - (phi * x + (nu.mean() * (1 - phi)))
    xi = resid.std(ddof=1) / math.sqrt(max(nu.mean() * dt, 1e-12))
    dn = np.diff(nu)
    rho = float(np.corrcoef(R[1:], dn)[0, 1]) if len(dn) > 3 else -0.5
    return dict(v0=float(nu[-1]), kappa=float(np.clip(kappa, 0.05, 20.0)), theta=float(nu.mean()),
                xi=float(xi), rho=float(rho))


def estimate_all(csv_path: str | Path, windows_years=(1.5, 3.0, 5.0), block: int = 21) -> pd.DataFrame:
    px = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    rows = []
    for tkr in px.columns:
        for wy in windows_years:
            n = int(wy * 252) + 1
            est = estimate_one(px[tkr].iloc[-n:], block)
            if est is not None:
                rows.append(dict(ticker=tkr, window_years=wy, **est))
    return pd.DataFrame(rows)


def coverage_report(df: pd.DataFrame, box: D.Box = D.DEFAULT_BOX) -> pd.DataFrame:
    sv, st = np.sqrt(df["v0"]), np.sqrt(df["theta"])
    feller = D.feller_ratio(df["kappa"], df["theta"], df["xi"])
    out = df.copy()
    out["in_v0"] = (sv >= box.sqrt_v0[0]) & (sv <= box.sqrt_v0[1])
    out["in_theta"] = (st >= box.sqrt_theta[0]) & (st <= box.sqrt_theta[1])
    out["in_kappa"] = (df["kappa"] >= box.kappa[0]) & (df["kappa"] <= box.kappa[1])
    out["in_xi"] = (df["xi"] >= box.xi[0]) & (df["xi"] <= box.xi[1])
    out["in_rho"] = (df["rho"] >= box.rho[0]) & (df["rho"] <= box.rho[1])
    out["in_feller"] = feller <= box.feller_max
    out["inside_box"] = out[["in_v0", "in_theta", "in_kappa", "in_xi", "in_rho", "in_feller"]].all(axis=1)
    return out


def clipped_to_box(df: pd.DataFrame, box: D.Box = D.DEFAULT_BOX) -> pd.DataFrame:
    """Project the parameters into the box (used to build a *realistic test set* from real ETF data)."""
    o = df.copy()
    o["v0"] = np.clip(o["v0"], box.sqrt_v0[0] ** 2, box.sqrt_v0[1] ** 2)
    o["theta"] = np.clip(o["theta"], box.sqrt_theta[0] ** 2, box.sqrt_theta[1] ** 2)
    o["kappa"] = np.clip(o["kappa"], *box.kappa)
    o["xi"] = np.clip(o["xi"], *box.xi)
    o["rho"] = np.clip(o["rho"], *box.rho)
    cap = np.sqrt(box.feller_max * 2.0 * o["kappa"] * o["theta"])
    o["xi"] = np.minimum(o["xi"], cap)
    return o


def realistic_test_set(df: pd.DataFrame, n_per_set: int = 400, seed: int = 0, box: D.Box = D.DEFAULT_BOX) -> D.Dataset:
    """Dataset whose *parameters* come from real-ETF estimates; (z, T) sampled in the box."""
    from . import heston
    rng = np.random.default_rng(seed)
    p = clipped_to_box(df, box)
    reps = len(p)
    idx = np.repeat(np.arange(reps), n_per_set)
    T = np.exp(rng.uniform(math.log(box.T[0]), math.log(box.T[1]), len(idx)))
    z = rng.uniform(box.z[0], box.z[1], len(idx))
    v0, kappa, theta, xi, rho = (p[c].to_numpy()[idx] for c in ("v0", "kappa", "theta", "xi", "rho"))
    k = D.k_of_z(z, T, v0, theta)
    c, _ = heston.heston_otm_normalised(k, T, v0, kappa, theta, xi, rho)
    iv = heston.implied_vol_normalised(c, k, T)
    ok = np.isfinite(iv)
    return D.Dataset(k[ok], T[ok], v0[ok], kappa[ok], theta[ok], xi[ok], rho[ok], iv[ok], c[ok])

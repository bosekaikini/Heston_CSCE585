"""Heston calibration to an implied-vol surface: surrogate (autograd Jacobian) vs exact pricer.

Both calibrators solve the *same* bounded nonlinear least-squares problem
    min_p  sum_i ( sigma_model(k_i, T_i; p) - sigma_i )^2
with identical starting points, bounds and tolerances, so the comparison is purely about the pricer.
Parameters are p = (sqrt v0, log kappa, sqrt theta, xi, rho).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import least_squares

from . import domain as D
from . import heston
from .model import Surrogate

BOX = D.DEFAULT_BOX
LOWER = np.array([BOX.sqrt_v0[0], math.log(BOX.kappa[0]), BOX.sqrt_theta[0], BOX.xi[0], BOX.rho[0]])
UPPER = np.array([BOX.sqrt_v0[1], math.log(BOX.kappa[1]), BOX.sqrt_theta[1], BOX.xi[1], BOX.rho[1]])
STARTS = np.array([[0.20, math.log(2.0), 0.20, 0.50, -0.70],
                   [0.15, math.log(5.0), 0.25, 0.90, -0.50],
                   [0.30, math.log(1.0), 0.15, 0.30, -0.80],
                   [0.25, math.log(8.0), 0.30, 0.70, -0.30]])


def to_params(x):
    x = np.asarray(x, dtype=float)
    return x[0] ** 2, math.exp(x[1]), x[2] ** 2, x[3], x[4]          # v0, kappa, theta, xi, rho


def from_params(v0, kappa, theta, xi, rho):
    return np.array([math.sqrt(v0), math.log(kappa), math.sqrt(theta), xi, rho])


def _feller_penalty(x, strength=50.0):
    v0, kappa, theta, xi, rho = to_params(x)
    return strength * max(0.0, D.feller_ratio(kappa, theta, xi) - BOX.feller_max)


@dataclass
class CalibResult:
    x: np.ndarray
    cost: float
    rmse_vp: float
    seconds: float
    n_evals: int

    @property
    def params(self):
        return to_params(self.x)


def fit_exact(k, T, iv, starts=STARTS, fast=False) -> CalibResult:
    k, T, iv = (np.asarray(a, dtype=float) for a in (k, T, iv))

    def resid(x):
        v0, ka, th, xi, rho = to_params(x)
        model = heston.heston_implied_vol(k, T, v0, ka, th, xi, rho, fast=fast)
        r = np.where(np.isfinite(model), model - iv, 1.0)
        return np.append(r, _feller_penalty(x))

    return _run(resid, None, starts)


def fit_surrogate(model: Surrogate, k, T, iv, starts=STARTS) -> CalibResult:
    """Surrogate calibration; the Jacobian comes from autograd (one backward pass for all quotes)."""
    m = model.double().eval()
    kt, Tt = torch.tensor(k, dtype=torch.float64), torch.tensor(T, dtype=torch.float64)
    ivt = torch.tensor(iv, dtype=torch.float64)

    def eval_model(x, grad):
        xt = torch.tensor(x, dtype=torch.float64, requires_grad=grad)
        P = xt.unsqueeze(0).expand(len(kt), 5)
        if grad:
            P = P.clone().detach().requires_grad_(True)
        v0, ka, th = P[:, 0] ** 2, torch.exp(P[:, 1]), P[:, 2] ** 2
        out = m.implied_vol(kt, Tt, v0, ka, th, P[:, 3], P[:, 4])
        return out, P

    def resid(x):
        with torch.no_grad():
            out, _ = eval_model(x, False)
        return np.append((out - ivt).numpy(), _feller_penalty(x))

    def jac(x):
        out, P = eval_model(x, True)
        g = torch.autograd.grad(out.sum(), P)[0].numpy()          # row i depends only on its own copy of p
        J = np.vstack([g, np.zeros((1, 5))])
        eps = 1e-6                                                # Feller penalty gradient (finite difference)
        for j in range(5):
            xp = np.array(x, dtype=float)
            xp[j] += eps
            J[-1, j] = (_feller_penalty(xp) - _feller_penalty(x)) / eps
        return J

    return _run(resid, jac, starts)


def _run(resid, jac, starts) -> CalibResult:
    t0 = time.perf_counter()
    best, nev = None, 0
    for x0 in starts:
        sol = least_squares(resid, np.clip(x0, LOWER, UPPER), jac=jac if jac else "2-point",
                            bounds=(LOWER, UPPER), method="trf", x_scale="jac",
                            ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=150)
        nev += sol.nfev
        if best is None or sol.cost < best.cost:
            best = sol
    sec = time.perf_counter() - t0
    r = best.fun[:-1]
    return CalibResult(best.x, float(best.cost), 100.0 * float(np.sqrt(np.mean(r**2))), sec, nev)


# ----------------------------------------------------------------------------- synthetic chains
def synthetic_chain(params, rng, T_grid=(0.08, 0.17, 0.25, 0.5, 1.0, 1.5), n_strikes=13, z_span=2.0, noise_vp=0.25):
    """Heston chain with known truth + Gaussian IV noise.  ``params`` = (v0, kappa, theta, xi, rho)."""
    v0, kappa, theta, xi, rho = params
    Ts, zs = np.meshgrid(np.array(T_grid), np.linspace(-z_span, z_span, n_strikes))
    Ts, zs = Ts.ravel(), zs.ravel()
    k = D.k_of_z(zs, Ts, v0, theta)
    iv_true = heston.heston_implied_vol(k, Ts, v0, kappa, theta, xi, rho)
    ok = np.isfinite(iv_true)
    k, Ts, iv_true = k[ok], Ts[ok], iv_true[ok]
    return k, Ts, iv_true + rng.normal(0.0, noise_vp / 100.0, len(k)), iv_true


def surface_distance_vp(p1, p2, T_grid=(0.1, 0.25, 0.5, 1.0, 1.5), z_span=2.0, n=15) -> float:
    """RMS implied-vol difference (vol points) between two Heston parameter sets on a common (k,T) grid
    defined by the first set (so it is symmetric in spirit and independent of any quote noise)."""
    Ts, zs = np.meshgrid(np.array(T_grid), np.linspace(-z_span, z_span, n))
    Ts, zs = Ts.ravel(), zs.ravel()
    k = D.k_of_z(zs, Ts, p1[0], p1[2])
    a = heston.heston_implied_vol(k, Ts, *p1)
    b = heston.heston_implied_vol(k, Ts, *p2)
    m = np.isfinite(a) & np.isfinite(b)
    return 100.0 * float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))

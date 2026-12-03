"""Baselines the surrogate is judged against.

1. ``flat_avg_variance_iv``  - classical analytic approximation (no smile): Black-Scholes with the
   expected average variance E[(1/T) Int v dt] under Heston's mean reversion.
2. ``fit_gbm``               - gradient-boosted trees on exactly the same data (generic ML baseline).
3. ``HestonMC``              - Andersen (2008) QE Monte Carlo for prices and Greeks (common random numbers).
4. ``fast`` quadrature       - see heston.py (a speed-tuned exact pricer).
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import heston


# ---------------------------------------------------------------------------- 1. flat-vol analytic
def flat_avg_variance_iv(T, v0, kappa, theta):
    """sqrt( E[ (1/T) Int_0^T v_t dt ] ).  Exact first moment of integrated variance; ignores smile."""
    x = kappa * T
    w = np.where(x > 1e-8, (1 - np.exp(-x)) / np.maximum(x, 1e-300), 1.0 - 0.5 * x)
    return np.sqrt(w * v0 + (1 - w) * theta)


# ---------------------------------------------------------------------------- 2. gradient boosting
def fit_gbm(X_train, y_train, X_val=None, y_val=None, seed=0, max_iter=600):
    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.perf_counter()
    model = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.1, max_leaf_nodes=63,
                                          min_samples_leaf=20, early_stopping=False, random_state=seed)
    model.fit(X_train, y_train)
    return model, time.perf_counter() - t0


# ---------------------------------------------------------------------------- 3. Monte Carlo (QE)
class HestonMC:
    """Andersen QE scheme for the forward-normalised log price X_T = ln(S_T/F), E[exp(X_T)] = 1.

    Greeks by central bump-and-reprice with *common random numbers* (identical normals/uniforms for
    the up and down paths).  Spot bumps need no resimulation because X_T does not depend on S0.
    """

    PSI_C = 1.5

    def __init__(self, n_paths=100_000, n_steps=64, antithetic=True):
        self.n_paths, self.n_steps, self.antithetic = n_paths, n_steps, antithetic

    def simulate_X(self, T, v0, kappa, theta, xi, rho, seed):
        rng = np.random.default_rng(seed)
        n = self.n_paths // 2 if self.antithetic else self.n_paths
        dt = T / self.n_steps
        e = math.exp(-kappa * dt)
        g1 = g2 = 0.5
        K0 = -rho * kappa * theta / xi * dt
        K1 = g1 * dt * (kappa * rho / xi - 0.5) - rho / xi
        K2 = g2 * dt * (kappa * rho / xi - 0.5) + rho / xi
        K3, K4 = g1 * dt * (1 - rho**2), g2 * dt * (1 - rho**2)
        v = np.full(n, v0)
        X = np.zeros(n)
        if self.antithetic:
            v2, X2 = v.copy(), X.copy()
        for _ in range(self.n_steps):
            Zv, Zs, U = rng.standard_normal(n), rng.standard_normal(n), rng.random(n)
            sets = [(v, X, Zv, Zs, U)]
            if self.antithetic:
                sets.append((v2, X2, -Zv, -Zs, 1.0 - U))
            outs = []
            for (vv, XX, zv, zs, u) in sets:
                m = theta + (vv - theta) * e
                s2 = vv * xi**2 * e * (1 - e) / kappa + theta * xi**2 * (1 - e) ** 2 / (2 * kappa)
                psi = s2 / np.maximum(m * m, 1e-300)
                quad = psi <= self.PSI_C
                inv = 2.0 / np.maximum(psi, 1e-12)
                b2 = np.maximum(inv - 1.0 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1.0, 0.0)), 0.0)
                a = m / (1.0 + b2)
                v_quad = a * (np.sqrt(b2) + zv) ** 2
                p = (psi - 1.0) / (psi + 1.0)
                beta = (1.0 - p) / np.maximum(m, 1e-300)
                v_exp = np.where(u <= p, 0.0, np.log((1.0 - p) / np.maximum(1.0 - u, 1e-300)) / beta)
                vn = np.where(quad, v_quad, v_exp)
                Xn = XX + K0 + K1 * vv + K2 * vn + np.sqrt(np.maximum(K3 * vv + K4 * vn, 0.0)) * zs
                outs.append((vn, Xn))
            v, X = outs[0]
            if self.antithetic:
                v2, X2 = outs[1]
        return np.concatenate([X, X2]) if self.antithetic else X

    @staticmethod
    def _call(X, S, K, T, r, q):
        """Discounted call payoff with a control variate on the martingale E[exp(X)]=1 (removes QE drift bias)."""
        F = S * math.exp((r - q) * T)
        pay = np.maximum(F * np.exp(X) - K, 0.0)
        cv = F * np.exp(X) - F
        beta = np.cov(pay, cv)[0, 1] / max(cv.var(ddof=1), 1e-300)
        return math.exp(-r * T) * (pay - beta * cv)

    def price(self, S, K, T, r, q, v0, kappa, theta, xi, rho, seed=0):
        X = self.simulate_X(T, v0, kappa, theta, xi, rho, seed)
        d = self._call(X, S, K, T, r, q)
        return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))

    def greeks(self, S, K, T, r, q, v0, kappa, theta, xi, rho, seed=0, h=0.01):
        """Returns dict(price, delta, gamma, vega_v0) from one CRN simulation set."""
        X = self.simulate_X(T, v0, kappa, theta, xi, rho, seed)
        f = lambda s: float(self._call(X, s, K, T, r, q).mean())
        hs = h * S
        p0, pu, pd = f(S), f(S + hs), f(S - hs)
        hv = 0.05 * v0
        Xu = self.simulate_X(T, v0 + hv, kappa, theta, xi, rho, seed)
        Xd = self.simulate_X(T, v0 - hv, kappa, theta, xi, rho, seed)
        vu = float(self._call(Xu, S, K, T, r, q).mean())
        vd = float(self._call(Xd, S, K, T, r, q).mean())
        return {"price": p0, "delta": (pu - pd) / (2 * hs), "gamma": (pu - 2 * p0 + pd) / hs**2,
                "vega_v0": (vu - vd) / (2 * hv)}

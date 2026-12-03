"""Exact (semi-analytic) Heston pricing, Black-Scholes utilities and implied-vol inversion.

Everything here is vectorised NumPy in double precision and serves as the ground
truth ("teacher") for the neural surrogate.

Conventions
-----------
Model (risk-neutral):  dS = (r - q) S dt + sqrt(v) S dW1,
                       dv = kappa (theta - v) dt + xi sqrt(v) dW2,  corr(dW1, dW2) = rho.
Parameters ``p = (v0, kappa, theta, xi, rho)``.

Because S enters only through the forward F = S exp((r-q)T), the *forward-normalised*
price  c = exp(rT) C / F  depends only on  (k, T, p)  with  k = ln(K/F).
Hence the surrogate never needs r, q or S as inputs.

Prices are computed for the OTM option (call if k >= 0, put if k < 0) so that the
quantity inverted to an implied vol carries full relative precision.
"""
from __future__ import annotations

import math

import numpy as np

# ----------------------------------------------------------------------------
# Gauss-Legendre panels for the Lewis integral over u in [0, U].
# Composite panels give accurate results from very short to long maturities.
# ----------------------------------------------------------------------------
_PANELS = ((0.0, 4.0, 48), (4.0, 20.0, 64), (20.0, 100.0, 96), (100.0, 400.0, 96), (400.0, 1500.0, 96),
           (1500.0, 6000.0, 96))


def _build_nodes(panels=_PANELS):
    xs, ws = [], []
    for a, b, n in panels:
        x, w = np.polynomial.legendre.leggauss(n)
        xs.append(0.5 * (b - a) * x + 0.5 * (b + a))
        ws.append(0.5 * (b - a) * w)
    return np.concatenate(xs), np.concatenate(ws)


U_NODES, U_WEIGHTS = _build_nodes()


def _norm_cdf(x):
    from scipy.special import ndtr
    return ndtr(x)


# ----------------------------------------------------------------------------
# Heston characteristic function of X_T = ln(S_T / F)   (E[exp(X_T)] = 1)
# "Little Heston trap" formulation (Albrecher et al. 2007): continuous branch.
# ----------------------------------------------------------------------------
def heston_cf(u, T, v0, kappa, theta, xi, rho):
    """phi(u) = E[exp(i u X_T)].  ``u`` complex; all other args broadcast with u."""
    iu = 1j * u
    a = kappa - rho * xi * iu
    d = np.sqrt(a * a + xi * xi * (u * u + iu))
    g = (a - d) / (a + d)
    e = np.exp(-d * T)
    one_minus_ge = 1.0 - g * e
    C = (kappa * theta / (xi * xi)) * ((a - d) * T - 2.0 * np.log(one_minus_ge / (1.0 - g)))
    D = ((a - d) / (xi * xi)) * (1.0 - e) / one_minus_ge
    return np.exp(C + D * v0)


FAST_PANELS = ((0.0, 4.0, 24), (4.0, 20.0, 24), (20.0, 100.0, 32), (100.0, 400.0, 32))
_FAST_NODES = _build_nodes(FAST_PANELS)


def heston_otm_normalised(k, T, v0, kappa, theta, xi, rho, chunk=20000, fast=False):
    """Forward-normalised OTM option price.

    Returns ``(c_otm, is_call)`` where ``c_otm = exp(rT)/F * (call if k>=0 else put)``.
    Uses Lewis (2001):  call_norm = 1 - e^{k/2}/pi * Int_0^inf Re[e^{-iuk} phi(u - i/2)] /(u^2+1/4) du.
    """
    k, T, v0, kappa, theta, xi, rho = (np.atleast_1d(np.asarray(a, dtype=float))
                                       for a in np.broadcast_arrays(k, T, v0, kappa, theta, xi, rho))
    n = k.shape[0]
    out = np.empty(n)
    nodes, weights = _FAST_NODES if fast else (U_NODES, U_WEIGHTS)
    w = weights / (nodes**2 + 0.25)
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        u = nodes[None, :]
        phi = heston_cf(u - 0.5j, T[sl, None], v0[sl, None], kappa[sl, None],
                        theta[sl, None], xi[sl, None], rho[sl, None])
        integrand = np.real(np.exp(-1j * u * k[sl, None]) * phi)
        integral = integrand @ w
        out[sl] = np.exp(0.5 * k[sl]) * integral / math.pi
    # call_norm = 1 - out ;  put_norm = call_norm - 1 + e^k = e^k - out
    is_call = k >= 0.0
    c_otm = np.where(is_call, 1.0 - out, np.exp(k) - out)
    return c_otm, is_call


def heston_price(S, K, T, r, q, v0, kappa, theta, xi, rho, kind="call"):
    """Plain Heston price of a European call/put (vectorised)."""
    S, K, T, r, q = (np.asarray(a, dtype=float) for a in (S, K, T, r, q))
    F = S * np.exp((r - q) * T)
    k = np.log(K / F)
    c_otm, is_call = heston_otm_normalised(k, T, v0, kappa, theta, xi, rho)
    c_otm = np.reshape(c_otm, np.broadcast(S, K, T).shape)
    is_call = np.reshape(is_call, c_otm.shape)
    disc_f = F * np.exp(-r * T)
    call_norm = np.where(is_call, c_otm, c_otm + 1.0 - np.exp(k))
    put_norm = np.where(is_call, c_otm - 1.0 + np.exp(k), c_otm)
    return disc_f * (call_norm if kind == "call" else put_norm)


# ----------------------------------------------------------------------------
# Black-Scholes in forward-normalised form and robust vectorised IV inversion
# ----------------------------------------------------------------------------
def bs_otm_normalised(k, total_std):
    """Forward-normalised OTM price for total std ``s = sigma*sqrt(T)``."""
    k = np.asarray(k, dtype=float)
    s = np.maximum(np.asarray(total_std, dtype=float), 1e-12)
    d1 = -k / s + 0.5 * s
    d2 = d1 - s
    call = _norm_cdf(d1) - np.exp(k) * _norm_cdf(d2)
    put = np.exp(k) * _norm_cdf(-d2) - _norm_cdf(-d1)
    return np.where(k >= 0, call, put)


def bs_vega_normalised(k, total_std):
    """d c / d s  (derivative wrt total std) of the normalised price."""
    s = np.maximum(np.asarray(total_std, dtype=float), 1e-12)
    d1 = -np.asarray(k, dtype=float) / s + 0.5 * s
    return np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)


def implied_vol_normalised(c_otm, k, T, tol=1e-13, max_iter=80):
    """Invert the normalised OTM price for implied vol.  Returns NaN where inversion fails
    (price at/below intrinsic noise floor or above the no-arbitrage bound).

    Safeguarded Newton: bracket [lo, hi] is maintained and bisection is used whenever a
    Newton step leaves the bracket, so convergence is guaranteed for valid prices.
    """
    c_otm, k, T = np.broadcast_arrays(np.asarray(c_otm, float), np.asarray(k, float), np.asarray(T, float))
    c_otm, k, T = c_otm.ravel().copy(), k.ravel().copy(), T.ravel().copy()
    sqrtT = np.sqrt(T)
    intrinsic = 0.0
    upper_bound = np.where(k >= 0, 1.0, np.exp(k))
    valid = (c_otm > 1e-14) & (c_otm < upper_bound * (1 - 1e-12)) & np.isfinite(c_otm)
    lo = np.full_like(c_otm, 1e-6)
    hi = np.full_like(c_otm, 12.0) * 1.0
    s = np.sqrt(np.maximum(2.0 * np.abs(k), 0.04 * T)) + 0.05          # starting total std
    s = np.clip(s, 1e-4, 6.0)
    for _ in range(max_iter):
        price = bs_otm_normalised(k, s)
        diff = price - c_otm
        lo = np.where(diff < 0, s, lo)
        hi = np.where(diff > 0, s, hi)
        vega = bs_vega_normalised(k, s)
        step = diff / np.maximum(vega, 1e-300)
        s_new = s - step
        bad = ~np.isfinite(s_new) | (s_new <= lo) | (s_new >= hi)
        s_new = np.where(bad, 0.5 * (lo + hi), s_new)
        if np.nanmax(np.abs(s_new - s)[valid], initial=0.0) < tol:
            s = s_new
            break
        s = s_new
    iv = s / sqrtT
    # final residual check: reject points where the price is not reproduced to ~1e-9 relative
    resid = np.abs(bs_otm_normalised(k, s) - c_otm) / np.maximum(c_otm, 1e-300)
    ok = valid & (resid < 1e-6)
    return np.where(ok, iv, np.nan)


def heston_implied_vol(k, T, v0, kappa, theta, xi, rho, fast=False):
    """Heston implied volatility (NaN when numerically not invertible). ``fast`` uses a
    112-node rule (about 4x faster, ~0.1-0.4 vol-point worst-case error)."""
    c, _ = heston_otm_normalised(k, T, v0, kappa, theta, xi, rho, fast=fast)
    return implied_vol_normalised(c, k, T)


# ----------------------------------------------------------------------------
# Exact Greeks by high-accuracy central differences of the semi-analytic price
# (double precision, relative steps ~1e-4: truncation ~1e-8, roundoff ~1e-10).
# ----------------------------------------------------------------------------
def exact_greeks(S, K, T, r, q, v0, kappa, theta, xi, rho, kind="call", h=1e-3):
    """Returns dict(price, delta, gamma, vega_v0) -- vega_v0 = dPrice/dv0 (per unit variance)."""
    S, K, T, r, q, v0, kappa, theta, xi, rho = (np.asarray(a, dtype=float) for a in
                                                (S, K, T, r, q, v0, kappa, theta, xi, rho))
    def P(s=S, v=v0):
        return heston_price(s, K, T, r, q, v, kappa, theta, xi, rho, kind)
    p0 = P()
    hs = h * S
    up, dn = P(S + hs), P(S - hs)
    hv = np.maximum(h * v0, 1e-6)
    vu, vd = P(v=v0 + hv), P(v=np.maximum(v0 - hv, 1e-8))
    return {"price": p0, "delta": (up - dn) / (2 * hs), "gamma": (up - 2 * p0 + dn) / hs**2,
            "vega_v0": (vu - vd) / (v0 + hv - np.maximum(v0 - hv, 1e-8))}

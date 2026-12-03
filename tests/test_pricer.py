import numpy as np
from heston_nn import heston

P = dict(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)


def test_put_call_parity():
    S, K, T, r, q = 100.0, np.array([80.0, 100.0, 125.0]), 0.75, 0.03, 0.01
    c = heston.heston_price(S, K, T, r, q, kind="call", **P)
    p = heston.heston_price(S, K, T, r, q, kind="put", **P)
    assert np.allclose(c - p, S * np.exp(-q * T) - K * np.exp(-r * T), atol=1e-7)


def test_iv_roundtrip():
    k = np.linspace(-0.4, 0.4, 9)
    T = np.full(9, 0.5)
    s = np.full(9, 0.22 * np.sqrt(0.5))
    c = heston.bs_otm_normalised(k, s)
    assert np.allclose(heston.implied_vol_normalised(c, k, T), 0.22, atol=1e-8)


def test_quadrature_matches_dense_reference():
    k = np.array([-0.5, -0.1, 0.0, 0.2, 0.6])
    T = np.full(5, 0.4)
    args = (P["v0"], P["kappa"], P["theta"], P["xi"], P["rho"])
    a, _ = heston.heston_otm_normalised(k, T, *args)
    b, _ = heston.heston_otm_normalised(k, T, *args, fast=True)
    assert np.allclose(a, b, rtol=0, atol=2e-6)


def test_small_vol_of_vol_gives_flat_smile():
    k = np.array([0.0])
    iv = heston.heston_implied_vol(k, np.array([0.5]), 0.04, 2.0, 0.04, 0.02, -0.5)
    assert abs(iv[0] - 0.2) < 5e-4


def test_negative_rho_gives_downward_skew():
    k = np.array([-0.2, 0.2])
    iv = heston.heston_implied_vol(k, np.array([0.5, 0.5]), **{**P, "rho": -0.8})
    assert iv[0] > iv[1]


def test_exact_greeks_sane():
    g = heston.exact_greeks(100.0, 100.0, 0.5, 0.02, 0.0, **P)
    assert 0.4 < float(g["delta"]) < 0.7 and float(g["gamma"]) > 0 and float(g["vega_v0"]) > 0

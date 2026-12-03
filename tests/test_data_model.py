import numpy as np
import torch
from heston_nn import domain as D
from heston_nn.model import Surrogate, surrogate_greeks, surrogate_call_price


def test_generation_is_deterministic_and_valid():
    a, b = D.generate(300, seed=5), D.generate(300, seed=5)
    assert D.dataset_fingerprint(a) == D.dataset_fingerprint(b)
    assert D.dataset_fingerprint(a) != D.dataset_fingerprint(D.generate(300, seed=6))
    assert np.all(np.isfinite(a.iv)) and np.all(a.c_otm >= D.MIN_PRICE)
    assert np.all(D.feller_ratio(a.kappa, a.theta, a.xi) <= D.DEFAULT_BOX.feller_max + 1e-9)


def test_features_scaled():
    X = D.generate(500, seed=1).features()
    assert X.shape[1] == 7 and X.min() >= -1.0001 and X.max() <= 1.0001


def test_autograd_gamma_matches_finite_difference():
    torch.manual_seed(0)
    m = Surrogate(32, 2).double()
    f = lambda x: torch.tensor([x], dtype=torch.float64)
    S, K, T, r, q = f(100.0), f(100.0), f(0.5), f(0.02), f(0.0)
    v0, ka, th, xi, rho = f(0.04), f(2.0), f(0.05), f(0.5), f(-0.7)
    g = surrogate_greeks(m, S, K, T, r, q, v0, ka, th, xi, rho)
    h = 1e-2
    p = lambda s: surrogate_call_price(m, f(s), K, T, r, q, v0, ka, th, xi, rho).item()
    fd_delta = (p(100 + h) - p(100 - h)) / (2 * h)
    fd_gamma = (p(100 + h) - 2 * p(100) + p(100 - h)) / h**2
    assert abs(g["delta"].item() - fd_delta) < 1e-5
    assert abs(g["gamma"].item() - fd_gamma) < 1e-3

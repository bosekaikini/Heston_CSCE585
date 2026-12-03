"""The surrogate network and differentiable pricing layer.

The network predicts the *implied volatility* sigma(z, T, params) -- a smooth, O(0.1-0.7) quantity,
far better conditioned than raw option prices.  Prices are then obtained through the closed-form
Black-Scholes formula, so (a) price errors are controlled by vol errors, and (b) Greeks of the full
Heston price follow by automatic differentiation through network *and* BS layer, including the
smile-dependence of sigma on spot.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .domain import DEFAULT_BOX, Box, encode_torch


class Surrogate(nn.Module):
    def __init__(self, width: int = 256, depth: int = 4, activation: str = "silu",
                 y_mean: float = 0.3, y_std: float = 0.1, box: Box = DEFAULT_BOX):
        super().__init__()
        acts = {"silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "softplus": nn.Softplus}
        layers, d_in = [], 7
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), acts[activation]()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))
        self.box = box
        self.config = dict(width=width, depth=depth, activation=activation)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features (n,7) in [-1,1] -> implied vol (n,)."""
        return self.y_mean + self.y_std * self.net(features).squeeze(-1)

    def implied_vol(self, k, T, v0, kappa, theta, xi, rho):
        return self.forward(encode_torch(k, T, v0, kappa, theta, xi, rho, self.box))


def _ncdf(x):
    return 0.5 * torch.erfc(-x / math.sqrt(2.0))


def bs_call_torch(S, K, T, r, q, sigma):
    sig = sigma.clamp_min(1e-4)
    sqT = torch.sqrt(T)
    d1 = (torch.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * sqT)
    d2 = d1 - sig * sqT
    return S * torch.exp(-q * T) * _ncdf(d1) - K * torch.exp(-r * T) * _ncdf(d2)


def surrogate_call_price(model: Surrogate, S, K, T, r, q, v0, kappa, theta, xi, rho):
    """Heston call price through the surrogate (all arguments tensors; differentiable)."""
    F = S * torch.exp((r - q) * T)
    k = torch.log(K / F)
    sigma = model.implied_vol(k, T, v0, kappa, theta, xi, rho)
    return bs_call_torch(S, K, T, r, q, sigma)


def surrogate_greeks(model: Surrogate, S, K, T, r, q, v0, kappa, theta, xi, rho):
    """Call price, delta, gamma and vega_v0 (= dPrice/dv0) via autograd.  Inputs: float tensors."""
    S = S.clone().requires_grad_(True)
    v0 = v0.clone().requires_grad_(True)
    price = surrogate_call_price(model, S, K, T, r, q, v0, kappa, theta, xi, rho)
    delta, vega = torch.autograd.grad(price.sum(), (S, v0), create_graph=True)
    gamma = torch.autograd.grad(delta.sum(), S)[0]
    return {"price": price.detach(), "delta": delta.detach(), "gamma": gamma.detach(), "vega_v0": vega.detach()}


def butterfly_density(model: Surrogate, S, K, T, r, q, v0, kappa, theta, xi, rho):
    """d2 C / dK2 * exp(rT): the risk-neutral density (must be >= 0 for no butterfly arbitrage)."""
    K = K.clone().requires_grad_(True)
    price = surrogate_call_price(model, S, K, T, r, q, v0, kappa, theta, xi, rho)
    dK = torch.autograd.grad(price.sum(), K, create_graph=True)[0]
    d2K = torch.autograd.grad(dK.sum(), K)[0]
    return d2K.detach() * torch.exp(r * T)

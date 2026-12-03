"""Parameter domain, input encoding and dataset generation for the surrogate.

The surrogate learns   sigma_imp = f(z, T, v0, kappa, theta, xi, rho)
where z = k / sqrt(vbar * T) is the strike expressed in "standard deviations"
(k = ln(K/F), vbar = (v0 + theta)/2).  Sampling strikes this way gives every
maturity the same relative strike coverage, like a real option chain.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from . import heston

N_INPUTS = 7
MIN_PRICE = 1e-7   # options worth < 1e-7 of the forward are excluded (implied vol is ill-conditioned there)
PARAM_NAMES = ("v0", "kappa", "theta", "xi", "rho")


@dataclass(frozen=True)
class Box:
    """The region of (z, T, params) the surrogate is trained and validated on."""
    sqrt_v0: tuple = (0.05, 0.50)        # initial vol 5%..50%  (covers bond ETFs to energy)
    sqrt_theta: tuple = (0.05, 0.50)     # long-run vol 5%..50%
    kappa: tuple = (0.3, 20.0)           # mean reversion (log-uniform); real ETF history shows 3..20
    xi: tuple = (0.1, 1.5)               # vol of variance
    rho: tuple = (-0.95, 0.30)           # leverage correlation (negative for equities, ~0/positive for bonds/gold)
    T: tuple = (0.03, 2.0)               # ~1 week .. 2 years (log-uniform)
    z: tuple = (-2.5, 2.5)               # strike in standard deviations
    feller_max: float = 10.0             # xi^2 / (2 kappa theta) <= this (real fits often exceed 1)

    def widened(self, factor: float) -> "Box":
        """Slightly larger box used for the out-of-distribution robustness test."""
        def w(lo, hi, log=False):
            if log:
                c, h = 0.5 * (math.log(lo) + math.log(hi)), 0.5 * (math.log(hi) - math.log(lo)) * factor
                return (math.exp(c - h), math.exp(c + h))
            c, h = 0.5 * (lo + hi), 0.5 * (hi - lo) * factor
            return (c - h, c + h)
        return Box(sqrt_v0=w(*self.sqrt_v0), sqrt_theta=w(*self.sqrt_theta), kappa=w(*self.kappa, log=True),
                   xi=w(*self.xi), rho=(max(-0.99, w(*self.rho)[0]), min(0.5, w(*self.rho)[1])),
                   T=w(*self.T, log=True), z=w(*self.z), feller_max=self.feller_max * factor)


DEFAULT_BOX = Box()


def feller_ratio(kappa, theta, xi):
    return xi * xi / (2.0 * kappa * theta)


def contains(box: Box, z, T, v0, kappa, theta, xi, rho) -> np.ndarray:
    sv, st = np.sqrt(v0), np.sqrt(theta)
    return ((z >= box.z[0]) & (z <= box.z[1]) & (T >= box.T[0]) & (T <= box.T[1])
            & (sv >= box.sqrt_v0[0]) & (sv <= box.sqrt_v0[1]) & (st >= box.sqrt_theta[0]) & (st <= box.sqrt_theta[1])
            & (kappa >= box.kappa[0]) & (kappa <= box.kappa[1]) & (xi >= box.xi[0]) & (xi <= box.xi[1])
            & (rho >= box.rho[0]) & (rho <= box.rho[1]) & (feller_ratio(kappa, theta, xi) <= box.feller_max))


def z_of_k(k, T, v0, theta):
    return k / np.sqrt(0.5 * (v0 + theta) * T)


def k_of_z(z, T, v0, theta):
    return z * np.sqrt(0.5 * (v0 + theta) * T)


# ----------------------------------------------------------------------------
# Input encoding: identical maths for NumPy and torch (torch version is differentiable).
# ----------------------------------------------------------------------------
def _scale(x, lo, hi):
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def encode_numpy(k, T, v0, kappa, theta, xi, rho, box: Box = DEFAULT_BOX):
    z = z_of_k(k, T, v0, theta)
    cols = [_scale(z, *box.z), _scale(np.sqrt(v0), *box.sqrt_v0), _scale(np.sqrt(theta), *box.sqrt_theta),
            _scale(np.log(kappa), math.log(box.kappa[0]), math.log(box.kappa[1])), _scale(xi, *box.xi),
            _scale(rho, *box.rho), _scale(np.log(T), math.log(box.T[0]), math.log(box.T[1]))]
    return np.stack(cols, axis=-1).astype(np.float32)


def encode_torch(k, T, v0, kappa, theta, xi, rho, box: Box = DEFAULT_BOX):
    import torch
    z = k / torch.sqrt(0.5 * (v0 + theta) * T)
    cols = [_scale(z, *box.z), _scale(torch.sqrt(v0), *box.sqrt_v0), _scale(torch.sqrt(theta), *box.sqrt_theta),
            _scale(torch.log(kappa), math.log(box.kappa[0]), math.log(box.kappa[1])), _scale(xi, *box.xi),
            _scale(rho, *box.rho), _scale(torch.log(T), math.log(box.T[0]), math.log(box.T[1]))]
    return torch.stack(cols, dim=-1)


# ----------------------------------------------------------------------------
# Dataset generation (exact labels from the semi-analytic pricer)
# ----------------------------------------------------------------------------
@dataclass
class Dataset:
    k: np.ndarray
    T: np.ndarray
    v0: np.ndarray
    kappa: np.ndarray
    theta: np.ndarray
    xi: np.ndarray
    rho: np.ndarray
    iv: np.ndarray            # exact implied vol (float64)
    c_otm: np.ndarray         # exact forward-normalised OTM price (float64)

    def __len__(self):
        return len(self.iv)

    def raw(self):
        return self.k, self.T, self.v0, self.kappa, self.theta, self.xi, self.rho

    def features(self, box: Box = DEFAULT_BOX):
        return encode_numpy(*self.raw(), box=box)

    def subset(self, idx):
        return Dataset(**{f: getattr(self, f)[idx] for f in self.__dataclass_fields__})


def _sample_block(engine, n, box: Box, from_unit=None):
    u = engine.random(n) if from_unit is None else from_unit
    sv0 = box.sqrt_v0[0] + u[:, 0] * (box.sqrt_v0[1] - box.sqrt_v0[0])
    sth = box.sqrt_theta[0] + u[:, 1] * (box.sqrt_theta[1] - box.sqrt_theta[0])
    kappa = np.exp(math.log(box.kappa[0]) + u[:, 2] * (math.log(box.kappa[1]) - math.log(box.kappa[0])))
    xi = box.xi[0] + u[:, 3] * (box.xi[1] - box.xi[0])
    rho = box.rho[0] + u[:, 4] * (box.rho[1] - box.rho[0])
    T = np.exp(math.log(box.T[0]) + u[:, 5] * (math.log(box.T[1]) - math.log(box.T[0])))
    z = box.z[0] + u[:, 6] * (box.z[1] - box.z[0])
    v0, theta = sv0**2, sth**2
    keep = feller_ratio(kappa, theta, xi) <= box.feller_max
    k = k_of_z(z, T, v0, theta)
    return [a[keep] for a in (k, T, v0, kappa, theta, xi, rho)]


def generate(n: int, seed: int, box: Box = DEFAULT_BOX, block: int = 2**15, verbose: bool = False) -> Dataset:
    """Scrambled-Sobol sample of the box, labelled with the exact pricer.

    Points whose OTM price is below MIN_PRICE (or not invertible) are dropped, so the
    returned set has exactly ``n`` rows.  Fully deterministic given (n, seed, box).
    """
    from scipy.stats import qmc
    engine = qmc.Sobol(d=7, scramble=True, seed=seed)
    cols = [[] for _ in range(9)]
    have = 0
    while have < n:
        k, T, v0, kappa, theta, xi, rho = _sample_block(engine, block, box)
        c, _ = heston.heston_otm_normalised(k, T, v0, kappa, theta, xi, rho)
        iv = heston.implied_vol_normalised(c, k, T)
        ok = np.isfinite(iv) & (c >= MIN_PRICE)
        for col, a in zip(cols, (k, T, v0, kappa, theta, xi, rho, iv, c)):
            col.append(a[ok])
        have += int(ok.sum())
        if verbose:
            print(f"  generated {min(have, n)}/{n}", flush=True)
    arrays = [np.concatenate(c)[:n] for c in cols]
    return Dataset(*arrays)


def _key(n, seed, box):
    h = hashlib.sha256(json.dumps([n, seed, asdict(box), heston._PANELS], sort_keys=True).encode()).hexdigest()[:12]
    return f"ds_n{n}_s{seed}_{h}.npz"


def load_or_generate(n: int, seed: int, cache_dir: str | Path, box: Box = DEFAULT_BOX, verbose=False) -> Dataset:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / _key(n, seed, box)
    if path.exists():
        z = np.load(path)
        return Dataset(**{f: z[f] for f in Dataset.__dataclass_fields__})
    ds = generate(n, seed, box, verbose=verbose)
    np.savez_compressed(path, **{f: getattr(ds, f) for f in Dataset.__dataclass_fields__})
    return ds


def dataset_fingerprint(ds: Dataset) -> str:
    """SHA-256 of the labels: lets two runs prove they trained/tested on identical data."""
    return hashlib.sha256(np.ascontiguousarray(ds.iv).tobytes() + np.ascontiguousarray(ds.k).tobytes()).hexdigest()[:16]

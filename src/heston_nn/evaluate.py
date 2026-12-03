"""All evaluation logic.  Every function takes already-generated data and returns plain dicts."""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import baselines, calibrate, domain as D, heston
from .model import Surrogate, butterfly_density, surrogate_greeks


# ----------------------------------------------------------------------------- helpers
def predict_iv(model: Surrogate, ds: D.Dataset, bs: int = 65536) -> np.ndarray:
    X = torch.from_numpy(ds.features())
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(X[i:i + bs]).double().numpy())
    return np.concatenate(out)


def price_from_iv(ds: D.Dataset, iv: np.ndarray) -> np.ndarray:
    """Forward-normalised OTM price implied by a vol prediction (closed-form BS)."""
    return heston_bs_otm(ds.k, ds.T, iv)


def heston_bs_otm(k, T, iv):
    return heston.bs_otm_normalised(k, iv * np.sqrt(T))


def err_stats(pred, truth):
    e = pred - truth
    a = np.abs(e)
    return {"rmse": float(np.sqrt(np.mean(e**2))), "mae": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max()), "bias": float(e.mean())}


def vp_stats(pred_iv, ds):
    return {k: 100.0 * v for k, v in err_stats(pred_iv, ds.iv).items()}


def price_rel_stats(pred_iv, ds):
    p = price_from_iv(ds, pred_iv)
    rel = np.abs(p - ds.c_otm) / ds.c_otm
    return {"median_rel": float(np.median(rel)), "p95_rel": float(np.percentile(rel, 95)),
            "p99_rel": float(np.percentile(rel, 99)),
            "abs_rmse_bp_of_forward": float(1e4 * np.sqrt(np.mean((p - ds.c_otm) ** 2)))}


def regime_table(pred_iv, ds: D.Dataset):
    """RMSE (vol points) by maturity bucket, moneyness bucket, vol-of-vol bucket, Feller bucket."""
    z = D.z_of_k(ds.k, ds.T, ds.v0, ds.theta)
    fel = D.feller_ratio(ds.kappa, ds.theta, ds.xi)
    groups = {
        "T": [("<0.1", ds.T < 0.1), ("0.1-0.5", (ds.T >= 0.1) & (ds.T < 0.5)), ("0.5-1", (ds.T >= 0.5) & (ds.T < 1.0)),
              (">=1", ds.T >= 1.0)],
        "|z|": [("<0.5", np.abs(z) < 0.5), ("0.5-1.5", (np.abs(z) >= 0.5) & (np.abs(z) < 1.5)), (">=1.5", np.abs(z) >= 1.5)],
        "xi": [("<0.5", ds.xi < 0.5), ("0.5-1", (ds.xi >= 0.5) & (ds.xi < 1.0)), (">=1", ds.xi >= 1.0)],
        "Feller": [("<1 (satisfied)", fel < 1), ("1-3", (fel >= 1) & (fel < 3)), (">=3", fel >= 3)],
    }
    out = {}
    for g, items in groups.items():
        out[g] = {name: {"n": int(m.sum()), "rmse_vp": float(100 * np.sqrt(np.mean((pred_iv[m] - ds.iv[m]) ** 2)))}
                  for name, m in items if m.sum() > 20}
    return out


def paired_bootstrap_mse_ratio(err_a, err_b, n_boot=2000, seed=0):
    """Paired bootstrap of RMSE_a / RMSE_b over test points (a = candidate, b = reference)."""
    rng = np.random.default_rng(seed)
    n = len(err_a)
    sa, sb = err_a**2, err_b**2
    ratios = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ratios[i] = math.sqrt(sa[idx].mean() / sb[idx].mean())
    return {"ratio": float(math.sqrt(sa.mean() / sb.mean())), "ci95": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]}


# ----------------------------------------------------------------------------- price/IV accuracy vs baselines
def accuracy_vs_baselines(model, test: D.Dataset, gbm, n_boot, seed=0):
    nn_iv = predict_iv(model, test)
    flat = baselines.flat_avg_variance_iv(test.T, test.v0, test.kappa, test.theta)
    gbm_iv = gbm.predict(test.features())
    res = {"surrogate": {"iv_vp": vp_stats(nn_iv, test), "price": price_rel_stats(nn_iv, test)},
           "flat_bs": {"iv_vp": vp_stats(flat, test), "price": price_rel_stats(flat, test)},
           "gbm": {"iv_vp": vp_stats(gbm_iv, test), "price": price_rel_stats(gbm_iv, test)}}
    res["boot_vs_gbm"] = paired_bootstrap_mse_ratio(nn_iv - test.iv, gbm_iv - test.iv, n_boot, seed)
    res["boot_vs_flat"] = paired_bootstrap_mse_ratio(nn_iv - test.iv, flat - test.iv, n_boot, seed)
    res["regimes"] = regime_table(nn_iv, test)
    res["regimes_flat"] = regime_table(flat, test)
    res["regimes_gbm"] = regime_table(gbm_iv, test)
    return res, nn_iv


# ----------------------------------------------------------------------------- Greeks
def make_greek_points(n: int, seed: int, box: D.Box = D.DEFAULT_BOX, z_max=2.0):
    """Random contracts: S=100, random r,q; K from z. Returns dict of float64 arrays."""
    ds = D.generate(int(n * 1.6), seed, box)
    z = D.z_of_k(ds.k, ds.T, ds.v0, ds.theta)
    ok = np.abs(z) <= z_max
    idx = np.where(ok)[0][:n]
    rng = np.random.default_rng(seed + 7)
    r = rng.uniform(0.0, 0.05, len(idx))
    q = rng.uniform(0.0, 0.03, len(idx))
    S = np.full(len(idx), 100.0)
    F = S * np.exp((r - q) * ds.T[idx])
    K = F * np.exp(ds.k[idx])
    return dict(S=S, K=K, T=ds.T[idx], r=r, q=q, v0=ds.v0[idx], kappa=ds.kappa[idx], theta=ds.theta[idx],
                xi=ds.xi[idx], rho=ds.rho[idx])


def _rel_rmse(pred, truth):
    return float(np.sqrt(np.mean((pred - truth) ** 2)) / np.sqrt(np.mean(truth**2)))


def exact_greek_arrays(P):
    return heston.exact_greeks(P["S"], P["K"], P["T"], P["r"], P["q"], P["v0"], P["kappa"], P["theta"], P["xi"], P["rho"])


def nn_greek_arrays(model, P, bs=20000):
    m = model.double().eval()
    keys = ("price", "delta", "gamma", "vega_v0")
    out = {k: [] for k in keys}
    n = len(P["S"])
    for i in range(0, n, bs):
        t = {k: torch.tensor(v[i:i + bs], dtype=torch.float64) for k, v in P.items()}
        g = surrogate_greeks(m, t["S"], t["K"], t["T"], t["r"], t["q"], t["v0"], t["kappa"], t["theta"], t["xi"], t["rho"])
        for k in keys:
            out[k].append(g[k].numpy())
    model.float()
    return {k: np.concatenate(v) for k, v in out.items()}


def speed_greek_rate(model, P, n=2000):
    sub = {k: v[:n] for k, v in P.items()}
    t0 = time.perf_counter()
    nn_greek_arrays(model, sub)
    return len(sub["S"]) / (time.perf_counter() - t0)


def greek_study(model, P, exact, n_mc, mc_paths, seed=0):
    """Surrogate Greeks vs exact (all points) and vs QE Monte Carlo (first n_mc points)."""
    nn = nn_greek_arrays(model, P)
    res = {"surrogate": {k: _rel_rmse(nn[k], exact[k]) for k in ("price", "delta", "gamma", "vega_v0")}}
    res["surrogate_abs"] = {"delta_rmse": float(np.sqrt(np.mean((nn["delta"] - exact["delta"]) ** 2))),
                            "delta_p99": float(np.percentile(np.abs(nn["delta"] - exact["delta"]), 99))}
    mc = baselines.HestonMC(n_paths=mc_paths)
    keys = ("price", "delta", "gamma", "vega_v0")
    got = {k: [] for k in keys}
    t0 = time.perf_counter()
    for i in range(n_mc):
        g = mc.greeks(*(float(P[c][i]) for c in ("S", "K", "T", "r", "q", "v0", "kappa", "theta", "xi", "rho")), seed=seed + i)
        for k in keys:
            got[k].append(g[k])
    mc_sec = (time.perf_counter() - t0) / max(n_mc, 1)
    got = {k: np.array(v) for k, v in got.items()}
    res["mc"] = {k: _rel_rmse(got[k], exact[k][:n_mc]) for k in keys}
    res["surrogate_on_mc_subset"] = {k: _rel_rmse(nn[k][:n_mc], exact[k][:n_mc]) for k in keys}
    res["mc_seconds_per_point"] = mc_sec
    res["mc_paths"] = mc_paths
    # paths (hence time) MC would need to match the surrogate error (error ~ 1/sqrt(paths); delta/gamma/vega bumps)
    res["mc_paths_to_match"] = {k: float(mc_paths * (res["mc"][k] / max(res["surrogate_on_mc_subset"][k], 1e-12)) ** 2)
                                for k in ("delta", "gamma", "vega_v0")}
    # wall-clock to reach the surrogate's accuracy (MC cost is linear in paths) vs the surrogate's cost per point
    sur_sec = 1.0 / max(speed_greek_rate(model, P), 1e-9)
    res["surrogate_seconds_per_point"] = sur_sec
    res["mc_time_to_match_ratio"] = {k: float(mc_sec * res["mc_paths_to_match"][k] / mc_paths / sur_sec)
                                     for k in ("delta", "gamma", "vega_v0")}
    # variance across independent MC seeds on a few points vs surrogate (deterministic): quantifies H2
    rep_idx = list(range(min(10, n_mc)))
    rep = {k: [] for k in ("delta", "gamma", "vega_v0")}
    for i in rep_idx:
        vals = {k: [] for k in rep}
        for s in range(6):
            g = mc.greeks(*(float(P[c][i]) for c in ("S", "K", "T", "r", "q", "v0", "kappa", "theta", "xi", "rho")), seed=1000 + 17 * s + i)
            for k in rep:
                vals[k].append(g[k])
        for k in rep:
            rep[k].append(np.std(vals[k], ddof=1) / max(abs(exact[k][i]), 1e-12))
    res["mc_seed_to_seed_rel_std"] = {k: float(np.median(v)) for k, v in rep.items()}
    return res


# ----------------------------------------------------------------------------- speed
def speed_study(model, ds: D.Dataset, n: int):
    n = min(n, len(ds))
    sub = ds.subset(np.arange(n))
    m = model.eval()
    X = torch.from_numpy(sub.features())
    with torch.no_grad():
        m(X[:1000])
        t0 = time.perf_counter()
        for _ in range(3):
            m(X)
        nn_rate = 3 * n / (time.perf_counter() - t0)
    # price + 3 greeks (autograd) throughput
    n_g = min(n, 5000)
    P = make_greek_points(n_g, 99)
    t0 = time.perf_counter()
    nn_greek_arrays(model, P)
    greek_rate = len(P["S"]) / (time.perf_counter() - t0)
    n_e = min(n, 4000)
    t0 = time.perf_counter()
    heston.heston_implied_vol(sub.k[:n_e], sub.T[:n_e], sub.v0[:n_e], sub.kappa[:n_e], sub.theta[:n_e], sub.xi[:n_e], sub.rho[:n_e])
    full_rate = n_e / (time.perf_counter() - t0)
    t0 = time.perf_counter()
    heston.heston_implied_vol(sub.k[:n_e], sub.T[:n_e], sub.v0[:n_e], sub.kappa[:n_e], sub.theta[:n_e], sub.xi[:n_e], sub.rho[:n_e], fast=True)
    fast_rate = n_e / (time.perf_counter() - t0)
    # accuracy of the fast quadrature (so the speed comparison with the surrogate is honest)
    a = heston.heston_implied_vol(sub.k[:n_e], sub.T[:n_e], sub.v0[:n_e], sub.kappa[:n_e], sub.theta[:n_e], sub.xi[:n_e], sub.rho[:n_e], fast=True)
    fast_err = 100 * float(np.sqrt(np.nanmean((a - sub.iv[:n_e]) ** 2)))
    nn_vs_full = nn_rate / full_rate
    return {"surrogate_iv_per_s": nn_rate, "surrogate_price_and_greeks_per_s": greek_rate,
            "exact_full_per_s": full_rate, "exact_fast_per_s": fast_rate, "fast_quadrature_rmse_vp": fast_err,
            "speedup_vs_exact_full": nn_vs_full, "speedup_vs_exact_fast": nn_rate / fast_rate,
            "torch_threads": torch.get_num_threads()}


# ----------------------------------------------------------------------------- calibration
def calibration_study(model, n_chains: int, seed: int, noise_vp=0.25):
    rng = np.random.default_rng(seed)
    box = D.DEFAULT_BOX
    rows = []
    tries = 0
    while len(rows) < n_chains and tries < 200:
        tries += 1
        v0 = rng.uniform(0.08, 0.35) ** 2
        theta = rng.uniform(0.10, 0.35) ** 2
        kappa = math.exp(rng.uniform(math.log(0.5), math.log(8.0)))
        rho = rng.uniform(-0.9, -0.2)
        xi = rng.uniform(0.2, 1.1)
        if D.feller_ratio(kappa, theta, xi) > box.feller_max:
            continue
        truth = (v0, kappa, theta, xi, rho)
        k, T, iv_noisy, iv_true = calibrate.synthetic_chain(truth, rng, noise_vp=noise_vp)
        sur = calibrate.fit_surrogate(model, k, T, iv_noisy)
        ex = calibrate.fit_exact(k, T, iv_noisy, fast=True)
        # fit quality measured against the NOISE-FREE surface with the EXACT pricer
        def true_fit_rmse(p):
            m = heston.heston_implied_vol(k, T, *p)
            return 100 * float(np.sqrt(np.nanmean((m - iv_true) ** 2)))
        rows.append({"truth": list(truth), "n_quotes": int(len(k)),
                     "surrogate": {"params": list(sur.params), "fit_rmse_vp": sur.rmse_vp, "seconds": sur.seconds,
                                   "rmse_vs_truth_surface_vp": true_fit_rmse(sur.params)},
                     "exact": {"params": list(ex.params), "fit_rmse_vp": ex.rmse_vp, "seconds": ex.seconds,
                               "rmse_vs_truth_surface_vp": true_fit_rmse(ex.params)}})
    s_sec = np.array([r["surrogate"]["seconds"] for r in rows])
    e_sec = np.array([r["exact"]["seconds"] for r in rows])
    return {"chains": rows, "noise_vp": noise_vp,
            "median_seconds_surrogate": float(np.median(s_sec)), "median_seconds_exact": float(np.median(e_sec)),
            "speedup_median": float(np.median(e_sec / s_sec)),
            "median_surface_err_surrogate_vp": float(np.median([r["surrogate"]["rmse_vs_truth_surface_vp"] for r in rows])),
            "median_surface_err_exact_vp": float(np.median([r["exact"]["rmse_vs_truth_surface_vp"] for r in rows])),
            "median_fit_rmse_surrogate_vp": float(np.median([r["surrogate"]["fit_rmse_vp"] for r in rows])),
            "median_fit_rmse_exact_vp": float(np.median([r["exact"]["fit_rmse_vp"] for r in rows]))}


# ----------------------------------------------------------------------------- no-arbitrage diagnostics
def arbitrage_study(model, n_contracts=2000, seed=11):
    P = make_greek_points(n_contracts, seed, z_max=2.0)
    m = model.double().eval()
    t = {k: torch.tensor(v, dtype=torch.float64) for k, v in P.items()}
    dens = butterfly_density(m, t["S"], t["K"], t["T"], t["r"], t["q"], t["v0"], t["kappa"], t["theta"], t["xi"], t["rho"]).numpy()
    # exact density by finite differences for scale
    K, h = P["K"], 1e-3 * P["K"]
    args = (P["S"], None, P["T"], P["r"], P["q"], P["v0"], P["kappa"], P["theta"], P["xi"], P["rho"])
    def pr(Kx):
        return heston.heston_price(P["S"], Kx, P["T"], P["r"], P["q"], P["v0"], P["kappa"], P["theta"], P["xi"], P["rho"], "call")
    exact = (pr(K + h) - 2 * pr(K) + pr(K - h)) / h**2 * np.exp(P["r"] * P["T"])
    scale = np.maximum(exact, 1e-12)
    neg = dens < -1e-4 * np.median(exact)                      # tolerance: 1e-4 of typical density
    # calendar: total variance nondecreasing in T at fixed (k, params)
    rng = np.random.default_rng(seed)
    n = 3000
    ds = D.generate(n, seed + 1)
    T2 = np.minimum(ds.T * 1.25, D.DEFAULT_BOX.T[1])
    keep = T2 > ds.T * 1.02
    a = ds.subset(np.where(keep)[0])
    T2 = T2[keep]
    X1 = torch.from_numpy(a.features())
    b = D.Dataset(a.k, T2, a.v0, a.kappa, a.theta, a.xi, a.rho, a.iv, a.c_otm)
    with torch.no_grad():
        model.float().eval()
        w1 = model(X1).double().numpy() ** 2 * a.T
        w2 = model(torch.from_numpy(b.features())).double().numpy() ** 2 * T2
    cal_viol = float(np.mean(w2 < w1 - 1e-5))
    model.float()
    return {"butterfly_negative_density_fraction": float(neg.mean()), "n_butterfly": int(len(dens)),
            "exact_density_min": float(exact.min()),
            "calendar_violation_fraction": cal_viol, "n_calendar": int(keep.sum())}

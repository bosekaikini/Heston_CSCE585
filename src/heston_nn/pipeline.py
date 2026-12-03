"""End-to-end experiment: data -> train (several seeds) -> evaluate -> acceptance gate -> results.json."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import baselines, domain as D, etf_params, evaluate as E, train as T
from .acceptance import evaluate_gate
from .profiles import PROFILES, Profile


def weights_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(profile_name: str, out_dir: str | Path, cache_dir: str | Path = "data/cache",
        market_csv: str | Path = "data/market/adjusted_close.csv", threads: int | None = None) -> dict:
    P: Profile = PROFILES[profile_name]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if threads:
        torch.set_num_threads(threads)
    t_start = time.perf_counter()
    R: dict = {"profile": asdict(P), "env": {"python": platform.python_version(), "torch": torch.__version__,
               "numpy": np.__version__, "platform": platform.platform(), "threads": torch.get_num_threads()}}

    _log(f"profile={P.name}: generating exact labels (cached after the first run)")
    train = D.load_or_generate(P.n_train, P.data_seed_train, cache_dir)
    val = D.load_or_generate(P.n_val, P.data_seed_val, cache_dir)
    test = D.load_or_generate(P.n_test, P.data_seed_test, cache_dir)
    R["data"] = {"n_train": len(train), "n_val": len(val), "n_test": len(test),
                 "fingerprints": {n: D.dataset_fingerprint(d) for n, d in (("train", train), ("val", val), ("test", test))}}

    # ---- train seeds
    models, hists = {}, {}
    for s in P.train_seeds:
        _log(f"training surrogate seed {s}")
        cfg = T.TrainConfig(width=P.width, depth=P.depth, epochs=P.epochs, batch_size=P.batch_size, lr=P.lr, seed=s)
        m, h = T.train_surrogate(train, val, cfg, verbose=True)
        models[s], hists[s] = m, h
        T.save_checkpoint(m, cfg, out / f"surrogate_seed{s}.pt")
    best_seed = min(P.train_seeds, key=lambda s: hists[s]["best_val_rmse_vp"])      # selection on VALIDATION only
    primary = models[best_seed]
    R["training"] = {str(s): {"best_val_rmse_vp": hists[s]["best_val_rmse_vp"], "train_seconds": hists[s]["train_seconds"],
                              "weights_hash": weights_hash(models[s]), "val_curve": hists[s]["val_rmse_vp"]} for s in P.train_seeds}
    R["training"]["primary_seed"] = best_seed

    # ---- baselines
    _log("fitting gradient-boosting baseline")
    gbm, gbm_sec = baselines.fit_gbm(train.features(), train.iv, seed=0, max_iter=P.gbm_iter)
    R["gbm_train_seconds"] = gbm_sec

    # ---- accuracy
    _log("accuracy vs baselines")
    per_seed = {}
    for s in P.train_seeds:
        iv = E.predict_iv(models[s], test)
        per_seed[str(s)] = E.vp_stats(iv, test)
    rm = np.array([v["rmse"] for v in per_seed.values()])
    primary_res, _ = E.accuracy_vs_baselines(primary, test, gbm, P.n_bootstrap)
    R["accuracy"] = {"per_seed": per_seed, "median_rmse_vp": float(np.median(rm)),
                     "seed_cv": float(rm.std(ddof=1) / rm.mean()) if len(rm) > 1 else 0.0, "primary": primary_res}

    # ---- out-of-domain (widened box): honest extrapolation behaviour
    _log("out-of-domain test (box widened 1.3x)")
    wide = D.DEFAULT_BOX.widened(1.3)
    ood = D.load_or_generate(P.n_ood, P.data_seed_ood, cache_dir, box=wide)
    inside = D.contains(D.DEFAULT_BOX, D.z_of_k(ood.k, ood.T, ood.v0, ood.theta), ood.T, ood.v0, ood.kappa, ood.theta, ood.xi, ood.rho)
    ood_out = ood.subset(np.where(~inside)[0])
    R["ood"] = {"fraction_outside_training_box": float((~inside).mean()),
                "surrogate": E.vp_stats(E.predict_iv(primary, ood_out), ood_out),
                "gbm": E.vp_stats(gbm.predict(ood_out.features()), ood_out),
                "flat_bs": E.vp_stats(baselines.flat_avg_variance_iv(ood_out.T, ood_out.v0, ood_out.kappa, ood_out.theta), ood_out),
                "n": len(ood_out)}

    # ---- real-ETF parameters
    _log("real-ETF parameter test")
    if Path(market_csv).exists():
        est = etf_params.estimate_all(market_csv)
        cov = etf_params.coverage_report(est)
        etf_ds = etf_params.realistic_test_set(est, n_per_set=max(50, P.n_ood // max(len(est), 1)))
        iv = E.predict_iv(primary, etf_ds)
        R["etf"] = {"n_param_sets": len(est), "n": len(etf_ds),
                    "fraction_estimates_inside_training_box": float(cov["inside_box"].mean()),
                    "surrogate": {"iv_vp": E.vp_stats(iv, etf_ds)},
                    "gbm": {"iv_vp": E.vp_stats(gbm.predict(etf_ds.features()), etf_ds)},
                    "flat_bs": {"iv_vp": E.vp_stats(baselines.flat_avg_variance_iv(etf_ds.T, etf_ds.v0, etf_ds.kappa, etf_ds.theta), etf_ds)}}
    else:
        R["etf"] = {"skipped": f"{market_csv} not found"}

    # ---- Greeks
    _log("Greeks study vs exact and Monte Carlo")
    G = E.make_greek_points(P.n_greek_points, P.data_seed_greek)
    ex = E.exact_greek_arrays(G)
    R["greeks"] = E.greek_study(primary, G, ex, P.n_mc_points, P.mc_paths)

    # ---- speed / calibration / arbitrage
    _log("speed benchmark")
    R["speed"] = E.speed_study(primary, test, P.n_speed)
    _log("calibration study")
    R["calibration"] = E.calibration_study(primary, P.n_calib_chains, seed=77)
    _log("no-arbitrage diagnostics")
    R["arbitrage"] = E.arbitrage_study(primary)

    R["gate"] = evaluate_gate(R) if "surrogate" in R.get("etf", {}) else {"all_passed": False, "rows": [], "n_passed": 0}
    R["total_seconds"] = time.perf_counter() - t_start
    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))
    _log(f"done in {R['total_seconds']/60:.1f} min; gate passed: {R['gate']['all_passed']} ({R['gate']['n_passed']}/{len(R['gate']['rows'])})")
    return R

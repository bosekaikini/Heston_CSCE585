#!/usr/bin/env python
"""Ablations on the standard-profile data (same train/val/test splits as the main experiment).

  python scripts/run_ablations.py            # ~15 min on 2 CPU cores -> results/ablations/ablations.json

A. Training-set size (optimiser steps held constant, so only the data changes) - neural net vs gradient boosting
B. Network width / depth (accuracy vs parameter count and inference throughput)
C. Activation function (SiLU vs ReLU) - accuracy and Greek (delta, gamma) error

All configurations use seed 0 and the same hyper-parameters as the main run unless stated. The main
configuration was fixed before these runs; nothing here was used to change it.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heston_nn import baselines, domain as D, evaluate as E, train as T  # noqa: E402
from heston_nn.profiles import PROFILES  # noqa: E402

P = PROFILES["standard"]
out_dir = Path("results/ablations")
out_dir.mkdir(parents=True, exist_ok=True)
cache = "data/cache"
train = D.load_or_generate(P.n_train, P.data_seed_train, cache)
val = D.load_or_generate(P.n_val, P.data_seed_val, cache)
test = D.load_or_generate(P.n_test, P.data_seed_test, cache)
G = E.make_greek_points(P.n_greek_points, P.data_seed_greek)
EX = E.exact_greek_arrays(G)
STEPS = (len(train) // P.batch_size) * P.epochs


def run(name, n_train=None, width=P.width, depth=P.depth, activation="silu"):
    n = n_train or len(train)
    tr = train.subset(np.arange(n))
    epochs = max(1, round(STEPS / (n // P.batch_size)))
    cfg = T.TrainConfig(width=width, depth=depth, activation=activation, epochs=epochs,
                        batch_size=P.batch_size, lr=P.lr, seed=0)
    print(f"[{time.strftime('%H:%M:%S')}] {name}: n={n} width={width} depth={depth} act={activation} epochs={epochs}", flush=True)
    m, h = T.train_surrogate(tr, val, cfg, verbose=False)
    iv = E.predict_iv(m, test)
    res = {"name": name, "n_train": n, "width": width, "depth": depth, "activation": activation, "epochs": epochs,
           "params": sum(p.numel() for p in m.parameters()), "train_seconds": h["train_seconds"],
           "test": E.vp_stats(iv, test), "val_best_vp": h["best_val_rmse_vp"]}
    X = torch.from_numpy(test.features())
    with torch.no_grad():
        m(X[:2000]); t0 = time.perf_counter(); m(X); m(X)
    res["inference_per_s"] = 2 * len(X) / (time.perf_counter() - t0)
    nn = E.nn_greek_arrays(m, G)
    res["greek_rel_rmse"] = {k: E._rel_rmse(nn[k], EX[k]) for k in ("price", "delta", "gamma", "vega_v0")}
    gbm_res = None
    if name.startswith("size"):
        g, sec = baselines.fit_gbm(tr.features(), tr.iv, seed=0, max_iter=P.gbm_iter)
        gbm_res = {"test": E.vp_stats(g.predict(test.features()), test), "fit_seconds": sec}
    res["gbm"] = gbm_res
    print(f"    test RMSE {res['test']['rmse']:.4f} vp | delta {res['greek_rel_rmse']['delta']:.4f} gamma {res['greek_rel_rmse']['gamma']:.4f}"
          + (f" | GBM {gbm_res['test']['rmse']:.3f}" if gbm_res else ""), flush=True)
    return res


results = []
for n in (25_000, 50_000, 100_000):
    results.append(run(f"size_{n}", n_train=n))
for w, d in ((128, 4), (256, 2), (512, 4)):
    results.append(run(f"arch_{w}x{d}", width=w, depth=d))
results.append(run("act_relu", activation="relu"))
(out_dir / "ablations.json").write_text(json.dumps(results, indent=2, default=float))
print("saved", out_dir / "ablations.json")

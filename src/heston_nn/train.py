"""Deterministic supervised training of the surrogate."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

from .domain import DEFAULT_BOX, Dataset
from .model import Surrogate


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)


@dataclass
class TrainConfig:
    width: int = 256
    depth: int = 4
    activation: str = "silu"
    epochs: int = 60
    batch_size: int = 4096
    lr: float = 2e-3
    lr_final_frac: float = 0.02
    warmup_frac: float = 0.03
    weight_decay: float = 0.0
    seed: int = 0


def _vol_points_rmse(model, X, y, bs=65536):
    model.eval()
    se = 0.0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            se += float(((model(X[i:i + bs]) - y[i:i + bs]) ** 2).sum())
    return 100.0 * (se / len(X)) ** 0.5


def train_surrogate(train: Dataset, val: Dataset, cfg: TrainConfig, verbose: bool = True):
    """Returns (model, history).  The best-validation checkpoint is restored before returning."""
    seed_everything(cfg.seed)
    Xtr = torch.from_numpy(train.features()); ytr = torch.from_numpy(train.iv.astype(np.float32))
    Xva = torch.from_numpy(val.features()); yva = torch.from_numpy(val.iv.astype(np.float32))
    model = Surrogate(cfg.width, cfg.depth, cfg.activation, float(ytr.mean()), float(ytr.std()))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = len(Xtr)
    steps_per_epoch = n // cfg.batch_size
    total = cfg.epochs * steps_per_epoch
    warm = max(1, int(cfg.warmup_frac * total))

    def lr_at(s):
        if s < warm:
            return cfg.lr * (s + 1) / warm
        p = (s - warm) / max(1, total - warm)
        return cfg.lr * (cfg.lr_final_frac + (1 - cfg.lr_final_frac) * 0.5 * (1 + np.cos(np.pi * p)))

    gen = torch.Generator().manual_seed(cfg.seed)
    hist = {"epoch": [], "train_rmse_vp": [], "val_rmse_vp": [], "seconds": []}
    best, best_state, step, t0 = float("inf"), None, 0, time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        run = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            pred = model(Xtr[idx])
            loss = torch.mean(((pred - ytr[idx]) / model.y_std) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss.detach())
            step += 1
        val = _vol_points_rmse(model, Xva, yva)
        hist["epoch"].append(epoch)
        hist["train_rmse_vp"].append(100.0 * float(model.y_std) * (run / steps_per_epoch) ** 0.5)
        hist["val_rmse_vp"].append(val)
        hist["seconds"].append(time.perf_counter() - t0)
        if val < best:
            best, best_state = val, copy.deepcopy(model.state_dict())
        if verbose and (epoch == 1 or epoch % max(1, cfg.epochs // 10) == 0 or epoch == cfg.epochs):
            print(f"    epoch {epoch:3d}/{cfg.epochs}  train {hist['train_rmse_vp'][-1]:.4f}  "
                  f"val {val:.4f} vol-pts   [{hist['seconds'][-1]:.0f}s]", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    hist["best_val_rmse_vp"] = best
    hist["train_seconds"] = time.perf_counter() - t0
    return model, hist


def save_checkpoint(model: Surrogate, cfg: TrainConfig, path: str | Path):
    torch.save({"state": model.state_dict(), "cfg": asdict(cfg), "model_cfg": model.config}, path)


def load_checkpoint(path: str | Path) -> Surrogate:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Surrogate(**ck["model_cfg"])
    m.load_state_dict(ck["state"])
    return m.eval()

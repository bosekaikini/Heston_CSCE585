"""Experiment profiles.  Change numbers here only; everything else reads them.

smoke    : ~2 min  - proves the pipeline runs end to end (accuracy NOT representative).
standard : ~25 min - the headline experiment on a laptop CPU (the acceptance gate is evaluated here).
full     : ~1 h    - larger data/network, more seeds, tighter Monte Carlo reference.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Profile:
    name: str
    n_train: int
    n_val: int
    n_test: int
    n_ood: int
    train_seeds: tuple
    width: int
    depth: int
    epochs: int
    batch_size: int
    lr: float
    n_greek_points: int
    n_mc_points: int
    mc_paths: int
    n_calib_chains: int
    n_speed: int
    gbm_iter: int
    n_bootstrap: int = 2000
    data_seed_train: int = 101
    data_seed_val: int = 202
    data_seed_test: int = 303
    data_seed_ood: int = 404
    data_seed_greek: int = 505


PROFILES = {
    "smoke": Profile("smoke", 20_000, 4_000, 4_000, 1_500, (0,), 128, 3, 6, 1024, 2e-3,
                     40, 12, 20_000, 2, 3_000, 100),
    "standard": Profile("standard", 200_000, 20_000, 20_000, 8_000, (0, 1, 2), 256, 4, 60, 1024, 2e-3,
                        300, 60, 100_000, 8, 20_000, 600),
    "full": Profile("full", 500_000, 30_000, 50_000, 15_000, (0, 1, 2, 3, 4), 256, 4, 120, 1024, 2e-3,
                    600, 120, 200_000, 16, 50_000, 600),
}

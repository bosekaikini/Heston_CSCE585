#!/usr/bin/env python
"""python scripts/run_experiment.py --profile smoke|standard|full [--out results/<profile>]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heston_nn import pipeline  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="standard", choices=["smoke", "standard", "full"])
ap.add_argument("--out", default=None)
ap.add_argument("--threads", type=int, default=None)
a = ap.parse_args()
pipeline.run(a.profile, a.out or f"results/{a.profile}", threads=a.threads)

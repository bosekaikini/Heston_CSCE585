#!/usr/bin/env python
"""Run the smoke profile twice from scratch (fresh label cache each time) and compare bit-for-bit."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
res = []
for i in (1, 2):
    cache = root / f"data/cache_repro{i}"
    shutil.rmtree(cache, ignore_errors=True)
    out = root / f"results/repro{i}"
    code = ("import sys; sys.path.insert(0, 'src'); from heston_nn import pipeline; "
            f"pipeline.run('smoke', '{out}', cache_dir='{cache}')")
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True, stdout=subprocess.DEVNULL)
    res.append(json.loads((out / "results.json").read_text()))
a, b = res
same_data = a["data"]["fingerprints"] == b["data"]["fingerprints"]
same_w = all(a["training"][s]["weights_hash"] == b["training"][s]["weights_hash"] for s in ("0",))
same_acc = a["accuracy"]["primary"]["surrogate"]["iv_vp"]["rmse"] == b["accuracy"]["primary"]["surrogate"]["iv_vp"]["rmse"]
print(f"dataset fingerprints identical : {same_data}")
print(f"trained weights identical      : {same_w}")
print(f"test RMSE identical            : {same_acc}  ({a['accuracy']['primary']['surrogate']['iv_vp']['rmse']!r})")
for i in (1, 2):
    shutil.rmtree(root / f"data/cache_repro{i}", ignore_errors=True)
sys.exit(0 if (same_data and same_w and same_acc) else 1)

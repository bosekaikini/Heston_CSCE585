#!/usr/bin/env python
"""python scripts/make_report.py results/standard/results.json"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heston_nn.report import make_report  # noqa: E402

print("wrote", make_report(sys.argv[1] if len(sys.argv) > 1 else "results/standard/results.json"))

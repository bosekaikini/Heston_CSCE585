#!/usr/bin/env python
"""Download ETF adjusted closes (for parameter-range estimation) and/or a live option chain via yfinance.

  python scripts/fetch_market.py --prices                     # data/market/adjusted_close.csv
  python scripts/fetch_market.py --chain SPY                  # data/market/SPY_<stamp>_chain.csv + .json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ETFS = ["SPY", "QQQ", "IWM", "DIA", "EFA", "EEM", "TLT", "IEF", "HYG", "LQD", "GLD", "SLV", "USO", "XLE", "XLF", "XLK",
        "XLV", "XLU", "XLP", "VNQ"]

ap = argparse.ArgumentParser()
ap.add_argument("--prices", action="store_true")
ap.add_argument("--years", type=float, default=5.0)
ap.add_argument("--chain", default=None, help="ticker whose option chain to download")
ap.add_argument("--expiries", type=int, default=8)
a = ap.parse_args()

if a.prices:
    import yfinance as yf
    df = yf.download(ETFS, period=f"{int(a.years)}y", auto_adjust=True, progress=False)["Close"].dropna(how="all")
    Path("data/market").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/market/adjusted_close.csv")
    print("wrote data/market/adjusted_close.csv", df.shape)
if a.chain:
    from heston_nn import market
    print("wrote", market.fetch_snapshot(a.chain, n_expiries=a.expiries))

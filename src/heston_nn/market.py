"""Live market data through yfinance: spot, risk-free rate and option-chain snapshots, plus the
cleaning that turns a raw chain into an implied-volatility surface in the surrogate's coordinates.

Network access is only needed by ``fetch_snapshot``; everything else works on saved CSV snapshots, so a
fetched chain can be re-analysed offline and reproducibly.

Design choices (standard practice):
  * The forward of each expiry is *implied from put-call parity* near the money (no dividend/borrow
    assumption needed): F = K + exp(rT) (C_mid - P_mid).
  * Only out-of-the-money options are used (puts below the forward, calls above) - they carry the
    most time value and are the liquid quotes.
  * Mid prices; quotes with zero bid, wide spreads or no activity are dropped.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import domain as D
from . import heston


def fetch_snapshot(ticker: str = "SPY", n_expiries: int = 8, min_days: int = 11, max_days: int = 700,
                   out_dir: str | Path = "data/market") -> Path:
    """Download spot, 13-week T-bill rate and a set of option expiries; save to CSV + JSON."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    hist = tk.history(period="5d", auto_adjust=False)["Close"].dropna()
    if hist.empty:
        raise RuntimeError(f"yfinance returned no price history for {ticker}")
    spot = float(hist.iloc[-1])
    try:
        irx = yf.Ticker("^IRX").history(period="5d")["Close"].dropna()
        rate = float(irx.iloc[-1]) / 100.0
    except Exception:  # noqa: BLE001
        rate = 0.04
    asof = datetime.now(timezone.utc)
    expiries = []
    for e in tk.options:
        days = (datetime.strptime(e, "%Y-%m-%d").replace(tzinfo=timezone.utc) - asof).days
        if min_days <= days <= max_days:
            expiries.append(e)
    if not expiries:
        raise RuntimeError("no option expiries in the requested range")
    if len(expiries) > n_expiries:                           # spread picks across the term structure
        idx = np.unique(np.linspace(0, len(expiries) - 1, n_expiries).round().astype(int))
        expiries = [expiries[i] for i in idx]
    frames = []
    for e in expiries:
        oc = tk.option_chain(e)
        for kind, df in (("call", oc.calls), ("put", oc.puts)):
            d = df.copy()
            d["type"], d["expiry"] = kind, e
            frames.append(d)
    chain = pd.concat(frames, ignore_index=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = asof.strftime("%Y%m%d_%H%M")
    csv_path = out / f"{ticker}_{stamp}_chain.csv"
    chain.to_csv(csv_path, index=False)
    csv_path.with_suffix(".json").write_text(json.dumps(
        {"ticker": ticker, "spot": spot, "rate": rate, "asof_utc": asof.isoformat(),
         "source": "yfinance (Yahoo Finance; quotes may be delayed)", "expiries": expiries}, indent=2))
    return csv_path


def load_snapshot(csv_path: str | Path):
    csv_path = Path(csv_path)
    meta = json.loads(csv_path.with_suffix(".json").read_text())
    return pd.read_csv(csv_path), meta


def _years_to_expiry(expiry: str, asof: datetime) -> float:
    exp = datetime.strptime(expiry, "%Y-%m-%d").replace(hour=20, tzinfo=timezone.utc)   # ~4pm New York
    return max((exp - asof).total_seconds() / (365.25 * 86400.0), 0.0)


def surface_from_chain(chain: pd.DataFrame, spot: float, rate: float, asof_utc: str,
                       box: D.Box = D.DEFAULT_BOX, max_rel_spread: float = 0.5, min_mid: float = 0.05,
                       need_activity: bool = True) -> pd.DataFrame:
    """Raw chain -> clean OTM implied-vol quotes (columns: expiry,T,F,K,k,mid,iv,type)."""
    asof = datetime.fromisoformat(asof_utc)
    rows = []
    for expiry, g in chain.groupby("expiry"):
        T = _years_to_expiry(expiry, asof)
        if not (box.T[0] <= T <= box.T[1]):
            continue
        g = g[(g["bid"] > 0) & (g["ask"] >= g["bid"])].copy()
        g["mid"] = 0.5 * (g["bid"] + g["ask"])
        calls, puts = g[g["type"] == "call"].set_index("strike"), g[g["type"] == "put"].set_index("strike")
        both = calls.index.intersection(puts.index)
        near = [K for K in both if abs(K / spot - 1.0) <= 0.10]
        if len(near) < 3:
            continue
        F = float(np.median([K + np.exp(rate * T) * (calls.at[K, "mid"] - puts.at[K, "mid"]) for K in near]))
        if not np.isfinite(F) or F <= 0:
            continue
        for kind, frame in (("call", calls), ("put", puts)):
            for K, row in frame.iterrows():
                if (kind == "call") != (K >= F):
                    continue                                     # keep OTM side only
                mid = float(row["mid"])
                rel_spread = (float(row["ask"]) - float(row["bid"])) / mid
                active = (float(row.get("volume", 0) or 0) > 0) or (float(row.get("openInterest", 0) or 0) > 0)
                if mid < min_mid or rel_spread > max_rel_spread or (need_activity and not active):
                    continue
                k = float(np.log(K / F))
                c = float(np.exp(rate * T) * mid / F)
                if c < D.MIN_PRICE:
                    continue
                rows.append(dict(expiry=expiry, T=T, F=F, K=float(K), k=k, mid=mid, c=c, type=kind))
    if not rows:
        return pd.DataFrame(columns=["expiry", "T", "F", "K", "k", "mid", "c", "type", "iv"])
    df = pd.DataFrame(rows)
    df["iv"] = heston.implied_vol_normalised(df["c"].to_numpy(), df["k"].to_numpy(), df["T"].to_numpy())
    df = df[np.isfinite(df["iv"])].copy()
    # strike window per expiry: |k| <= z_max * sigma_atm * sqrt(T)
    keep = []
    for expiry, g in df.groupby("expiry"):
        atm = g.loc[g["k"].abs().idxmin(), "iv"] if len(g) else np.nan
        keep.append(g[g["k"].abs() <= box.z[1] * atm * np.sqrt(g["T"].iloc[0])])
    return pd.concat(keep).reset_index(drop=True) if keep else df.iloc[0:0]

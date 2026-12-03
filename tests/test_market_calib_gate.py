import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from heston_nn import calibrate, heston, market, acceptance

TRUTH = (0.04, 2.0, 0.05, 0.5, -0.7)


def mock_chain(spot=500.0, rate=0.04, asof=None):
    asof = asof or datetime(2026, 3, 2, 15, 0, tzinfo=timezone.utc)
    rows = []
    for days in (30, 90, 200):
        exp = (asof + timedelta(days=days)).strftime("%Y-%m-%d")
        T = (datetime.strptime(exp, "%Y-%m-%d").replace(hour=20, tzinfo=timezone.utc) - asof).total_seconds() / (365.25 * 86400)
        for K in np.arange(380, 640, 10.0):
            for kind in ("call", "put"):
                p = float(heston.heston_price(spot, K, T, rate, 0.0, *TRUTH, kind=kind))
                rows.append(dict(strike=K, bid=p * 0.99, ask=p * 1.01, volume=10, openInterest=100, type=kind, expiry=exp))
    return pd.DataFrame(rows), asof


def test_surface_from_chain_recovers_heston_iv():
    chain, asof = mock_chain()
    surf = market.surface_from_chain(chain, 500.0, 0.04, asof.isoformat())
    assert len(surf) > 20
    truth = heston.heston_implied_vol(surf["k"].to_numpy(), surf["T"].to_numpy(), *TRUTH)
    assert np.nanmax(np.abs(surf["iv"].to_numpy() - truth)) < 0.01        # 1 vol pt (1% quote noise + F estimate)


def test_exact_calibration_recovers_surface():
    rng = np.random.default_rng(0)
    k, T, iv, iv_true = calibrate.synthetic_chain(TRUTH, rng, noise_vp=0.0, n_strikes=9, T_grid=(0.1, 0.5, 1.0))
    res = calibrate.fit_exact(k, T, iv, fast=True)
    assert res.rmse_vp < 0.1
    assert calibrate.surface_distance_vp(TRUTH, res.params) < 0.2


def test_gate_logic():
    assert acceptance._CMP["<="](1, 2) and not acceptance._CMP[">="](1, 2)
    ids = [c[0] for c in acceptance.CRITERIA]
    assert ids == [f"A{i}" for i in range(1, 11)]

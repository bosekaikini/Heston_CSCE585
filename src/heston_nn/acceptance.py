"""Pre-registered acceptance criteria.  Thresholds were fixed BEFORE the final test-set numbers were
looked at; hyper-parameters were tuned on the validation split only.  Edit thresholds only with a
written reason, and re-run everything."""
from __future__ import annotations

CRITERIA = [
    # id, description, metric key (resolved in `evaluate_gate`), comparator, threshold
    ("A1", "Implied-vol RMSE on in-domain test <= 0.15 vol pts (median over seeds)", "iv_rmse_vp", "<=", 0.15),
    ("A2", "99th-percentile implied-vol error <= 0.60 vol pts", "iv_p99_vp", "<=", 0.60),
    ("A3", "Surrogate RMSE <= 0.25 x flat-vol baseline RMSE", "ratio_vs_flat", "<=", 0.25),
    ("A4", "Surrogate/GBM RMSE ratio: upper end of paired-bootstrap 95% CI < 0.5", "ratio_vs_gbm_ci_hi", "<", 0.5),
    ("A5", "Delta relative RMSE vs exact <= 2%", "delta_rel_rmse", "<=", 0.02),
    ("A6", "Monte Carlo (QE, CRN bumps) needs >= 100x the surrogate's wall-clock per contract to match its delta and vega error", "greek_vs_mc", ">=", 100.0),
    ("A7", "Surrogate >= 20x faster than the exact quadrature pricer (same CPU)", "speedup_vs_exact_full", ">=", 20.0),
    ("A8", "Surface calibration: surrogate surface error <= 0.5 vol pts and >= 3x faster than exact", "calib", "==", 1.0),
    ("A9", "Real-ETF-parameter test RMSE <= 0.30 vol pts", "etf_rmse_vp", "<=", 0.30),
    ("A10", "Seed-to-seed std of RMSE <= 25% of its mean", "seed_cv", "<=", 0.25),
]

_CMP = {"<=": lambda a, b: a <= b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b}


def metrics_from_results(r: dict) -> dict:
    m = {}
    m["iv_rmse_vp"] = r["accuracy"]["median_rmse_vp"]
    m["iv_p99_vp"] = r["accuracy"]["primary"]["surrogate"]["iv_vp"]["p99"]
    m["ratio_vs_flat"] = r["accuracy"]["primary"]["boot_vs_flat"]["ratio"]
    m["ratio_vs_gbm_ci_hi"] = r["accuracy"]["primary"]["boot_vs_gbm"]["ci95"][1]
    g = r["greeks"]
    m["delta_rel_rmse"] = g["surrogate"]["delta"]
    m["greek_vs_mc"] = min(g["mc_time_to_match_ratio"]["delta"], g["mc_time_to_match_ratio"]["vega_v0"])
    m["speedup_vs_exact_full"] = r["speed"]["speedup_vs_exact_full"]
    c = r["calibration"]
    m["calib"] = float(c["median_surface_err_surrogate_vp"] <= 0.5 and c["speedup_median"] >= 3.0)
    m["etf_rmse_vp"] = r["etf"]["surrogate"]["iv_vp"]["rmse"]
    m["seed_cv"] = r["accuracy"]["seed_cv"]
    return m


def evaluate_gate(results: dict) -> dict:
    m = metrics_from_results(results)
    rows = []
    for cid, desc, key, cmp, thr in CRITERIA:
        v = m[key]
        rows.append({"id": cid, "description": desc, "value": v, "threshold": thr, "cmp": cmp, "passed": bool(_CMP[cmp](v, thr))})
    return {"rows": rows, "all_passed": all(r["passed"] for r in rows), "n_passed": sum(r["passed"] for r in rows)}

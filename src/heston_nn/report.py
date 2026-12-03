"""results.json -> REPORT.md + figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = {"nn": "#1B7F79", "gbm": "#C77D1E", "flat": "#7A7F87"}


def _fmt(v, d=3):
    return f"{v:.{d}f}"


def make_report(results_json: str | Path, out_dir: str | Path | None = None) -> Path:
    results_json = Path(results_json)
    R = json.loads(results_json.read_text())
    out = Path(out_dir) if out_dir else results_json.parent
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    A, P = R["accuracy"], R["accuracy"]["primary"]

    # fig 1: error by regime
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, g in zip(axes, ("T", "|z|", "xi", "Feller")):
        names = list(P["regimes"][g].keys())
        x = np.arange(len(names))
        for j, (key, lab, col) in enumerate((("regimes", "Surrogate", C["nn"]), ("regimes_gbm", "Grad. boosting", C["gbm"]),
                                             ("regimes_flat", "Flat-vol BS", C["flat"]))):
            ax.bar(x + (j - 1) * 0.27, [P[key][g][n]["rmse_vp"] for n in names], 0.27, color=col, label=lab)
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_title(g, fontsize=10)
    axes[0].set_ylabel("implied-vol RMSE (vol pts, log)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "error_by_regime.png", dpi=150); plt.close(fig)

    # fig 2: training curves
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for s, v in R["training"].items():
        if s == "primary_seed":
            continue
        ax.plot(range(1, len(v["val_curve"]) + 1), v["val_curve"], label=f"seed {s}")
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("validation RMSE (vol pts)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "training_curves.png", dpi=150); plt.close(fig)

    # fig 3: Greek errors
    G = R["greeks"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ks = ["price", "delta", "gamma", "vega_v0"]
    x = np.arange(len(ks))
    ax.bar(x - 0.2, [100 * G["surrogate_on_mc_subset"][k] for k in ks], 0.4, color=C["nn"], label="Surrogate (autograd)")
    ax.bar(x + 0.2, [100 * G["mc"][k] for k in ks], 0.4, color=C["gbm"], label=f"Monte Carlo ({G['mc_paths']:,} paths, CRN bumps)")
    ax.set_xticks(x); ax.set_xticklabels(["price", "delta", "gamma", "vega (v0)"]); ax.set_yscale("log")
    ax.set_ylabel("relative RMSE vs exact (%)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "greeks.png", dpi=150); plt.close(fig)

    gate = R["gate"]
    S, Fv = R["speed"], R["greeks"]
    cal = R["calibration"]
    et, oo = R["etf"], R["ood"]
    L = []
    L += [f"# Heston neural surrogate - results ({R['profile']['name']} profile)", "",
          f"Gate: **{'PASSED' if gate['all_passed'] else 'NOT PASSED'}** ({gate['n_passed']}/{len(gate['rows'])} criteria). "
          f"Total run time {R['total_seconds']/60:.1f} min on {R['env']['threads']} CPU threads "
          f"(torch {R['env']['torch']}, numpy {R['env']['numpy']}).", "",
          "## Acceptance gate (pre-registered thresholds)", "", "| ID | Criterion | Result | Threshold | Pass |", "|---|---|---|---|---|"]
    for r in gate["rows"]:
        L.append(f"| {r['id']} | {r['description']} | {r['value']:.4g} | {r['cmp']} {r['threshold']} | {'yes' if r['passed'] else 'NO'} |")
    sv, fl, gb = (P[k]["iv_vp"] for k in ("surrogate", "flat_bs", "gbm"))
    L += ["", "## Accuracy on {:,} unseen in-domain contracts (exact Heston labels)".format(R["data"]["n_test"]), "",
          "| Model | IV RMSE (vp) | IV MAE | IV p99 | IV max | median price rel. err | price RMSE (bp of forward) |", "|---|---|---|---|---|---|---|"]
    for name, k in (("Neural surrogate", "surrogate"), ("Gradient boosting (same data)", "gbm"), ("Flat average-variance BS", "flat_bs")):
        v, pr = P[k]["iv_vp"], P[k]["price"]
        L.append(f"| {name} | {_fmt(v['rmse'])} | {_fmt(v['mae'])} | {_fmt(v['p99'])} | {_fmt(v['max'])} | {100*pr['median_rel']:.2f}% | {_fmt(pr['abs_rmse_bp_of_forward'],2)} |")
    L += ["", f"Surrogate/GBM RMSE ratio {_fmt(P['boot_vs_gbm']['ratio'])} (paired-bootstrap 95% CI {_fmt(P['boot_vs_gbm']['ci95'][0])}-{_fmt(P['boot_vs_gbm']['ci95'][1])}); "
          f"surrogate/flat ratio {_fmt(P['boot_vs_flat']['ratio'],4)}. 1 vol pt = 0.01 absolute implied vol.",
          "", "Seeds: " + ", ".join(f"seed {s}: {_fmt(v['rmse'],4)} vp" for s, v in A["per_seed"].items()) + f" (CV {100*A['seed_cv']:.1f}%). "
          "The reported model is the seed with best *validation* error; the gate uses the median over seeds.",
          "", "![regimes](figures/error_by_regime.png)", "", "## Greeks (exact reference: central differences of the exact pricer)", "",
          f"Relative RMSE over {R['profile']['n_greek_points']} random contracts (surrogate) and "
          f"the first {R['profile']['n_mc_points']} of them (Monte Carlo):", "", "| | price | delta | gamma | vega (dV/dv0) |", "|---|---|---|---|---|",
          "| Surrogate, all points | " + " | ".join(f"{100*Fv['surrogate'][k]:.2f}%" for k in ("price", "delta", "gamma", "vega_v0")) + " |",
          "| Surrogate, MC subset | " + " | ".join(f"{100*Fv['surrogate_on_mc_subset'][k]:.2f}%" for k in ("price", "delta", "gamma", "vega_v0")) + " |",
          f"| Monte Carlo {Fv['mc_paths']:,} paths | " + " | ".join(f"{100*Fv['mc'][k]:.2f}%" for k in ("price", "delta", "gamma", "vega_v0")) + " |",
          "", f"Monte Carlo costs {Fv['mc_seconds_per_point']:.2f} s per contract; the surrogate {1e6*Fv['surrogate_seconds_per_point']:.0f} microseconds. "
          f"To match the surrogate's delta error MC needs about {Fv['mc_time_to_match_ratio']['delta']:.0f}x its wall-clock. "
          "The surrogate is deterministic, so it has zero run-to-run variance; MC delta varies by "
          f"{100*Fv['mc_seed_to_seed_rel_std']['delta']:.2f}% (relative std over 6 seeds), gamma {100*Fv['mc_seed_to_seed_rel_std']['gamma']:.1f}%, vega {100*Fv['mc_seed_to_seed_rel_std']['vega_v0']:.1f}%.",
          "", "**Weak spot:** gamma. The surrogate's gamma error is dominated by a few short-maturity near-the-money contracts where the true "
          "gamma is very large; over all contracts it is " + f"{100*Fv['surrogate']['gamma']:.0f}%" + ". Do not use it as a gamma engine without a Sobolev-loss retrain.",
          "", "![greeks](figures/greeks.png)", "", "## Speed (same machine, CPU only)", "",
          f"- Surrogate implied vols: {S['surrogate_iv_per_s']:,.0f}/s; with price + delta + gamma + vega by autograd: {S['surrogate_price_and_greeks_per_s']:,.0f}/s.",
          f"- Exact quadrature (this repo, full accuracy): {S['exact_full_per_s']:,.0f}/s -> surrogate {S['speedup_vs_exact_full']:.0f}x faster.",
          f"- Exact quadrature, fast mode ({S['fast_quadrature_rmse_vp']:.3f} vp error): {S['exact_fast_per_s']:,.0f}/s -> surrogate {S['speedup_vs_exact_fast']:.0f}x faster.",
          "", "## Calibration (synthetic chains, known truth, 0.25 vp noise)", "",
          f"Median surface error vs the noise-free truth: surrogate {_fmt(cal['median_surface_err_surrogate_vp'])} vp, exact pricer {_fmt(cal['median_surface_err_exact_vp'])} vp. "
          f"Median calibration time: surrogate {cal['median_seconds_surrogate']:.2f}s, exact {cal['median_seconds_exact']:.2f}s ({cal['speedup_median']:.1f}x). "
          f"({len(cal['chains'])} chains; identical optimiser, starts and bounds.) The speed-up is modest because the exact reference already uses the fast quadrature.",
          "", "## Robustness", "",
          f"- Real-ETF parameters ({et['n_param_sets']} estimates; {100*et['fraction_estimates_inside_training_box']:.0f}% of raw estimates fall inside the training box, the rest are clipped to it): "
          f"surrogate RMSE {_fmt(et['surrogate']['iv_vp']['rmse'])} vp (GBM {_fmt(et['gbm']['iv_vp']['rmse'])}, flat {_fmt(et['flat_bs']['iv_vp']['rmse'])}). "
          "Realistic parameters sit in the easier part of the box, so this is better than the uniform-box number; it is a sanity check, not a market test.",
          f"- Out of domain (box widened 1.3x, {oo['n']:,} contracts outside the training box): surrogate {_fmt(oo['surrogate']['rmse'])} vp vs GBM {_fmt(oo['gbm']['rmse'])} vp. Accuracy degrades outside the training box, as expected - the surrogate must not be used there.",
          f"- No-arbitrage: negative butterfly density at {100*R['arbitrage']['butterfly_negative_density_fraction']:.2f}% of {R['arbitrage']['n_butterfly']} contracts; calendar-spread violations {100*R['arbitrage']['calendar_violation_fraction']:.2f}% of {R['arbitrage']['n_calendar']} pairs. These are diagnostics, not constraints imposed in training.",
          "", "## Reproducibility", "", "Dataset fingerprints (SHA-256 of the labels): " + ", ".join(f"{k}={v[:12]}" for k, v in R["data"]["fingerprints"].items()) + ". "
          "Weights hashes: " + ", ".join(f"seed {s}={v['weights_hash']}" for s, v in R["training"].items() if s != "primary_seed") + ".",
          "", "![training](figures/training_curves.png)", ""]
    path = out / "REPORT.md"
    path.write_text("\n".join(L))
    return path

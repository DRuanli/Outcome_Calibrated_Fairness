#!/usr/bin/env python3
"""
Empirical checks of the assumptions behind Theorems 1, 3 and 4, and
the Bayes-optimal comparison (S1 Appendix tables), on held-out
(evaluation) scores of repeat 0 from 03_train_and_audit.py.

Checks per model
----------------
A2(1)  MLR in the highest-burden group a*: likelihood ratio over
       quantile bins, number of decreasing steps and the largest
       decrease, at tolerances 0, 0.05, 0.10.
A3     the same for every group.
A2(2)  score concordance F_{a*}(v) <= F(v) for all v: largest violation
       sup_v [F_{a*}(v) - F(v)] (<= 0 means it holds) and the condition
       actually used in the proof of Theorem 1, rho_{a*}^U > rho_bar,
       i.e. F_{a*}(t^U) < F(t^U) at the unmitigated threshold.
A4     within-group accuracy slope Acc'_a(rho_bar), by central finite
       difference of within-group accuracy in the selection rate, and
       whether it is non-decreasing in pi_a.
Bayes  per-group accuracy-maximising selection rate rho_a^Bayes next to
       rho_bar (parity) and c*pi_a (OCF).

Usage
-----
    python 07_theory_checks.py --data data/brfss_2024_clean.parquet \\
        --results-dir results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _shared import TARGET, available_models, load_analytic
from ocf.theory import bayes_optimal_rate, verify_mlr


def within_acc(s: np.ndarray, y: np.ndarray, rho: float) -> float:
    if rho <= 0:
        return float(np.mean(y == 0))
    if rho >= 1:
        return float(np.mean(y == 1))
    t = np.quantile(s, 1 - rho)
    return float(np.mean((s >= t).astype(int) == y))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="./data/brfss_2024_clean.parquet")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n-bins", type=int, default=20)
    ap.add_argument("--tolerances", nargs="+", type=float, default=[0.0, 0.05, 0.10])
    ap.add_argument("--fd-step", type=float, default=0.02)
    ap.add_argument("--protected", default="race_eth")
    ap.add_argument("--sample-frac", type=float, default=1.0)
    args = ap.parse_args()

    res = Path(args.results_dir)
    df = load_analytic(args.data, args.protected, args.sample_frac)
    y_all = df[TARGET].astype(int).to_numpy()
    a_all = df[args.protected].astype(str).to_numpy()
    groups = sorted(np.unique(a_all))

    mlr_rows, conc_rows, a4_rows, bayes_rows = [], [], [], []
    for model in available_models(args.models):
        path = res / f"scores_{model}.parquet"
        if not path.exists():
            continue
        sc = pd.read_parquet(path)
        ev = sc[(sc["repeat"] == 0) & (sc["role"] == 1)]
        ids, s = ev["row_id"].to_numpy(), ev["score"].to_numpy(float)
        y, a = y_all[ids], a_all[ids]
        pi = {g: float(y[a == g].mean()) for g in groups}
        share = {g: float(np.mean(a == g)) for g in groups}
        rho_bar = float(y.mean())
        pi_bar = sum(share[g] * pi[g] for g in groups)
        c = rho_bar / pi_bar
        a_star = max(groups, key=pi.get)

        for tol in args.tolerances:
            for g, r in verify_mlr(s, a, y, n_bins=args.n_bins, tolerance=tol).items():
                mlr_rows.append({"model": model, "group": g, "is_a_star": g == a_star,
                                 "tolerance": tol, "mlr_holds": r["mlr_holds"],
                                 "n_violations": r["n_violations"],
                                 "max_decrease": r["max_decrease"],
                                 "n_bins": len(r["lr_values"])})

        grid = np.quantile(s, np.linspace(0.001, 0.999, 999))
        F_all = np.searchsorted(np.sort(s), grid, side="right") / len(s)
        s_star = np.sort(s[a == a_star])
        F_star = np.searchsorted(s_star, grid, side="right") / len(s_star)
        t_u = np.quantile(s, 1 - rho_bar)
        conc_rows.append({
            "model": model, "a_star": a_star,
            "sup_F_astar_minus_F": float(np.max(F_star - F_all)),
            "share_of_grid_violated": float(np.mean(F_star > F_all + 1e-12)),
            "rho_bar": rho_bar,
            "rho_astar_unmitigated": float(np.mean(s[a == a_star] >= t_u)),
            "theorem1_condition_holds": bool(np.mean(s[a == a_star] >= t_u) > rho_bar),
        })

        h = args.fd_step
        slopes = {}
        for g in groups:
            m = a == g
            slopes[g] = (within_acc(s[m], y[m], rho_bar + h) -
                         within_acc(s[m], y[m], rho_bar - h)) / (2 * h)
        order = sorted(groups, key=pi.get)
        sl = [slopes[g] for g in order]
        nondecr = bool(all(b >= a_ for a_, b in zip(sl, sl[1:])))
        rho_sp = spearmanr([pi[g] for g in order], sl).statistic
        for g in groups:
            a4_rows.append({"model": model, "group": g, "pi": pi[g],
                            "acc_slope_at_rho_bar": slopes[g],
                            "assumption4_nondecreasing_all_groups": nondecr,
                            "spearman_pi_slope": rho_sp})
            t_b, r_b = bayes_optimal_rate(s[a == g], y[a == g])
            bayes_rows.append({"model": model, "group": g, "n": int((a == g).sum()),
                               "pi": pi[g], "rho_parity": rho_bar,
                               "rho_ocf": min(1.0, c * pi[g]), "rho_bayes": r_b,
                               "threshold_bayes": t_b})
        print(f"[{model}] a*={a_star}  concordance sup={conc_rows[-1]['sup_F_astar_minus_F']:+.4f}"
              f"  Thm1 cond={conc_rows[-1]['theorem1_condition_holds']}"
              f"  A4 nondecreasing={nondecr} (Spearman {rho_sp:+.2f})")

    pd.DataFrame(mlr_rows).to_csv(res / "theory_mlr.csv", index=False)
    pd.DataFrame(conc_rows).to_csv(res / "theory_concordance.csv", index=False)
    pd.DataFrame(a4_rows).to_csv(res / "theory_assumption4.csv", index=False)
    pd.DataFrame(bayes_rows).to_csv(res / "theory_bayes_rates.csv", index=False)
    mlr = pd.DataFrame(mlr_rows)
    if len(mlr):
        print("\nMLR holds (share of groups) by model and tolerance:")
        print(mlr.groupby(["model", "tolerance"])["mlr_holds"].mean().unstack().round(2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Bootstrap confidence intervals (Table 3, Fig 2) for the cross-fitted
decisions produced by 03_train_and_audit.py.

What is resampled
-----------------
The pooled out-of-fold decisions of one repeat are held fixed and the
evaluation units are resampled: PSUs within strata (``_STSTR``/``_PSU``)
when the design variables are present, otherwise rows within Census
region. Replicate b uses ``numpy.random.default_rng(seed + b)``.
Variability from re-training the models is shown separately by the
spread across outer folds and repeats in ``summary.csv``.

Outputs
-------
bootstrap_<model>_raw.csv        metrics per replicate (b = -1: point estimate)
bootstrap_<model>_summary.csv    point estimate and 95% percentile CI
bootstrap_<model>_contrasts.csv  OCF minus each comparator and DP/EO/Calibration
                                 minus Unmitigated (all group TPRs), with CI and
                                 two-sided bootstrap p (floor 2/(B+1))

Usage
-----
    python 04_bootstrap_audit.py --data data/brfss_2024_clean.parquet \\
        --results-dir results --model XGBoost --n-bootstrap 1000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _shared import PSU, STRATA, TARGET, WEIGHT, load_analytic
from ocf.evaluation import bootstrap_fixed_predictions, bootstrap_p_value, percentile_ci

CONTRAST_METRICS = ["accuracy", "selection_rate", "TPR_overall", "TPR_range", "DPD",
                    "OCF_violation"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="./data/brfss_2024_clean.parquet")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--model", default="XGBoost")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--protected", default="race_eth")
    ap.add_argument("--weighted", action="store_true",
                    help="survey-weighted fit and metrics (uses preds_<model>_weighted.parquet; requires _LLCPWT)")
    ap.add_argument("--sample-frac", type=float, default=1.0,
                    help="must equal the value used in 03")
    args = ap.parse_args()

    res = Path(args.results_dir)
    df = load_analytic(args.data, args.protected, args.sample_frac)
    # Weighted analysis: decisions from post-processors fitted with survey
    # weights (03 writes them separately), evaluated with survey weights.
    ppath = res / f"preds_{args.model}{'_weighted' if args.weighted else ''}.parquet"
    if not ppath.exists():
        raise SystemExit(f"{ppath} not found; run 03_train_and_audit.py first")
    preds = pd.read_parquet(ppath)
    preds = preds[preds["repeat"] == args.repeat]
    ids = preds["row_id"].to_numpy()
    methods = [c for c in preds.columns if c not in ("repeat", "row_id")]

    y = df[TARGET].astype(int).to_numpy()[ids]
    a = df[args.protected].astype(str).to_numpy()[ids]
    w = df[WEIGHT].to_numpy(float)[ids] if args.weighted else None
    if STRATA in df.columns and PSU in df.columns:
        strata, psu, design = df[STRATA].to_numpy()[ids], df[PSU].to_numpy()[ids], "PSU within _STSTR"
    else:
        strata, psu, design = df["region"].astype(str).to_numpy()[ids], None, "rows within region"
    groups = sorted(np.unique(a))
    high = max(groups, key=lambda g: y[a == g].mean())
    print(f"[bootstrap] {args.model}: n={len(ids):,}, B={args.n_bootstrap}, "
          f"design={design}, weighted={args.weighted}, high-burden={high}")

    rows = bootstrap_fixed_predictions(
        {m: preds[m].to_numpy() for m in methods}, y, a, groups,
        n_bootstrap=args.n_bootstrap, seed=args.seed, sample_weight=w,
        strata=strata, psu=psu)
    raw = pd.DataFrame(rows)
    tag = f"{args.model}{'_weighted' if args.weighted else ''}"
    raw.to_csv(res / f"bootstrap_{tag}_raw.csv", index=False)

    metric_cols = [c for c in raw.columns if c not in ("method", "bootstrap_id")]
    point = raw[raw["bootstrap_id"] == -1].set_index("method")
    reps = raw[raw["bootstrap_id"] >= 0]
    summ = []
    for m in methods:
        rm = reps[reps["method"] == m]
        for c in metric_cols:
            lo, hi = percentile_ci(rm[c].to_numpy())
            summ.append({"method": m, "metric": c, "estimate": point.loc[m, c],
                         "ci_low": lo, "ci_high": hi})
    pd.DataFrame(summ).to_csv(res / f"bootstrap_{tag}_summary.csv", index=False)

    contrast_metrics = CONTRAST_METRICS + [f"TPR_{g}" for g in groups] + \
        [f"rho_{high}", f"NNS_{high}"]
    contrast_metrics = [c for c in dict.fromkeys(contrast_metrics) if c in raw.columns]
    wide = {m: reps[reps["method"] == m].set_index("bootstrap_id") for m in methods}
    pairs = [("OCF", m) for m in methods if m != "OCF"] if "OCF" in methods else []
    pairs += [(m, "Unmitigated") for m in ("DP", "EO", "Calibration")
              if m in methods and "Unmitigated" in methods]
    con = []
    for lhs, rhs in pairs:
        for c in contrast_metrics:
            d = (wide[lhs][c] - wide[rhs][c]).to_numpy()
            lo, hi = percentile_ci(d)
            con.append({"contrast": f"{lhs} - {rhs}", "metric": c,
                        "estimate": point.loc[lhs, c] - point.loc[rhs, c],
                        "ci_low": lo, "ci_high": hi, "p_boot": bootstrap_p_value(d),
                        "B": len(d)})
    con = pd.DataFrame(con)
    con.to_csv(res / f"bootstrap_{tag}_contrasts.csv", index=False)
    if len(con):
        print(con[con["metric"].isin(["accuracy", f"TPR_{high}", "TPR_range"])]
              .round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

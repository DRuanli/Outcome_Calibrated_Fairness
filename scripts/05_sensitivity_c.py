#!/usr/bin/env python3
"""
Sensitivity to the screening multiplier c (Fig S1), cross-fitted.

For each c, OCF targets rho_a = c * pi_a and every comparator
(Unmitigated, DP, Calibration) is given the SAME aggregate budget
c * pi_bar, so accuracy and TPR differences at each c are budget-matched.
EO has no budget parameter and is reported at its own rate.

Re-uses scores_<model>.parquet written by 03 (no re-training).

Usage
-----
    python 05_sensitivity_c.py --data data/brfss_2024_clean.parquet \\
        --results-dir results --model XGBoost --c-min 0.5 --c-max 1.5 --n-c 21
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _shared import TARGET, cross_fitted_audit, load_analytic, pooled_metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="./data/brfss_2024_clean.parquet")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--model", default="XGBoost")
    ap.add_argument("--c-min", type=float, default=0.5)
    ap.add_argument("--c-max", type=float, default=1.5)
    ap.add_argument("--n-c", type=int, default=21)
    ap.add_argument("--protected", default="race_eth")
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--sample-frac", type=float, default=1.0)
    args = ap.parse_args()

    res = Path(args.results_dir)
    df = load_analytic(args.data, args.protected, args.sample_frac)
    scores = pd.read_parquet(res / f"scores_{args.model}.parquet")
    methods = ("Unmitigated", "DP", "Calibration", "OCF")
    out = []
    for c in np.linspace(args.c_min, args.c_max, args.n_c):
        _, preds, order = cross_fitted_audit(df, scores, protected=args.protected,
                                             weighted=args.weighted, methods=methods,
                                             ocf_c=float(c))
        pm = pooled_metrics(df, preds, order, protected=args.protected,
                            weighted=args.weighted)
        pm["c"] = round(float(c), 4)
        out.append(pm)
    out = pd.concat(out, ignore_index=True)
    out["model"] = args.model
    tag = f"{args.model}{'_weighted' if args.weighted else ''}"
    out.to_csv(res / f"sensitivity_c_{tag}.csv", index=False)

    a = df[args.protected].to_numpy()
    y = df[TARGET].to_numpy()
    high = max(np.unique(a), key=lambda g: y[a == g].mean())
    piv = out[out["repeat"] == 0].pivot_table(index="c", columns="method",
                                              values=["accuracy", f"TPR_{high}"])
    print(piv.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
External base rates and label-bias analysis (Reviewer 2.1), cross-fitted.

BRFSS measures whether a respondent was ever tested, not HIV need, so
OCF fitted on BRFSS labels can reproduce past testing patterns. This
script replaces the per-group base rate used by OCF with an external,
label-independent burden measure and interpolates between the two:

    pi_a(lambda) = (1 - lambda) * pi_a^BRFSS + lambda * pi_a^ext-implied

where pi_a^ext-implied rescales the external rates r_a so that their
population-weighted mean equals the BRFSS aggregate (the screening
budget is held fixed at the BRFSS base rate). lambda = 0 is the
original OCF; lambda = 1 allocates purely in proportion to the external
burden. All quantities that depend on BRFSS labels are taken from the
fitting part of each outer fold.

External rates come from a CSV (``--external``) with columns
``group, rate, source``; ``rate`` may be on any scale (e.g., diagnoses
per 100,000), only ratios matter. Groups missing from the CSV stop the
script. See ``data/external_base_rates_TEMPLATE.csv``.

Outputs
-------
external_lambda_<model>[_<tag>].csv   per lambda: allocation by group, TPR and
                              accuracy against BRFSS labels, mean over folds

Usage
-----
    python 08_external_base_rates.py --data data/brfss_2024_clean.parquet \\
        --results-dir results --model XGBoost \\
        --external data/external_base_rates_cdc_2023.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _shared import TARGET, WEIGHT, iter_folds, load_analytic
from ocf.evaluation import evaluate_cross_fitted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="./data/brfss_2024_clean.parquet")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--model", default="XGBoost")
    ap.add_argument("--external", required=True)
    ap.add_argument("--n-lambda", type=int, default=11)
    ap.add_argument("--protected", default="race_eth")
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--tag", default="",
                    help="suffix for the output file, e.g. 'nhopi' for a variant external file")
    args = ap.parse_args()

    res = Path(args.results_dir)
    df = load_analytic(args.data, args.protected, args.sample_frac)
    y = df[TARGET].astype(int).to_numpy()
    a = df[args.protected].astype(str).to_numpy()
    w = df[WEIGHT].to_numpy(float) if args.weighted else np.ones(len(y))
    groups = sorted(np.unique(a))

    ext = pd.read_csv(args.external, comment="#")
    ext = ext.dropna(subset=["rate"])
    r = dict(zip(ext["group"].astype(str), ext["rate"].astype(float)))
    missing = [g for g in groups if g not in r]
    if missing:
        raise SystemExit(f"external rates missing for {missing}; fill {args.external}")
    print("[external] relative to White_NH:" if "White_NH" in r else "[external]",
          {g: round(r[g] / r.get("White_NH", 1.0), 2) for g in groups})

    scores = pd.read_parquet(res / f"scores_{args.model}.parquet")
    scores = scores[scores["repeat"] == 0]
    rows = []
    for lam in np.linspace(0, 1, args.n_lambda):
        for rep, k, fid, fs, eid, es in iter_folds(scores):
            yf, af, wf = y[fid], a[fid], w[fid]
            share = {g: wf[af == g].sum() / wf.sum() for g in groups}
            pi_b = {g: np.average(yf[af == g], weights=wf[af == g]) for g in groups}
            agg = sum(share[g] * pi_b[g] for g in groups)
            scale = agg / sum(share[g] * r[g] for g in groups)
            pi_x = {g: scale * r[g] for g in groups}
            pi_l = {g: (1 - lam) * pi_b[g] + lam * pi_x[g] for g in groups}
            out = evaluate_cross_fitted(
                fs, yf, af, es, y[eid], a[eid], groups,
                w_fit=wf if args.weighted else None,
                w_eval=w[eid] if args.weighted else None,
                methods=("OCF",), ocf_pi=pi_l, budget=agg)
            row = out["rows"][0]
            row.update(lam=round(float(lam), 3), fold=k,
                       **{f"pi_used_{g}": pi_l[g] for g in groups})
            rows.append(row)
    det = pd.DataFrame(rows)
    num = [c for c in det.columns if c not in ("method", "lam", "fold")
           and pd.api.types.is_numeric_dtype(det[c])]
    summ = det.groupby("lam")[num].mean().reset_index()
    tag = f"{args.model}{'_weighted' if args.weighted else ''}{'_' + args.tag if args.tag else ''}"
    summ.to_csv(res / f"external_lambda_{tag}.csv", index=False)
    show = ["lam", "accuracy", "selection_rate"] + [f"rho_{g}" for g in groups] + \
           [f"TPR_{g}" for g in groups]
    print(summ[show].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

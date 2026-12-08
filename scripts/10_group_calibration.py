#!/usr/bin/env python3
"""
Group-specific calibration of the original (pre-post-processing) scores.

Uses the held-out outer-fold scores written by 03 (role == 1), so every
score is evaluated on data its model did not see. Per model and group:
observed rate, mean predicted score, calibration-in-the-large (observed
minus expected), calibration intercept and slope (logistic recalibration
of y on logit(score)), expected calibration error over 10 equal-count
bins, and the observed/expected ratio. Optionally survey-weighted.

Output: group_calibration.csv and group_calibration_bins.csv (reliability
curve points for S figure) in --results-dir.

Usage
-----
    python 10_group_calibration.py --data data/brfss_2024_clean.parquet --results-dir results_2024
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from _shared import TARGET, WEIGHT, available_models, load_analytic


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calib_stats(y, s, w, n_bins=10):
    w = np.ones_like(s) if w is None else w
    obs, exp = np.average(y, weights=w), np.average(s, weights=w)
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(_logit(s).reshape(-1, 1), y, sample_weight=w)
    edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2)
    bins, ece = [], 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        ob, ex, wb = np.average(y[m], weights=w[m]), np.average(s[m], weights=w[m]), w[m].sum()
        ece += wb * abs(ob - ex)
        bins.append({"bin": b, "n": int(m.sum()), "mean_score": ex, "observed": ob})
    return {"n": int(len(y)), "observed": obs, "expected": exp, "citl": obs - exp,
            "oe_ratio": obs / exp, "cal_intercept": float(lr.intercept_[0]),
            "cal_slope": float(lr.coef_[0, 0]), "ece": ece / w.sum()}, bins


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="./data/brfss_2024_clean.parquet")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--protected", default="race_eth")
    ap.add_argument("--sample-frac", type=float, default=1.0)
    args = ap.parse_args()

    res = Path(args.results_dir)
    df = load_analytic(args.data, args.protected, args.sample_frac)
    y_all = df[TARGET].astype(int).to_numpy()
    a_all = df[args.protected].astype(str).to_numpy()
    w_all = df[WEIGHT].to_numpy(float) if WEIGHT in df.columns else None

    rows, bin_rows = [], []
    for model in available_models(args.models):
        p = res / f"scores_{model}.parquet"
        if not p.exists():
            continue
        sc = pd.read_parquet(p)
        sc = sc[(sc["role"] == 1) & (sc["repeat"] == 0)]
        ids, s = sc["row_id"].to_numpy(), sc["score"].to_numpy(float)
        y, a = y_all[ids], a_all[ids]
        for weighted in ([False, True] if w_all is not None else [False]):
            w = w_all[ids] if weighted else None
            for g in ["Overall"] + sorted(np.unique(a)):
                m = np.ones(len(y), bool) if g == "Overall" else (a == g)
                st, bins = calib_stats(y[m], s[m], None if w is None else w[m])
                rows.append({"model": model, "weighted": weighted, "group": g, **st})
                for b in bins:
                    bin_rows.append({"model": model, "weighted": weighted, "group": g, **b})
    out = pd.DataFrame(rows)
    out.to_csv(res / "group_calibration.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(res / "group_calibration_bins.csv", index=False)
    print(out[~out["weighted"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

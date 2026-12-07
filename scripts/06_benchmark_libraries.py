#!/usr/bin/env python3
"""
Benchmark against third-party fairness methods (Table 4), cross-fitted.

Every method sees exactly the same outer folds as 03_train_and_audit.py
(repeat 0) and is evaluated only on the held-out outer fold.

Methods
-------
ocf: Unmitigated, DP, EO, Calibration, OCF
    from scores_<model>.parquet (fitting scores = inner out-of-fold).
fairlearn ThresholdOptimizer (DP and EO constraints)
    fitted on the same inner out-of-fold scores (prefit pass-through
    estimator), objective = accuracy (the library default). Fairlearn
    chooses its own operating point, so its screening budget differs
    from the matched budget of the ocf rows; the selection rate is
    reported in every row and differences in TPR must be read together
    with it.
fairlearn ExponentiatedGradient (DP), logistic regression base learner
    (in-processing; trained on the outer-training portion). Optional,
    slow on the full sample (--with-expgrad).
Reweighing (Kamiran and Calders, 2012) + logistic regression
    instance weights P(A)P(Y)/P(A,Y); decisions at the matched budget
    using inner out-of-fold scores, and at the 0.5 default.

All metric rows are computed by ``ocf.evaluation.metrics_row``; they are
cross-checked against ``fairlearn.metrics`` for DPD and EOD.

Usage
-----
    python 06_benchmark_libraries.py --data data/brfss_2024_clean.parquet \\
        --results-dir results --model XGBoost
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from _shared import PREDICTORS, TARGET, iter_folds, load_analytic, make_preprocessor
from ocf.evaluation import evaluate_cross_fitted, metrics_row
from ocf.postprocess import _quantile_threshold


class ScorePassThrough(BaseEstimator, ClassifierMixin):
    """Pre-fitted estimator whose input is the risk score itself."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        s = np.asarray(X, dtype=float).ravel()
        return np.column_stack([1 - s, s])

    def predict(self, X):
        return (np.asarray(X, dtype=float).ravel() >= 0.5).astype(int)


def reweighing_weights(y: np.ndarray, a: np.ndarray) -> np.ndarray:
    w = np.empty(len(y))
    for g in np.unique(a):
        for v in (0, 1):
            m = (a == g) & (y == v)
            if m.any():
                w[m] = (np.mean(a == g) * np.mean(y == v)) / np.mean(m)
    return w


def lr_pipe(seed: int) -> Pipeline:
    return Pipeline([("pre", make_preprocessor()),
                     ("clf", LogisticRegression(max_iter=1000, random_state=seed))])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="./data/brfss_2024_clean.parquet")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--model", default="XGBoost")
    ap.add_argument("--protected", default="race_eth")
    ap.add_argument("--with-expgrad", action="store_true")
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample-frac", type=float, default=1.0)
    args = ap.parse_args()

    res = Path(args.results_dir)
    df = load_analytic(args.data, args.protected, args.sample_frac)
    X = df[PREDICTORS]
    y = df[TARGET].astype(int).to_numpy()
    a = df[args.protected].astype(str).to_numpy()
    groups = sorted(np.unique(a))
    scores = pd.read_parquet(res / f"scores_{args.model}.parquet")
    scores = scores[scores["repeat"] == 0]

    try:
        from fairlearn.postprocessing import ThresholdOptimizer
        from fairlearn.reductions import DemographicParity, ExponentiatedGradient
        from fairlearn.metrics import (demographic_parity_difference as fl_dpd,
                                       equalized_odds_difference as fl_eod)
        have_fl = True
    except ImportError:
        print("[fairlearn] not installed: fairlearn rows skipped")
        have_fl = False

    rows, checks = [], []
    for r, k, fid, fs, eid, es in iter_folds(scores):
        print(f"  fold {k}")
        yf, af, ye, ae = y[fid], a[fid], y[eid], a[eid]
        budget = float(yf.mean())

        out = evaluate_cross_fitted(fs, yf, af, es, ye, ae, groups, seed=args.seed + k)
        for row in out["rows"]:
            rows.append(row | {"library": "ocf", "fold": k})
        if have_fl:
            for m in ("DP", "OCF"):
                yh = out["preds"][m]
                checks.append({"fold": k, "method": m,
                               "DPD_ocf": metrics_row(m, yh, ye, ae, groups)["DPD"],
                               "DPD_fairlearn": fl_dpd(ye, yh, sensitive_features=ae),
                               "EOD_ocf": metrics_row(m, yh, ye, ae, groups)["EOD"],
                               "EOD_fairlearn": fl_eod(ye, yh, sensitive_features=ae)})

        if have_fl:
            for cons, name in (("demographic_parity", "ThresholdOptimizer(DP)"),
                               ("equalized_odds", "ThresholdOptimizer(EO)")):
                to = ThresholdOptimizer(estimator=ScorePassThrough().fit(None),
                                        constraints=cons, objective="accuracy_score",
                                        prefit=True, predict_method="predict_proba")
                to.fit(fs.reshape(-1, 1), yf, sensitive_features=af)
                yh = np.asarray(to.predict(es.reshape(-1, 1), sensitive_features=ae,
                                           random_state=args.seed + k)).astype(int)
                rows.append(metrics_row(name, yh, ye, ae, groups) |
                            {"library": "fairlearn", "fold": k})
            if args.with_expgrad:
                eg = ExponentiatedGradient(lr_pipe(args.seed), constraints=DemographicParity(),
                                           sample_weight_name="clf__sample_weight")
                eg.fit(X.iloc[fid], yf, sensitive_features=af)
                yh = np.asarray(eg.predict(X.iloc[eid], random_state=args.seed + k)).astype(int)
                rows.append(metrics_row("ExponentiatedGradient(DP)+LR", yh, ye, ae, groups) |
                            {"library": "fairlearn", "fold": k})

        # Reweighing + LR, inner out-of-fold scores for a matched budget
        w_f = reweighing_weights(yf, af)
        inner = StratifiedKFold(args.inner_folds, shuffle=True, random_state=args.seed + k)
        s_fit = np.empty(len(fid))
        for itr, iva in inner.split(X.iloc[fid], yf):
            p = lr_pipe(args.seed).fit(X.iloc[fid[itr]], yf[itr], clf__sample_weight=w_f[itr])
            s_fit[iva] = p.predict_proba(X.iloc[fid[iva]])[:, 1]
        p = lr_pipe(args.seed).fit(X.iloc[fid], yf, clf__sample_weight=w_f)
        s_ev = p.predict_proba(X.iloc[eid])[:, 1]
        t = _quantile_threshold(s_fit, budget)
        rows.append(metrics_row("Reweighing+LR (matched budget)", (s_ev >= t).astype(int),
                                ye, ae, groups) | {"library": "reweighing", "fold": k})
        rows.append(metrics_row("Reweighing+LR (t=0.5)", (s_ev >= 0.5).astype(int),
                                ye, ae, groups) | {"library": "reweighing", "fold": k})

    det = pd.DataFrame(rows)
    det["model"] = args.model
    det.to_csv(res / f"benchmark_{args.model}_folds.csv", index=False)
    num = [c for c in det.columns if c not in ("method", "library", "model", "fold")
           and pd.api.types.is_numeric_dtype(det[c])]
    summ = det.groupby(["library", "method"])[num].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ.reset_index().to_csv(res / f"benchmark_{args.model}.csv", index=False)
    if checks:
        ck = pd.DataFrame(checks)
        ck.to_csv(res / f"benchmark_{args.model}_metric_crosscheck.csv", index=False)
        diff = max((ck["DPD_ocf"] - ck["DPD_fairlearn"]).abs().max(),
                   (ck["EOD_ocf"] - ck["EOD_fairlearn"]).abs().max())
        print(f"[cross-check] max |ocf - fairlearn| for DPD/EOD: {diff:.2e}")
    high = max(groups, key=lambda g: y[a == g].mean())
    show = ["library", "method", "selection_rate_mean", "accuracy_mean",
            f"rho_{high}_mean", f"TPR_{high}_mean", "TPR_range_mean", "DPD_mean"]
    print(summ.reset_index()[show].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

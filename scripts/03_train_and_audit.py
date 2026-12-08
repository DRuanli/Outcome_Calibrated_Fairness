#!/usr/bin/env python3
"""
Main experiment (Tables 2-3): nested cross-fitted audit of five
post-processing conditions on four classifiers.

Protocol: see ``scripts/_shared.py``. Post-processors are fitted on
inner out-of-fold scores of the outer-training portion and evaluated on
the held-out outer fold. Unmitigated, DP, Calibration and OCF share the
same screening budget (the base rate of the fitting data); EO's budget
is whatever its LP solution implies and is reported.

Outputs (in --out-dir)
----------------------
scores_<model>.parquet   long-form fitting/evaluation scores (re-used by 04-09)
preds_<model>.parquet    pooled out-of-fold decisions per repeat (unweighted fit)
preds_<model>_weighted.parquet  same, post-processors fitted with survey weights
fold_metrics.csv         one row per model x method x repeat x fold x weighting
pooled_metrics.csv       metrics of pooled out-of-fold decisions per repeat
summary.csv              mean and SD over folds and repeats
headline_table.csv       key columns for the highest-burden group
discrimination.csv       AUROC and Brier score per fold (evaluation scores)

Usage
-----
    python 03_train_and_audit.py --data data/brfss_2024_clean.parquet \\
        --out-dir results --outer-folds 5 --inner-folds 5 --repeats 1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from _shared import (TARGET, PREDICTORS, available_models, cross_fitted_audit,
                     iter_folds, load_analytic, nested_cross_fit_scores,
                     pooled_metrics, summarize)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="./data/brfss_2024_clean.parquet")
    ap.add_argument("--out-dir", default="./results")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--outer-folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--protected", default="race_eth", choices=["race_eth", "msm"])
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--reuse-scores", action="store_true",
                    help="skip training when scores_<model>.parquet exists")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_analytic(args.data, args.protected, args.sample_frac, args.seed)
    print(f"[data] {args.data}: n={len(df):,}, predictors={len(PREDICTORS)}")
    a = df[args.protected].to_numpy()
    y = df[TARGET].astype(int).to_numpy()
    for g in sorted(np.unique(a)):
        print(f"   {g:12s} n={int((a == g).sum()):8,d}  pi={y[a == g].mean():.4f}")
    weighted_runs = [False] + ([True] if "_LLCPWT" in df.columns else [])

    fold_rows, pooled_rows, disc_rows = [], [], []
    for model in available_models(args.models):
        t0 = time.time()
        spath = out / f"scores_{model}.parquet"
        if args.reuse_scores and spath.exists():
            scores = pd.read_parquet(spath)
            print(f"[{model}] reusing {spath}")
        else:
            print(f"[{model}] nested cross-fitting ...")
            scores = nested_cross_fit_scores(
                df, model, outer_folds=args.outer_folds, inner_folds=args.inner_folds,
                repeats=args.repeats, base_seed=args.seed)
            scores.to_parquet(spath, index=False)
        for r, k, _, _, eid, es in iter_folds(scores):
            disc_rows.append({"model": model, "repeat": r, "fold": k,
                              "auroc": roc_auc_score(y[eid], es),
                              "brier": brier_score_loss(y[eid], es)})
        pred_frames = {False: [], True: []}
        for weighted in weighted_runs:
            rows, preds, order = cross_fitted_audit(
                df, scores, protected=args.protected, weighted=weighted, seed=args.seed)
            legacy, _, _ = cross_fitted_audit(
                df, scores, protected=args.protected, weighted=weighted,
                methods=("Calibration",), calibration_mode="fixed0.5", seed=args.seed)
            legacy["method"] = "Calibration_t0.5"
            rows = pd.concat([rows, legacy], ignore_index=True)
            rows["model"] = model
            fold_rows.append(rows)
            pm = pooled_metrics(df, preds, order, protected=args.protected, weighted=weighted)
            pm["model"] = model
            pooled_rows.append(pm)
            for r in preds:
                fr = pd.DataFrame({"repeat": r, "row_id": order[r]})
                for m, yh in preds[r].items():
                    fr[m] = yh.astype(np.int8)
                pred_frames[weighted].append(fr)
        for weighted, frames in pred_frames.items():
            if frames:
                name = f"preds_{model}{'_weighted' if weighted else ''}.parquet"
                pd.concat(frames, ignore_index=True).to_parquet(out / name, index=False)
        print(f"[{model}] done in {time.time() - t0:.0f}s")

    folds = pd.concat(fold_rows, ignore_index=True)
    folds.to_csv(out / "fold_metrics.csv", index=False)
    pooled = pd.concat(pooled_rows, ignore_index=True)
    pooled.to_csv(out / "pooled_metrics.csv", index=False)
    summary = summarize(folds)
    summary.to_csv(out / "summary.csv", index=False)
    disc = pd.DataFrame(disc_rows)
    disc.to_csv(out / "discrimination.csv", index=False)

    groups = sorted(np.unique(a))
    high = max(groups, key=lambda g: y[a == g].mean())
    cols = ["model", "method", "weighted", "accuracy_mean", "selection_rate_mean",
            f"rho_{high}_mean", f"TPR_{high}_mean", f"NNS_{high}_mean",
            "TPR_range_mean", "DPD_mean", "EOD_mean", "OCF_violation_mean"]
    head = summary[[c for c in cols if c in summary.columns]]
    head.to_csv(out / "headline_table.csv", index=False)
    with open(out / "run_config.json", "w") as fh:
        json.dump(vars(args) | {"high_burden_group": high,
                                "n": int(len(df)), "groups": groups}, fh, indent=2)
    print("\nHeadline (unweighted, mean over folds):")
    print(head[~head["weighted"]].round(4).to_string(index=False))
    print("\nAUROC by model:")
    print(disc.groupby("model")["auroc"].agg(["mean", "std"]).round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

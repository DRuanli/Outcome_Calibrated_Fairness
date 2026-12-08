#!/usr/bin/env python3
"""
Figures for the revised manuscript, written as PLOS ONE-ready TIFF files
(300 dpi, LZW) plus PNG previews. Every figure is drawn only from CSV
files written by scripts 03-08, so figures and tables cannot diverge.

Fig 1  per-group selection rate and TPR by method (cross-fitted, pooled
       out-of-fold), with bootstrap 95% CIs, for one classifier
Fig 2  accuracy and highest-burden TPR against the screening multiplier c,
       all methods at matched budgets
Fig 3  allocation by group as base rates move from BRFSS testing rates
       (lambda = 0) to CDC diagnosis rates (lambda = 1)

Usage
-----
    python 09_figures.py --results-dir results --model XGBoost --out-dir figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

METHODS = ["Unmitigated", "DP", "EO", "Calibration", "OCF"]
COLORS = {"Unmitigated": "#7f7f7f", "DP": "#1f77b4", "EO": "#9467bd",
          "Calibration": "#2ca02c", "OCF": "#d62728"}


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"  wrote {out / name}.tif")


def fig_groups(res: Path, model: str, out: Path) -> None:
    p = res / f"bootstrap_{model}_summary.csv"
    if not p.exists():
        p = res / f"bootstrap_{model}_weighted_summary.csv"
    if not p.exists():
        print(f"  skip Fig1: {p} missing")
        return
    s = pd.read_csv(p)
    pis = s[s["metric"].str.startswith("pi_")].groupby("metric")["estimate"].first()
    groups = [m.split("_", 1)[1] for m in pis.sort_values(ascending=False).index]  # by base rate
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6), sharey=False)
    for ax, kind in zip(axes, ["rho", "TPR"]):
        for i, m in enumerate([m for m in METHODS if m in set(s["method"])]):
            sub = s[(s["method"] == m) & s["metric"].isin([f"{kind}_{g}" for g in groups])]
            sub = sub.set_index("metric").loc[[f"{kind}_{g}" for g in groups]]
            x = [j + (i - 2) * 0.15 for j in range(len(groups))]
            ax.errorbar(x, sub["estimate"], yerr=[sub["estimate"] - sub["ci_low"],
                        sub["ci_high"] - sub["estimate"]], fmt="o", ms=3,
                        color=COLORS[m], label=m, capsize=2)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g.replace("_NH", "") for g in groups], rotation=30, fontsize=8)
        ax.set_ylabel("Selection rate" if kind == "rho" else "True positive rate")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out, "Fig1")


def fig_c(res: Path, model: str, out: Path) -> None:
    p = res / f"sensitivity_c_{model}.csv"
    if not p.exists():
        print(f"  skip Fig2: {p} missing")
        return
    s = pd.read_csv(p)
    s = s[s["repeat"] == 0]
    tpr_cols = [c for c in s.columns if c.startswith("pi_")]
    high = max(tpr_cols, key=lambda c: s[c].mean()).split("_", 1)[1]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for m, g in s.groupby("method"):
        axes[0].plot(g["c"], g["accuracy"], color=COLORS.get(m, "k"), label=m)
        axes[1].plot(g["c"], g[f"TPR_{high}"], color=COLORS.get(m, "k"), label=m)
    axes[0].set_xlabel("Screening multiplier c (budget = c x base rate)")
    axes[1].set_xlabel("Screening multiplier c")
    axes[0].set_ylabel("Accuracy")
    axes[1].set_ylabel(f"TPR, {high.replace('_NH', ' NH')}")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out, "Fig2")


def fig_lambda(res: Path, model: str, out: Path) -> None:
    p = res / f"external_lambda_{model}.csv"
    if not p.exists():
        print(f"  skip Fig3: {p} missing")
        return
    s = pd.read_csv(p)
    groups = [c[4:] for c in s.columns if c.startswith("rho_")]
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    for g in groups:
        ax.plot(s["lam"], s[f"rho_{g}"], marker="o", ms=3, label=g.replace("_NH", ""))
    ax.set_xlabel("lambda (0 = BRFSS testing rate, 1 = CDC diagnosis rate)")
    ax.set_ylabel("Selection rate under OCF")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out, "Fig3")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--model", default="XGBoost")
    ap.add_argument("--out-dir", default="./figures")
    args = ap.parse_args()
    res, out = Path(args.results_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_groups(res, args.model, out)
    fig_c(res, args.model, out)
    fig_lambda(res, args.model, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

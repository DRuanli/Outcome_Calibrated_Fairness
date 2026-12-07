#!/usr/bin/env python3
"""
NHANES 2017-2018 HIV serostatus by race/ethnicity (Table 1, descriptive),
and its correlation with BRFSS testing rates.

Revision notes
--------------
* Only DEMO_J and HIV_J are needed; the sexual-behaviour file (SXQ_J),
  which returned HTTP 404 and stopped the original script, is no longer
  used.
* Case counts are reported for every group, with exact (Clopper-Pearson)
  95% CIs, plus survey-weighted prevalence (WTMEC2YR, SDMVSTRA/SDMVPSU,
  Taylor linearisation). The Black/Asian prevalence ratio is reported
  with a Katz log CI; it rests on very few cases and is descriptive only.
* With ``--brfss``, Pearson and Spearman correlations between BRFSS
  testing rates and NHANES prevalence across the matched groups are
  computed with an exact permutation p-value (all orderings).

Usage
-----
    python validate_nhanes.py --data-dir ./data --out-dir ./results_nhanes \\
        --brfss ./data/brfss_2024_clean.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.stats import beta, pearsonr, spearmanr

from _survey import group_table

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{f}.xpt"
FILES = ["DEMO_J", "HIV_J"]
RACE = {1: "Hispanic", 2: "Hispanic", 3: "White_NH", 4: "Black_NH",
        6: "Asian_NH", 7: "Other_NH"}


def fetch(data_dir: Path) -> dict[str, Path]:
    out = {}
    log = data_dir / "download_log.json"
    items = json.loads(log.read_text()) if log.exists() else []
    for f in FILES:
        dest = data_dir / f"{f}.XPT"
        source = "manual"
        if not dest.exists():
            url = BASE.format(f=f)
            print(f"Downloading {url}")
            req = Request(url, headers={"User-Agent": "Mozilla/5.0 (research download)"})
            with urlopen(req, timeout=300) as resp:
                dest.write_bytes(resp.read())
            source = "script"
        if dest.read_bytes()[:6] != b"HEADER":
            raise SystemExit(f"{dest} is not an XPT file (download it manually)")
        when = (datetime.now(timezone.utc) if source == "script"
                else datetime.fromtimestamp(dest.stat().st_mtime, timezone.utc))
        items.append({"dataset": f"NHANES 2017-2018 {f}", "url": BASE.format(f=f),
                      "source": source, "accessed_utc": when.strftime("%Y-%m-%d"),
                      "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()})
        out[f] = dest
    log.write_text(json.dumps(items, indent=2))
    return out


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def ratio_katz(k1, n1, k2, n2) -> tuple[float, float, float]:
    if min(k1, k2) == 0:
        return float("nan"), float("nan"), float("nan")
    r = (k1 / n1) / (k2 / n2)
    se = np.sqrt(1 / k1 - 1 / n1 + 1 / k2 - 1 / n2)
    return r, float(r * np.exp(-1.96 * se)), float(r * np.exp(1.96 * se))


def exact_perm_p(x, y, stat) -> float:
    obs = abs(stat(x, y))
    perms = list(itertools.permutations(y))
    return float(np.mean([abs(stat(x, p)) >= obs - 1e-12 for p in perms]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out-dir", default="./results_nhanes")
    ap.add_argument("--brfss", default=None, help="BRFSS analytic parquet for correlation")
    args = ap.parse_args()
    data_dir, out = Path(args.data_dir), Path(args.out_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    p = fetch(data_dir)
    demo = pd.read_sas(p["DEMO_J"], format="xport").rename(columns=str.upper)
    hiv = pd.read_sas(p["HIV_J"], format="xport").rename(columns=str.upper)
    df = demo.merge(hiv, on="SEQN", how="inner")
    s = pd.to_numeric(df["LBXHIVC"], errors="coerce")
    df["hiv_positive"] = np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan))
    df["race_eth"] = pd.to_numeric(df["RIDRETH3"], errors="coerce").map(RACE)
    df = df.dropna(subset=["hiv_positive", "race_eth"])
    df = df[df["WTMEC2YR"] > 0].reset_index(drop=True)
    print(f"NHANES analytic n = {len(df):,} (ages {int(df['RIDAGEYR'].min())}-"
          f"{int(df['RIDAGEYR'].max())})")

    tab = group_table(df, "hiv_positive", "race_eth", "WTMEC2YR", "SDMVSTRA", "SDMVPSU")
    cases = df.groupby("race_eth")["hiv_positive"].sum().astype(int)
    tab["cases"] = [int(df["hiv_positive"].sum()) if g == "Overall" else int(cases.get(g, 0))
                    for g in tab["group"]]
    cps = [clopper_pearson(k, n) for k, n in zip(tab["cases"], tab["n"])]
    tab["exact_ci_low"] = [c[0] for c in cps]
    tab["exact_ci_high"] = [c[1] for c in cps]
    tab.to_csv(out / "nhanes_base_rates.csv", index=False)
    print(tab[["group", "n", "cases", "rate_unweighted", "exact_ci_low", "exact_ci_high",
               "rate_weighted", "se"]].round(4).to_string(index=False))

    t = tab.set_index("group")
    r, lo, hi = ratio_katz(t.loc["Black_NH", "cases"], t.loc["Black_NH", "n"],
                           t.loc["Asian_NH", "cases"], t.loc["Asian_NH", "n"])
    ratio = {"ratio": "Black_NH / Asian_NH (unweighted)", "estimate": r,
             "ci_low": lo, "ci_high": hi,
             "cases_black": int(t.loc["Black_NH", "cases"]),
             "cases_asian": int(t.loc["Asian_NH", "cases"])}
    pd.DataFrame([ratio]).to_csv(out / "nhanes_ratio.csv", index=False)
    print(f"\nBlack/Asian prevalence ratio {r:.2f} (95% CI {lo:.2f}-{hi:.2f}), "
          f"based on {ratio['cases_black']} and {ratio['cases_asian']} cases")

    if args.brfss:
        b = pd.read_parquet(args.brfss)
        bw = b.groupby("race_eth", observed=True).apply(
            lambda g: np.average(g["hiv_tested_ever"], weights=g["_LLCPWT"])
            if "_LLCPWT" in g else g["hiv_tested_ever"].mean())
        groups = [g for g in t.index if g != "Overall" and g in bw.index]
        rows = []
        for label, col in (("weighted", "rate_weighted"), ("unweighted", "rate_unweighted")):
            x = [float(bw[g]) for g in groups]
            yv = [float(t.loc[g, col]) for g in groups]
            rows.append({"nhanes_rates": label, "groups": ";".join(groups), "k": len(groups),
                         "pearson_r": pearsonr(x, yv).statistic,
                         "pearson_perm_p": exact_perm_p(x, yv, lambda u, v: pearsonr(u, v).statistic),
                         "spearman_rho": spearmanr(x, yv).statistic,
                         "spearman_perm_p": exact_perm_p(x, yv, lambda u, v: spearmanr(u, v).statistic)})
        cor = pd.DataFrame(rows)
        cor.to_csv(out / "nhanes_brfss_correlation.csv", index=False)
        print("\nCorrelation across groups (BRFSS weighted testing rate vs NHANES):")
        print(cor.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

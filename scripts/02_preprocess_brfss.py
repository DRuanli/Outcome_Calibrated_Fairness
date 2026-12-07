#!/usr/bin/env python3
"""
Preprocess a BRFSS LLCP XPT file (2023 or 2024) into the analytic file.

Revision notes (PLOS ONE R1)
----------------------------
* One common 15-predictor set is used for every year (10 numeric +
  5 categorical, listed in ``PREDICTORS``). Variables renamed between
  years are mapped explicitly (2023 ``_HLTHPL1`` -> 2024 ``_HLTHPL2``;
  2023 ``_RFDRHV8`` -> 2024 ``_RFDRHV9``). Physical activity
  (``_PA150R4``) is asked only in odd years and is therefore dropped.
* The script STOPS if any source variable is missing or has a value
  code outside the documented set, instead of silently dropping the
  predictor (the original code fitted 2024 models with 13 predictors).
* Fixed coding errors in the original script:
  - ``_AGEG5YR`` code 7 is 50-54 years; it was binned into "35-49".
  - ``DIABETE4`` code 2 ("yes, only during pregnancy") was coded as
    "no diabetes" and code 3 ("no") as missing; now 1 -> 1 and
    2/3/4 -> 0.
  - Territories (Guam, Puerto Rico, US Virgin Islands) had no region
    and were silently imputed; they now form region "Territory".
* Survey design variables ``_LLCPWT``, ``_STSTR`` and ``_PSU`` are kept.
* A sample-flow table (overall and by race/ethnicity) is written next to
  the output so exclusions can be reported.

Usage
-----
    python 02_preprocess_brfss.py --year 2024 --data-dir ./data \\
        --out ./data/brfss_2024_clean.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "hiv_tested_ever"
PROTECTED = "race_eth"

NUMERIC_PREDICTORS = [
    "male", "has_insurance", "regular_provider", "cost_barrier",
    "binge_drink", "current_smoker", "heavy_drink", "gen_health",
    "diabetes", "metro",
]
CATEGORICAL_PREDICTORS = ["age_group", "education", "income", "marital", "region"]
PREDICTORS = NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS  # 15
DESIGN = ["_LLCPWT", "_STSTR", "_PSU"]

# source variable candidates (first present wins) and allowed codes
# (NaN always allowed: item not asked / blank).
SOURCES: dict[str, tuple[list[str], set[float]]] = {
    "target":           (["HIVTST7", "HIVTST6"], {1, 2, 7, 9}),
    "race":             (["_IMPRACE"], {1, 2, 3, 4, 5, 6}),
    "sex":              (["SEXVAR", "_SEX"], {1, 2}),
    "age":              (["_AGEG5YR"], set(range(1, 15))),
    "education":        (["EDUCA"], {1, 2, 3, 4, 5, 6, 9}),
    "income":           (["INCOME3", "INCOME2"], set(range(1, 12)) | {77, 99}),
    "marital":          (["MARITAL"], {1, 2, 3, 4, 5, 6, 9}),
    "state":            (["_STATE"], None),
    "metro":            (["_METSTAT"], {1, 2}),
    "insurance":        (["_HLTHPL1", "_HLTHPL2"], {1, 2, 9}),
    "provider":         (["PERSDOC3"], {1, 2, 3, 7, 9}),
    "cost":             (["MEDCOST1"], {1, 2, 7, 9}),
    "binge":            (["_RFBING6"], {1, 2, 9}),
    "smoke":            (["_RFSMOK3"], {1, 2, 9}),
    "heavy":            (["_RFDRHV8", "_RFDRHV9"], {1, 2, 9}),
    "genhlth":          (["GENHLTH"], {1, 2, 3, 4, 5, 7, 9}),
    "diabetes":         (["DIABETE4"], {1, 2, 3, 4, 7, 9}),
    "weight":           (["_LLCPWT"], None),
    "strata":           (["_STSTR"], None),
    "psu":              (["_PSU"], None),
}
OPTIONAL = {"somale": ["SOMALE"]}

SOUTH = {1, 5, 10, 11, 12, 13, 21, 22, 24, 28, 37, 40, 45, 47, 48, 51, 54}
NORTHEAST = {9, 23, 25, 33, 34, 36, 42, 44, 50}
MIDWEST = {17, 18, 19, 20, 26, 27, 29, 31, 38, 39, 46, 55}
WEST = {2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56}
TERRITORY = {66, 72, 78}


class SourceError(RuntimeError):
    pass


def resolve_sources(raw: pd.DataFrame) -> dict[str, str]:
    """Pick the source column for every concept; stop if any is missing."""
    chosen: dict[str, str] = {}
    problems: list[str] = []
    for key, (cands, allowed) in SOURCES.items():
        col = next((c for c in cands if c in raw.columns), None)
        if col is None:
            problems.append(f"{key}: none of {cands} present")
            continue
        if allowed is not None:
            s = pd.to_numeric(raw[col], errors="coerce").dropna()
            bad = sorted(set(np.unique(s)) - allowed)
            if bad:
                problems.append(f"{key} ({col}): unexpected codes {bad[:10]}")
        chosen[key] = col
    if problems:
        raise SourceError("Source variable problems:\n  " + "\n  ".join(problems))
    for key, cands in OPTIONAL.items():
        col = next((c for c in cands if c in raw.columns), None)
        if col is not None:
            chosen[key] = col
    return chosen


def _num(x: pd.Series) -> pd.Series:
    return pd.to_numeric(x, errors="coerce")


def yes_no(x: pd.Series, yes=(1,), no=(2,)) -> pd.Series:
    s = _num(x)
    out = pd.Series(np.nan, index=s.index, dtype=float)
    out[s.isin(yes)] = 1.0
    out[s.isin(no)] = 0.0
    return out


def calc_flag(x: pd.Series) -> pd.Series:
    """BRFSS calculated risk-factor flags: 1 = No, 2 = Yes, 9 = missing."""
    return yes_no(x, yes=(2,), no=(1,))


def age_group(x: pd.Series) -> pd.Categorical:
    s = _num(x)
    out = pd.Series(np.nan, index=s.index, dtype=object)
    out[s == 1] = "18-24"            # 18-24
    out[s.isin([2, 3])] = "25-34"    # 25-29, 30-34
    out[s.isin([4, 5, 6])] = "35-49"  # 35-39, 40-44, 45-49
    out[s.isin(range(7, 14))] = "50+"  # 50-54 ... 80+
    return pd.Categorical(out, categories=["18-24", "25-34", "35-49", "50+"], ordered=True)


def education(x: pd.Series) -> pd.Categorical:
    s = _num(x)
    out = pd.Series(np.nan, index=s.index, dtype=object)
    out[s.isin([1, 2, 3])] = "lt_HS"
    out[s == 4] = "HS_grad"
    out[s == 5] = "some_college"
    out[s == 6] = "college_grad"
    return pd.Categorical(out, categories=["lt_HS", "HS_grad", "some_college", "college_grad"], ordered=True)


def income(x: pd.Series) -> pd.Categorical:
    s = _num(x)
    out = pd.Series(np.nan, index=s.index, dtype=object)
    out[s.isin([1, 2, 3, 4])] = "lt_25k"
    out[s.isin([5, 6])] = "25_50k"
    out[s.isin([7, 8])] = "50_100k"
    out[s.isin([9, 10, 11])] = "ge_100k"
    return pd.Categorical(out, categories=["lt_25k", "25_50k", "50_100k", "ge_100k"], ordered=True)


def marital(x: pd.Series) -> pd.Categorical:
    m = {1: "Married", 2: "Divorced", 3: "Widowed", 4: "Separated",
         5: "Never_married", 6: "Unmarried_couple"}
    return _num(x).map(m).astype("category")


def race_eth(x: pd.Series) -> pd.Categorical:
    m = {1: "White_NH", 2: "Black_NH", 3: "Asian_NH", 4: "AIAN_NH",
         5: "Hispanic", 6: "Other_NH"}
    return _num(x).map(m).astype("category")


def region(x: pd.Series) -> pd.Categorical:
    s = _num(x)
    out = pd.Series(np.nan, index=s.index, dtype=object)
    out[s.isin(SOUTH)] = "South"
    out[s.isin(NORTHEAST)] = "Northeast"
    out[s.isin(MIDWEST)] = "Midwest"
    out[s.isin(WEST)] = "West"
    out[s.isin(TERRITORY)] = "Territory"
    return pd.Categorical(out, categories=["South", "Northeast", "Midwest", "West", "Territory"])


def build(raw: pd.DataFrame, src: dict[str, str]) -> pd.DataFrame:
    df = pd.DataFrame(index=raw.index)
    df[TARGET] = yes_no(raw[src["target"]])
    df[PROTECTED] = race_eth(raw[src["race"]])
    df["male"] = yes_no(raw[src["sex"]], yes=(1,), no=(2,))
    df["age_group"] = age_group(raw[src["age"]])
    df["education"] = education(raw[src["education"]])
    df["income"] = income(raw[src["income"]])
    df["marital"] = marital(raw[src["marital"]])
    df["region"] = region(raw[src["state"]])
    df["state_fips"] = _num(raw[src["state"]])
    df["metro"] = yes_no(raw[src["metro"]], yes=(1,), no=(2,))
    df["has_insurance"] = yes_no(raw[src["insurance"]], yes=(1,), no=(2,))
    df["regular_provider"] = yes_no(raw[src["provider"]], yes=(1, 2), no=(3,))
    df["cost_barrier"] = yes_no(raw[src["cost"]])
    df["binge_drink"] = calc_flag(raw[src["binge"]])
    df["current_smoker"] = calc_flag(raw[src["smoke"]])
    df["heavy_drink"] = calc_flag(raw[src["heavy"]])
    g = _num(raw[src["genhlth"]])
    df["gen_health"] = g.where(g.between(1, 5), np.nan).astype(float)
    df["diabetes"] = yes_no(raw[src["diabetes"]], yes=(1,), no=(2, 3, 4))
    if "somale" in src:
        sex = _num(raw[src["sex"]])
        so = _num(raw[src["somale"]])
        msm = pd.Series(np.nan, index=raw.index, dtype=float)
        msm[(sex == 1) & so.isin([1, 3])] = 1.0
        msm[(sex == 1) & (so == 2)] = 0.0
        df["msm"] = msm
    df["_LLCPWT"] = _num(raw[src["weight"]])
    df["_STSTR"] = _num(raw[src["strata"]])
    df["_PSU"] = _num(raw[src["psu"]])
    return df


def sample_flow(df_all: pd.DataFrame) -> pd.DataFrame:
    """Counts at each exclusion step, overall and by race/ethnicity."""
    steps = []
    s0 = df_all
    s1 = s0[s0[TARGET].notna()]
    s2 = s1[s1[PROTECTED].notna()]
    for label, d in (("raw records", s0), ("HIV-test item answered yes/no", s1),
                     ("race/ethnicity known (analytic sample)", s2)):
        row = {"step": label, "Overall": len(d)}
        for gname, cnt in d[PROTECTED].value_counts(dropna=False).items():
            row[str(gname)] = int(cnt)
        steps.append(row)
    return pd.DataFrame(steps).fillna(0)


def missingness(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in PREDICTORS:
        row = {"predictor": c, "Overall": float(df[c].isna().mean())}
        for g, sub in df.groupby(PROTECTED, observed=True):
            row[str(g)] = float(sub[c].isna().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def preprocess(xpt_path: Path) -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame]:
    print(f"Loading {xpt_path} ...")
    raw = pd.read_sas(xpt_path, format="xport", encoding="latin-1")
    print(f"  raw shape: {raw.shape}")
    src = resolve_sources(raw)
    print("  source variables:", json.dumps(src))
    df_all = build(raw, src)
    flow = sample_flow(df_all)
    df = df_all.dropna(subset=[TARGET, PROTECTED]).reset_index(drop=True)
    missing_design = int(df[DESIGN].isna().any(axis=1).sum())
    if missing_design:
        raise SourceError(f"{missing_design} analytic rows lack weight/strata/PSU")
    return df, src, flow


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2024, choices=[2023, 2024])
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    xpt = data_dir / f"LLCP{args.year}.XPT"
    if not xpt.exists():
        print(f"ERROR: {xpt} not found. Run 01_download_brfss.py --year {args.year}.")
        return 1
    out = Path(args.out or data_dir / f"brfss_{args.year}_clean.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)

    df, src, flow = preprocess(xpt)
    df["survey_year"] = args.year
    df.to_parquet(out, index=False)
    stem = out.with_suffix("")
    flow.to_csv(f"{stem}_sample_flow.csv", index=False)
    missingness(df).to_csv(f"{stem}_missingness.csv", index=False)
    with open(f"{stem}_sources.json", "w") as fh:
        json.dump({"year": args.year, "sources": src, "predictors": PREDICTORS}, fh, indent=2)

    print("\nSample flow:")
    print(flow.to_string(index=False))
    w = df["_LLCPWT"]
    print(f"\nAnalytic n = {len(df):,}; predictors = {len(PREDICTORS)}")
    print("Ever tested (unweighted / weighted) by race/ethnicity:")
    for g, sub in df.groupby(PROTECTED, observed=True):
        uw = sub[TARGET].mean()
        ww = np.average(sub[TARGET], weights=sub["_LLCPWT"])
        print(f"  {g:10s} n={len(sub):7,d}  {uw:.4f}  {ww:.4f}")
    print(f"  Overall            {df[TARGET].mean():.4f}  {np.average(df[TARGET], weights=w):.4f}")
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

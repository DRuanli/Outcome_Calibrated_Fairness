#!/usr/bin/env python3
"""
MEPS 2022 (HC-243) group base rates for Table 1 (revised).

MEPS has no HIV-testing item. The original analysis used ADBLDS42 as a
"blood-test / clinical-lab utilisation" proxy, but in the HC-243
codebook ADBLDS42 is "SAQ 12 MTHS: AT HOME BLOOD STOOL TEST" (a
colorectal-cancer screening kit), and the script kept only code 1
(yes) and code 2 ("no, offered but refused"), dropping code 3 ("no, for
any other reason"). Both problems are corrected here.

Primary MEPS outcome (revised)
------------------------------
``any_office_visit`` = at least one office-based provider visit in 2022
(OBTOTV22 >= 1), adults aged >= 18 (AGE22X, else AGELAST) with a
positive person weight. It is labelled *general healthcare
utilisation*: it is used only to show how the OCF allocation changes
when the base rate measures access to care rather than HIV testing or
HIV burden.

Sensitivity (old item, corrected)
---------------------------------
``home_stool_test`` = ADBLDS42 == 1 vs 2 or 3, among adults who
answered the self-administered questionnaire, weighted by SAQWT22F.

Estimates are survey-weighted with Taylor-linearised standard errors
(strata VARSTR, PSUs VARPSU).

Usage
-----
    python validate_meps.py --data-dir ./data --out-dir ./results_meps
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from _survey import group_table

URL = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h243/h243v9.zip"
RACE = {1: "Hispanic", 2: "White_NH", 3: "Black_NH", 4: "Asian_NH", 5: "Other_NH"}
REQUIRED = ["RACETHX", "AGE22X", "AGELAST", "PERWT22F", "SAQWT22F", "VARSTR",
            "VARPSU", "OBTOTV22", "ADBLDS42"]


def fetch(data_dir: Path) -> Path:
    zip_path = data_dir / "h243v9.zip"
    source = "manual"
    if not zip_path.exists():
        print(f"Downloading {URL}")
        req = Request(URL, headers={"User-Agent": "Mozilla/5.0 (research download)"})
        with urlopen(req, timeout=600) as resp, open(zip_path, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        source = "script"
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".sas7bdat"))
        dest = data_dir / Path(name).name
        if not dest.exists():
            with zf.open(name) as src, open(dest, "wb") as out:
                out.write(src.read())
    h = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    when = (datetime.now(timezone.utc) if source == "script"
            else datetime.fromtimestamp(zip_path.stat().st_mtime, timezone.utc))
    log = data_dir / "download_log.json"
    items = json.loads(log.read_text()) if log.exists() else []
    items.append({"dataset": "MEPS 2022 HC-243", "url": URL, "source": source,
                  "accessed_utc": when.strftime("%Y-%m-%d"), "zip_sha256": h})
    log.write_text(json.dumps(items, indent=2))
    return dest


def build(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.rename(columns=str.upper)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise SystemExit(f"MEPS file lacks {missing}")
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")  # noqa: E731
    age = num("AGE22X").where(num("AGE22X") >= 0, num("AGELAST"))
    df = pd.DataFrame({
        "race_eth": num("RACETHX").map(RACE),
        "age": age,
        "PERWT22F": num("PERWT22F"),
        "SAQWT22F": num("SAQWT22F"),
        "VARSTR": num("VARSTR"),
        "VARPSU": num("VARPSU"),
    })
    ob = num("OBTOTV22")
    bad = sorted(set(ob.dropna().unique()[ob.dropna().unique() < 0]))
    if bad:
        raise SystemExit(f"OBTOTV22 has negative codes {bad}: check the codebook")
    df["any_office_visit"] = (ob >= 1).astype(float)
    st = num("ADBLDS42")
    df["home_stool_test"] = np.where(st == 1, 1.0, np.where(st.isin([2, 3]), 0.0, np.nan))
    df["adblds42_code"] = st
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out-dir", default="./results_meps")
    ap.add_argument("--file", default=None, help="path to h243.sas7bdat (skip download)")
    args = ap.parse_args()
    data_dir, out = Path(args.data_dir), Path(args.out_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    path = Path(args.file) if args.file else fetch(data_dir)
    raw = pd.read_sas(path, format="sas7bdat", encoding="latin-1")
    df = build(raw)

    flow = [("all persons in file", len(df))]
    adults = df[(df["age"] >= 18) & (df["PERWT22F"] > 0) & df["race_eth"].notna()]
    flow.append(("adults >= 18 with positive person weight", len(adults)))
    prim = group_table(adults, "any_office_visit", "race_eth", "PERWT22F", "VARSTR", "VARPSU")
    prim["outcome"] = "any office-based visit 2022 (OBTOTV22 >= 1)"

    saq = adults[(adults["SAQWT22F"] > 0) & adults["home_stool_test"].notna()]
    flow.append(("  of whom SAQ respondents with ADBLDS42 in {1,2,3}", len(saq)))
    sens = group_table(saq, "home_stool_test", "race_eth", "SAQWT22F", "VARSTR", "VARPSU")
    sens["outcome"] = "home blood stool test, 12 months (ADBLDS42 1 vs 2-3)"
    old = df[df["race_eth"].notna() & df["adblds42_code"].isin([1, 2])]
    old_tab = old.groupby("race_eth")["home_stool_test"].agg(["count", "mean"])
    flow.append(("  original analysis (codes 1 vs 2 only, unweighted)", len(old)))

    table = pd.concat([prim, sens], ignore_index=True)
    table.to_csv(out / "meps_base_rates.csv", index=False)
    pd.DataFrame(flow, columns=["step", "n"]).to_csv(out / "meps_sample_flow.csv", index=False)
    old_tab.to_csv(out / "meps_original_coding_reproduction.csv")

    for name, t in (("PRIMARY", prim), ("SENSITIVITY", sens)):
        g = t[t["group"] != "Overall"].set_index("group")["rate_weighted"]
        print(f"\n{name}: {t['outcome'].iloc[0]}")
        print(t.round(4).to_string(index=False))
        print(f"  highest/lowest ratio: {g.max() / g.min():.2f} ({g.idxmax()} / {g.idxmin()})")
    print("\nOriginal coding reproduced (should match n = 1,654, 0.670 overall):")
    print(old_tab.round(4).to_string(), f"\n  overall n={len(old)}, rate={old['home_stool_test'].mean():.4f}")
    print("\nSample flow:")
    for s, n in flow:
        print(f"  {s:55s} {n:7,d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

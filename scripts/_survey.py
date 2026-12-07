"""Design-based estimates of group proportions (Taylor linearisation).

Variance of a weighted proportion p = sum(w y) / sum(w) in a domain, with
PSUs sampled with replacement within strata (the usual approximation
used by SUDAAN/`survey`):

    z_i = w_i * 1[domain] * (y_i - p) / sum_domain(w)
    var(p) = sum_h n_h/(n_h - 1) * sum_j (z_hj - zbar_h)^2

where z_hj is the PSU total of z. Strata with one PSU are skipped
(contribute zero), which matches `survey`'s "certainty" handling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def domain_proportion(y, w, strata, psu, domain) -> tuple[float, float, int]:
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    d = np.asarray(domain, bool)
    wd = w * d
    tot = wd.sum()
    if tot <= 0:
        return float("nan"), float("nan"), 0
    p = float((wd * y).sum() / tot)
    z = wd * (y - p) / tot
    frame = pd.DataFrame({"h": strata, "j": psu, "z": z})
    psu_tot = frame.groupby(["h", "j"], sort=False)["z"].sum().reset_index()
    var = 0.0
    for _, g in psu_tot.groupby("h", sort=False):
        n_h = len(g)
        if n_h < 2:
            continue
        zz = g["z"].to_numpy()
        var += n_h / (n_h - 1) * float(((zz - zz.mean()) ** 2).sum())
    return p, float(np.sqrt(var)), int(d.sum())


def group_table(df: pd.DataFrame, outcome: str, group: str, weight: str,
                strata: str, psu: str) -> pd.DataFrame:
    rows = []
    y = df[outcome].to_numpy(float)
    for g in ["Overall"] + sorted(df[group].dropna().unique()):
        dom = np.ones(len(df), bool) if g == "Overall" else (df[group] == g).to_numpy()
        p, se, n = domain_proportion(y, df[weight], df[strata], df[psu], dom)
        rows.append({"group": g, "n": n, "rate_weighted": p, "se": se,
                     "ci_low": p - 1.96 * se, "ci_high": p + 1.96 * se,
                     "rate_unweighted": float(np.mean(y[dom])) if n else float("nan")})
    return pd.DataFrame(rows)

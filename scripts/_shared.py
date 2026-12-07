"""
Shared pieces of the analysis pipeline (imported by the numbered scripts).

Evaluation protocol (revision R1)
---------------------------------
Nested cross-fitting. For each repeat r (seed = base_seed + r) and each
outer fold k of a stratified K-fold split:

1. Inner K-fold on the outer-training portion gives out-of-fold
   *fitting scores* for every training unit.
2. A model trained on the whole outer-training portion gives
   *evaluation scores* for the held-out outer fold.
3. Every post-processor (thresholds, base rates, calibrators, EO mixing
   rates, the OCF multiplier) is fitted on the fitting scores and labels
   of the training portion only, then applied to the evaluation scores.

So no label of an evaluation unit is used to build the rule that is
evaluated on it, and the fitting scores have the same out-of-sample
distribution as the evaluation scores. Scores are saved in long form so
every post-processing analysis (c sweep, external base rates, label-bias
analysis, theory checks) re-uses them without re-training.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ocf  # noqa: E402
from ocf.evaluation import evaluate_cross_fitted, metrics_row  # noqa: E402

TARGET = "hiv_tested_ever"
NUMERIC = [
    "male", "has_insurance", "regular_provider", "cost_barrier",
    "binge_drink", "current_smoker", "heavy_drink", "gen_health",
    "diabetes", "metro",
]
CATEGORICAL = ["age_group", "education", "income", "marital", "region"]
PREDICTORS = NUMERIC + CATEGORICAL  # 15, identical for every year
WEIGHT, STRATA, PSU = "_LLCPWT", "_STSTR", "_PSU"
MODEL_NAMES = ("LogisticRegression", "RandomForest", "MLP", "XGBoost")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_analytic(path: str | Path, protected: str = "race_eth",
                  sample_frac: float = 1.0, seed: int = 42) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = [c for c in PREDICTORS + [TARGET, protected] if c not in df.columns]
    if missing:
        raise SystemExit(
            f"ERROR: {path} lacks {missing}. Re-run 02_preprocess_brfss.py "
            "(the pipeline no longer drops missing predictors silently)."
        )
    df = df.dropna(subset=[TARGET, protected]).reset_index(drop=True)
    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=seed).reset_index(drop=True)
    df[protected] = df[protected].astype(str)
    return df


def design_arrays(df: pd.DataFrame) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    w = df[WEIGHT].to_numpy(float) if WEIGHT in df.columns else None
    st = df[STRATA].to_numpy() if STRATA in df.columns else None
    ps = df[PSU].to_numpy() if PSU in df.columns else None
    return w, st, ps


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])


def model_factory(name: str, seed: int) -> Callable[[], Pipeline]:
    def build() -> Pipeline:
        if name == "LogisticRegression":
            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
        elif name == "RandomForest":
            clf = RandomForestClassifier(n_estimators=200, max_depth=12,
                                         min_samples_leaf=20, n_jobs=-1,
                                         random_state=seed)
        elif name == "MLP":
            clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200,
                                early_stopping=True, random_state=seed)
        elif name == "XGBoost":
            from xgboost import XGBClassifier
            clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                eval_metric="logloss", random_state=seed,
                                n_jobs=-1, verbosity=0)
        else:
            raise ValueError(name)
        return Pipeline([("pre", make_preprocessor()), ("clf", clf)])
    return build


def available_models(requested: Iterable[str] | None = None) -> list[str]:
    names = list(requested or MODEL_NAMES)
    if "XGBoost" in names:
        try:
            import xgboost  # noqa: F401
        except ImportError:
            print("  [info] xgboost not installed, skipping XGBoost")
            names.remove("XGBoost")
    return names


# ---------------------------------------------------------------------------
# Nested cross-fitting
# ---------------------------------------------------------------------------

def nested_cross_fit_scores(
    df: pd.DataFrame, model_name: str, *, outer_folds: int = 5,
    inner_folds: int = 5, repeats: int = 1, base_seed: int = 42,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Long-form scores: repeat, fold, role (0 = fit, 1 = eval), row_id, score."""
    X = df[PREDICTORS]
    y = df[TARGET].astype(int).to_numpy()
    parts: list[pd.DataFrame] = []
    for r in range(repeats):
        seed = base_seed + r
        build = model_factory(model_name, seed)
        outer = StratifiedKFold(outer_folds, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(outer.split(X, y)):
            fit_scores = np.empty(len(tr))
            inner = StratifiedKFold(inner_folds, shuffle=True,
                                    random_state=seed * 1000 + k)
            for itr, iva in inner.split(X.iloc[tr], y[tr]):
                pipe = build()
                pipe.fit(X.iloc[tr[itr]], y[tr[itr]])
                fit_scores[iva] = pipe.predict_proba(X.iloc[tr[iva]])[:, 1]
            pipe = build()
            pipe.fit(X.iloc[tr], y[tr])
            eval_scores = pipe.predict_proba(X.iloc[te])[:, 1]
            parts.append(pd.DataFrame({
                "repeat": r, "fold": k, "role": 0,
                "row_id": tr.astype(np.int32), "score": fit_scores.astype(np.float32)}))
            parts.append(pd.DataFrame({
                "repeat": r, "fold": k, "role": 1,
                "row_id": te.astype(np.int32), "score": eval_scores.astype(np.float32)}))
            log(f"    {model_name} repeat {r} fold {k}: done")
    return pd.concat(parts, ignore_index=True)


def iter_folds(scores: pd.DataFrame):
    """Yield (repeat, fold, fit_ids, fit_scores, eval_ids, eval_scores)."""
    for (r, k), g in scores.groupby(["repeat", "fold"], sort=True):
        f = g[g["role"] == 0]
        e = g[g["role"] == 1]
        yield (int(r), int(k), f["row_id"].to_numpy(), f["score"].to_numpy(float),
               e["row_id"].to_numpy(), e["score"].to_numpy(float))


def cross_fitted_audit(
    df: pd.DataFrame, scores: pd.DataFrame, *, protected: str = "race_eth",
    weighted: bool = False, methods=None, seed: int = 0, **fit_kwargs: Any,
) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]], dict[int, np.ndarray]]:
    """Run every post-processor fold by fold.

    Returns per-fold metric rows, pooled out-of-fold decisions per repeat
    (``preds[r][method]`` aligned with ``order[r]`` row ids) and the
    row-id order of each repeat.
    """
    y = df[TARGET].astype(int).to_numpy()
    a = df[protected].astype(str).to_numpy()
    w = df[WEIGHT].to_numpy(float) if (weighted and WEIGHT in df.columns) else None
    if weighted and w is None:
        raise SystemExit("weighted analysis requested but _LLCPWT is missing")
    groups = sorted(np.unique(a))
    rows, preds, order = [], {}, {}
    for r, k, fid, fs, eid, es in iter_folds(scores):
        res = evaluate_cross_fitted(
            fs, y[fid], a[fid], es, y[eid], a[eid], groups,
            w_fit=None if w is None else w[fid],
            w_eval=None if w is None else w[eid],
            seed=seed + 100 * r + k, methods=methods, **fit_kwargs)
        for row in res["rows"]:
            row.update(repeat=r, fold=k, weighted=weighted)
            rows.append(row)
        preds.setdefault(r, {})
        order.setdefault(r, [])
        order[r].append(eid)
        for m, yh in res["preds"].items():
            preds[r].setdefault(m, []).append(yh)
    for r in preds:
        order[r] = np.concatenate(order[r])
        for m in preds[r]:
            preds[r][m] = np.concatenate(preds[r][m])
    return pd.DataFrame(rows), preds, order


def pooled_metrics(df: pd.DataFrame, preds, order, *, protected: str = "race_eth",
                   weighted: bool = False) -> pd.DataFrame:
    y = df[TARGET].astype(int).to_numpy()
    a = df[protected].astype(str).to_numpy()
    w = df[WEIGHT].to_numpy(float) if weighted else None
    groups = sorted(np.unique(a))
    rows = []
    for r, pm in preds.items():
        ids = order[r]
        for m, yh in pm.items():
            row = metrics_row(m, yh, y[ids], a[ids], groups,
                              None if w is None else w[ids])
            row.update(repeat=r, weighted=weighted)
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame, by=("model", "method", "weighted")) -> pd.DataFrame:
    by = [b for b in by if b in rows.columns]
    num = [c for c in rows.columns if c not in by and c not in ("repeat", "fold")
           and pd.api.types.is_numeric_dtype(rows[c])]
    g = rows.groupby(by)[num]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    out["n_folds"] = g.size()
    return out.reset_index()

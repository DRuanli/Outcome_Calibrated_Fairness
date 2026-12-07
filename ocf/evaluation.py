"""
ocf.evaluation — multi-method comparison harness.

Two ways to evaluate post-processors:

* :func:`evaluate_cross_fitted` (use this for reported results). The
  post-processors (thresholds, base rates, calibrators, EO mixing
  rates) are fitted on one set of scores — out-of-fold scores of the
  *training* portion — and evaluated on a disjoint evaluation set.
  Nothing estimated from the evaluation labels enters the decision
  rule.
* :func:`evaluate_all` (in-sample diagnostic). Fits and evaluates on the
  same data. Kept for backward compatibility and for unit tests that
  check the algebra of each post-processor; its metrics are optimistic
  (OCF violation is ~0 by construction) and must not be reported as
  out-of-sample performance.

Metrics can be survey-weighted (``sample_weight``). Group-level metrics
include selection rate, TPR, FPR, PPV, base rate and the number needed
to screen (NNS = 1 / PPV).

:func:`bootstrap_fixed_predictions` gives design-based bootstrap CIs for
metrics of *fixed* decisions (e.g., the pooled out-of-fold decisions of a
cross-fitted run), resampling PSUs within strata when design variables
are supplied. :func:`stratified_bootstrap_audit` (refit thresholds in
every replicate, in-sample) is kept for backward compatibility.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ocf.metrics import _optimal_c
from ocf.postprocess import (
    fit_ocf,
    predict_ocf,
    fit_dp,
    predict_dp,
    fit_calibration,
    predict_calibration,
    fit_unmitigated,
    predict_unmitigated,
)
from ocf.eo_hardt import fit_eo_hardt, predict_eo_hardt

ALL_METHODS: tuple[str, ...] = ("Unmitigated", "DP", "EO", "Calibration", "OCF")


# =============================================================================
# Metrics (optionally weighted)
# =============================================================================

def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    s = float(np.sum(w))
    if s <= 0 or len(x) == 0:
        return float("nan")
    return float(np.sum(w * x) / s)


def _spread(vals: Sequence[float]) -> float:
    f = [v for v in vals if np.isfinite(v)]
    if not f:
        return float("nan")
    return float(max(f) - min(f))


def group_metrics(
    y_hat: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    groups: Sequence[Any],
    sample_weight: np.ndarray | None = None,
) -> dict[Any, dict[str, float]]:
    """Per-group rho, TPR, FPR, PPV, NNS, pi and (weighted) n."""
    y_hat = np.asarray(y_hat).astype(int)
    y = np.asarray(y).astype(int)
    a = np.asarray(a)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    out: dict[Any, dict[str, float]] = {}
    for g in groups:
        m = a == g
        yh, yy, ww = y_hat[m], y[m], w[m]
        pos, neg, sel = yy == 1, yy == 0, yh == 1
        ppv = _wmean(yy[sel], ww[sel]) if sel.any() else float("nan")
        out[g] = {
            "n": float(m.sum()),
            "rho": _wmean(yh, ww) if m.any() else float("nan"),
            "TPR": _wmean(yh[pos], ww[pos]) if pos.any() else float("nan"),
            "FPR": _wmean(yh[neg], ww[neg]) if neg.any() else float("nan"),
            "PPV": ppv,
            "NNS": (1.0 / ppv) if np.isfinite(ppv) and ppv > 0 else float("nan"),
            "pi": _wmean(yy, ww) if m.any() else float("nan"),
        }
    return out


def metrics_row(
    method: str,
    y_hat: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    groups: Sequence[Any],
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """All metrics for one decision vector.

    Unweighted values coincide with :mod:`ocf.metrics` (DPD, EOD,
    OCF violation in its normalised L-infinity form).
    """
    y_hat = np.asarray(y_hat).astype(int)
    y = np.asarray(y).astype(int)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    gm = group_metrics(y_hat, y, a, groups, sample_weight)
    rho = np.array([gm[g]["rho"] for g in groups])
    pi = np.array([gm[g]["pi"] for g in groups])
    tpr = [gm[g]["TPR"] for g in groups]
    fpr = [gm[g]["FPR"] for g in groups]

    row: dict[str, Any] = {"method": method}
    row["accuracy"] = _wmean((y_hat == y).astype(float), w)
    row["selection_rate"] = _wmean(y_hat.astype(float), w)
    row["base_rate"] = _wmean(y.astype(float), w)
    pos = y == 1
    row["TPR_overall"] = _wmean(y_hat[pos], w[pos]) if pos.any() else float("nan")
    row["DPD"] = _spread(list(rho))
    row["TPR_range"] = _spread(tpr)
    row["FPR_range"] = _spread(fpr)
    row["EOD"] = (
        float(max(row["TPR_range"], row["FPR_range"]))
        if np.isfinite(row["TPR_range"]) and np.isfinite(row["FPR_range"])
        else float("nan")
    )
    c_star = _optimal_c(rho, pi)
    max_pi = float(np.nanmax(pi)) if np.isfinite(pi).any() else float("nan")
    if np.isfinite(c_star) and max_pi > 0:
        row["OCF_violation"] = float(np.nanmax(np.abs(rho - c_star * pi))) / max_pi
    else:
        row["OCF_violation"] = float("nan")
    ratios = [r / p for r, p in zip(rho, pi) if np.isfinite(r) and p > 0]
    row["OCF_violation_ratio_spread"] = _spread(ratios)
    for g in groups:
        for k, v in gm[g].items():
            row[f"{k}_{g}"] = v
    return row


# Backward-compatible private name used by older scripts
def _row_for_method(method, y_hat, y, a, groups):  # pragma: no cover - shim
    return metrics_row(method, y_hat, y, a, groups)


# =============================================================================
# Fit / predict
# =============================================================================

def fit_methods(
    scores: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    *,
    methods: Sequence[str] | None = None,
    sample_weight: np.ndarray | None = None,
    budget: float | None = None,
    ocf_c: float | None = None,
    ocf_pi: Mapping[Any, float] | None = None,
    calibration_mode: str = "matched",
) -> dict[str, Any]:
    """Fit every requested post-processor on (scores, y, a).

    Parameters
    ----------
    budget : float, optional
        Aggregate screening budget (selection rate) shared by
        Unmitigated, DP, Calibration and (when ``ocf_c`` is None) OCF.
        Default: the (weighted) base rate of ``y``.
    ocf_c : float, optional
        Fixed OCF multiplier (sensitivity analysis). When given, OCF's
        aggregate selection rate is ``c * sum_a w_a pi_a`` and, unless
        ``budget`` is given, every comparator gets that same budget.
    ocf_pi : mapping, optional
        External base rates per group (e.g., surveillance data). When
        given, OCF targets ``rho_a = c * ocf_pi[a]`` with ``c`` chosen
        to meet ``budget`` (or the given ``ocf_c``).
    calibration_mode : {"matched", "fixed0.5"}
        ``matched`` (default) sets the calibrated-score threshold so
        the aggregate selection rate equals ``budget``; ``fixed0.5`` is
        the legacy 0.5 cut-off.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    a = np.asarray(a)
    methods = ALL_METHODS if methods is None else tuple(methods)
    sw = None if sample_weight is None else np.asarray(sample_weight, float)
    if budget is None:
        budget = float(np.mean(y)) if sw is None else float(np.sum(sw * y) / np.sum(sw))
        if ocf_c is not None:
            # matched budget: every comparator screens as many as OCF(c)
            budget = min(1.0, float(ocf_c) * budget)

    fits: dict[str, Any] = {}
    if "Unmitigated" in methods:
        fits["Unmitigated"] = fit_unmitigated(scores, y, target_rate=budget, sample_weight=sw)
    if "DP" in methods:
        fits["DP"] = fit_dp(scores, a, target_rate=budget, sample_weight=sw)
    if "EO" in methods:
        fits["EO"] = fit_eo_hardt(scores, a, y)
    if "Calibration" in methods:
        if calibration_mode == "matched":
            fits["Calibration"] = fit_calibration(scores, a, y, target_rate=budget, sample_weight=sw)
        elif calibration_mode == "fixed0.5":
            fits["Calibration"] = fit_calibration(scores, a, y, threshold=0.5, sample_weight=sw)
        else:
            raise ValueError(f"unknown calibration_mode {calibration_mode!r}")
    if "OCF" in methods:
        if ocf_pi is None:
            fits["OCF"] = fit_ocf(
                scores, a, y, c=ocf_c,
                target_aggregate_rate=None if ocf_c is not None else budget,
                sample_weight=sw,
            )
        else:
            fits["OCF"] = fit_ocf_external(
                scores, a, ocf_pi, c=ocf_c, budget=budget, sample_weight=sw
            )
    return fits


def fit_ocf_external(
    scores: np.ndarray,
    a: np.ndarray,
    pi_external: Mapping[Any, float],
    *,
    c: float | None = None,
    budget: float | None = None,
    sample_weight: np.ndarray | None = None,
):
    """OCF with externally supplied base rates (e.g., CDC surveillance).

    Targets ``rho_a = c * pi_external[a]``. If ``c`` is None it is chosen
    so that ``sum_a w_a rho_a = budget`` where ``w_a`` is the (weighted)
    share of group ``a`` in the fitting data. Labels are not used, so
    the rule is unaffected by group-dependent under-ascertainment of the
    training outcome.
    """
    from ocf.postprocess import OCFResult, _safe_clip, _weighted_quantile_threshold

    scores = np.asarray(scores, dtype=float)
    a = np.asarray(a)
    sw = np.ones(len(a)) if sample_weight is None else np.asarray(sample_weight, float)
    groups = list(np.unique(a))
    missing = [g for g in groups if g not in pi_external]
    if missing:
        raise KeyError(f"external base rate missing for groups {missing}")
    share = {g: float(sw[a == g].sum() / sw.sum()) for g in groups}
    pi = {g: float(pi_external[g]) for g in groups}
    exp_pi = sum(share[g] * pi[g] for g in groups)
    if c is None:
        if budget is None:
            raise ValueError("give c or budget")
        # Solve sum_a w_a * min(1, c * pi_a) = budget (groups capped at
        # rho = 1 pass their excess budget to the others).
        def agg(cc: float) -> float:
            return sum(share[g] * min(1.0, cc * pi[g]) for g in groups)
        lo, hi = 0.0, float(budget) / exp_pi
        while agg(hi) < float(budget) and hi < 1e6:
            hi *= 2
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if agg(mid) < float(budget) else (lo, mid)
        c = hi
    target = {g: _safe_clip(c * pi[g]) for g in groups}
    thresholds = {
        g: _weighted_quantile_threshold(
            scores[a == g], target[g], None if sample_weight is None else sw[a == g]
        )
        for g in groups
    }
    return OCFResult(
        thresholds=thresholds, c=float(c), pi_hat=pi, target_rho=target,
        target_aggregate_rate=float(sum(share[g] * target[g] for g in groups)),
    )


def predict_methods(
    fits: Mapping[str, Any], scores: np.ndarray, a: np.ndarray, *, seed: int = 0
) -> dict[str, np.ndarray]:
    """Apply fitted post-processors to new scores."""
    scores = np.asarray(scores, dtype=float)
    a = np.asarray(a)
    preds: dict[str, np.ndarray] = {}
    for m, f in fits.items():
        if m == "Unmitigated":
            preds[m] = predict_unmitigated(scores, f)
        elif m == "DP":
            preds[m] = predict_dp(scores, a, f)
        elif m == "EO":
            preds[m] = predict_eo_hardt(scores, a, f, seed=seed)
        elif m == "Calibration":
            preds[m] = predict_calibration(scores, a, f)
        else:  # OCF and OCF variants
            preds[m] = predict_ocf(scores, a, f)
    return preds


def evaluate_cross_fitted(
    scores_fit: np.ndarray,
    y_fit: np.ndarray,
    a_fit: np.ndarray,
    scores_eval: np.ndarray,
    y_eval: np.ndarray,
    a_eval: np.ndarray,
    protected_groups: Sequence[Any] | None = None,
    *,
    w_fit: np.ndarray | None = None,
    w_eval: np.ndarray | None = None,
    seed: int = 0,
    methods: Sequence[str] | None = None,
    **fit_kwargs: Any,
) -> dict[str, Any]:
    """Fit post-processors on (scores_fit, y_fit, a_fit), evaluate on eval.

    ``scores_fit`` must be out-of-sample scores for the fitting units
    (e.g., inner cross-validation scores on the training portion of an
    outer fold); ``scores_eval`` come from a model that never saw the
    evaluation units. No quantity estimated from ``y_eval`` enters the
    decision rule.
    """
    a_eval = np.asarray(a_eval)
    groups = (
        list(protected_groups)
        if protected_groups is not None
        else sorted(set(np.unique(a_fit)) | set(np.unique(a_eval)), key=str)
    )
    fits = fit_methods(scores_fit, y_fit, a_fit, methods=methods,
                       sample_weight=w_fit, **fit_kwargs)
    preds = predict_methods(fits, scores_eval, a_eval, seed=seed)
    rows = [metrics_row(m, preds[m], y_eval, a_eval, groups, w_eval) for m in preds]
    return {"rows": rows, "preds": preds, "fits": fits}


def evaluate_all(
    scores: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    protected_groups: Sequence[Any] | None = None,
    *,
    seed: int = 0,
    methods: Sequence[str] | None = None,
    ocf_c: float | None = None,
    ocf_target_aggregate_rate: float | None = None,
    calibration_mode: str = "matched",
) -> dict[str, Any]:
    """IN-SAMPLE diagnostic: fit and evaluate on the same data.

    Do not report these numbers as out-of-sample performance; use
    :func:`evaluate_cross_fitted`. Kept for unit tests and for checking
    the algebra of each post-processor.
    """
    a = np.asarray(a)
    groups = list(np.unique(a)) if protected_groups is None else list(protected_groups)
    fits = fit_methods(
        scores, y, a, methods=methods, ocf_c=ocf_c,
        budget=ocf_target_aggregate_rate, calibration_mode=calibration_mode,
    )
    preds = predict_methods(fits, scores, a, seed=seed)
    order = [m for m in (methods or ALL_METHODS) if m in preds]
    rows = [metrics_row(m, preds[m], y, a, groups) for m in order]
    return {"rows": rows, "preds": preds, "fits": fits}


# =============================================================================
# Bootstrap
# =============================================================================

class DesignSampler:
    """Vectorised bootstrap resampler for a stratified cluster design.

    * ``psu`` given: within every stratum draw as many PSUs as it has,
      with replacement (Rao-Wu with m_h = n_h); a stratum with a single
      PSU keeps it unchanged.
    * only ``strata``: rows are resampled within strata.
    * neither: i.i.d. row bootstrap.
    """

    def __init__(self, n: int, strata: np.ndarray | None = None,
                 psu: np.ndarray | None = None) -> None:
        self.n = n
        strata = np.zeros(n, dtype=int) if strata is None else np.asarray(strata)
        _, h = np.unique(strata, return_inverse=True)
        if psu is None:
            unit = np.arange(n)
        else:
            # PSU ids are only unique within strata in many surveys
            _, unit = np.unique(np.stack([h, np.unique(np.asarray(psu), return_inverse=True)[1]]),
                                axis=1, return_inverse=True)
            unit = unit.ravel()
        n_units = int(unit.max()) + 1
        unit_stratum = np.empty(n_units, dtype=np.int64)
        unit_stratum[unit] = h
        order = np.argsort(unit_stratum, kind="mergesort")  # units grouped by stratum
        counts = np.bincount(unit_stratum, minlength=int(h.max()) + 1)
        self._unit = unit
        self._units_sorted = order
        self._offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self._counts = counts
        self._n_units = n_units
        self._single = counts == 1

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        counts = self._counts
        strata_rep = np.repeat(np.arange(len(counts)), counts)
        u = rng.random(len(strata_rep))
        pos = self._offsets[strata_rep] + np.floor(u * counts[strata_rep]).astype(np.int64)
        # strata with a single unit: keep it (no between-unit variance)
        pos = np.where(self._single[strata_rep], self._offsets[strata_rep], pos)
        drawn = self._units_sorted[pos]
        mult = np.bincount(drawn, minlength=self._n_units)
        return np.repeat(np.arange(self.n), mult[self._unit])


def design_bootstrap_indices(
    n: int,
    rng: np.random.Generator,
    strata: np.ndarray | None = None,
    psu: np.ndarray | None = None,
) -> np.ndarray:
    """One bootstrap resample of row indices (see :class:`DesignSampler`)."""
    return DesignSampler(n, strata, psu).sample(rng)


def bootstrap_fixed_predictions(
    preds: Mapping[str, np.ndarray],
    y: np.ndarray,
    a: np.ndarray,
    groups: Sequence[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    sample_weight: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    psu: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Bootstrap metrics of fixed decisions (no refitting).

    Replicate ``b`` uses ``np.random.default_rng(seed + b)`` so any
    replicate can be reproduced on its own. Returns long-form rows with
    ``bootstrap_id`` (-1 = full-sample point estimate).
    """
    y = np.asarray(y).astype(int)
    a = np.asarray(a)
    w = None if sample_weight is None else np.asarray(sample_weight, float)
    rows: list[dict[str, Any]] = []
    for m, yh in preds.items():
        r = metrics_row(m, yh, y, a, groups, w)
        r["bootstrap_id"] = -1
        rows.append(r)
    sampler = DesignSampler(len(y), strata, psu)
    for b in range(n_bootstrap):
        rng = np.random.default_rng(seed + b)
        idx = sampler.sample(rng)
        wb = None if w is None else w[idx]
        for m, yh in preds.items():
            r = metrics_row(m, np.asarray(yh)[idx], y[idx], a[idx], groups, wb)
            r["bootstrap_id"] = b
            rows.append(r)
    return rows


def stratified_bootstrap_audit(
    scores: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    strata: np.ndarray | None = None,
    n_bootstrap: int = 1000,
    methods: Sequence[str] | None = None,
    protected_groups: Sequence[Any] | None = None,
    seed: int = 42,
    ocf_c: float | None = None,
    ocf_target_aggregate_rate: float | None = None,
) -> list[dict[str, Any]]:
    """Legacy IN-SAMPLE bootstrap: refits thresholds in every replicate.

    Superseded by :func:`bootstrap_fixed_predictions` applied to
    cross-fitted decisions. Replicate ``b`` uses ``default_rng(seed+b)``.
    """
    y = np.asarray(y).astype(int)
    a = np.asarray(a)
    n = len(y)
    rows: list[dict[str, Any]] = []
    res = evaluate_all(scores, y, a, protected_groups, seed=seed, methods=methods,
                       ocf_c=ocf_c, ocf_target_aggregate_rate=ocf_target_aggregate_rate)
    for r in res["rows"]:
        r["bootstrap_id"] = -1
        rows.append(r)
    scores = np.asarray(scores, dtype=float)
    sampler = DesignSampler(n, strata)
    for b in range(n_bootstrap):
        rng = np.random.default_rng(seed + b)
        idx = sampler.sample(rng)
        res_b = evaluate_all(scores[idx], y[idx], a[idx], protected_groups,
                             seed=seed + b, methods=methods, ocf_c=ocf_c,
                             ocf_target_aggregate_rate=ocf_target_aggregate_rate)
        for r in res_b["rows"]:
            r["bootstrap_id"] = b
            rows.append(r)
    return rows


def percentile_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    lo = (1 - level) / 2
    return float(np.quantile(v, lo)), float(np.quantile(v, 1 - lo))


def bootstrap_p_value(diffs: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: difference = 0.

    ``p = min(1, 2 * (1 + #{d <= 0 or d >= 0, the smaller tail}) / (B + 1))``.
    The smallest attainable value is ``2 / (B + 1)``; with B = 1000 it is
    about 0.002, so results must not be reported as ``p < 0.001``.
    """
    d = np.asarray(diffs, float)
    d = d[np.isfinite(d)]
    B = len(d)
    if B == 0:
        return float("nan")
    tail = min(int(np.sum(d <= 0)), int(np.sum(d >= 0)))
    return float(min(1.0, 2.0 * (1 + tail) / (B + 1)))

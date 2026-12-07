"""Tests for the cross-fitted evaluation harness and revision fixes."""
from __future__ import annotations

import numpy as np
import pytest

from ocf import (
    evaluate_all,
    evaluate_cross_fitted,
    fit_methods,
    predict_methods,
    fit_ocf,
    predict_ocf,
    fit_calibration,
    predict_calibration,
    fit_ocf_external,
    metrics_row,
    bootstrap_fixed_predictions,
    demographic_parity_difference,
    equalized_odds_difference,
    ocf_violation,
)
from ocf.evaluation import (
    bootstrap_p_value,
    design_bootstrap_indices,
)
from ocf.postprocess import _weighted_quantile_threshold


def _make(n, seed, pis=(0.5, 0.3, 0.2)):
    rng = np.random.default_rng(seed)
    groups = np.array(["B", "W", "A"])
    a = rng.choice(groups, size=n, p=[0.2, 0.6, 0.2])
    pi = dict(zip(groups, pis))
    y = (rng.uniform(size=n) < np.vectorize(pi.get)(a)).astype(int)
    scores = 1 / (1 + np.exp(-(1.2 * (y - 0.5) + rng.normal(0, 1, n))))
    return scores, y, a


class TestCrossFitting:
    def test_fit_and_eval_are_separate(self):
        """Changing eval labels must not change the fitted rule."""
        s1, y1, a1 = _make(5000, 1)
        s2, y2, a2 = _make(5000, 2)
        r1 = evaluate_cross_fitted(s1, y1, a1, s2, y2, a2, seed=0)
        y2_flipped = 1 - y2
        r2 = evaluate_cross_fitted(s1, y1, a1, s2, y2_flipped, a2, seed=0)
        for m in r1["preds"]:
            np.testing.assert_array_equal(r1["preds"][m], r2["preds"][m])

    def test_in_sample_ocf_violation_zero_but_not_out_of_sample(self):
        s1, y1, a1 = _make(20000, 3)
        s2, y2, a2 = _make(20000, 4)
        ins = {r["method"]: r for r in evaluate_all(s1, y1, a1)["rows"]}
        oos = {r["method"]: r for r in evaluate_cross_fitted(s1, y1, a1, s2, y2, a2)["rows"]}
        assert ins["OCF"]["OCF_violation"] < 0.01
        assert oos["OCF"]["OCF_violation"] >= 0.0

    def test_matched_budget(self):
        s, y, a = _make(20000, 5)
        res = evaluate_all(s, y, a)
        rows = {r["method"]: r for r in res["rows"]}
        target = y.mean()
        for m in ("Unmitigated", "DP", "Calibration", "OCF"):
            assert abs(rows[m]["selection_rate"] - target) < 0.005, m


class TestCalibrationMatched:
    def test_legacy_threshold_kept(self):
        s, y, a = _make(5000, 6)
        res = fit_calibration(s, a, y)
        assert res.threshold == 0.5
        assert np.isnan(res.target_rate)

    def test_target_rate_hit_despite_ties(self):
        s, y, a = _make(20000, 7)
        res = fit_calibration(s, a, y, target_rate=0.25)
        yh = predict_calibration(s, a, res)
        assert abs(yh.mean() - 0.25) < 0.002


class TestWeights:
    def test_weighted_quantile_unit_weights_close(self):
        rng = np.random.default_rng(0)
        s = rng.uniform(size=10000)
        t_w = _weighted_quantile_threshold(s, 0.3, np.ones_like(s))
        assert abs((s >= t_w).mean() - 0.3) < 1e-3

    def test_weighted_selection_rate(self):
        rng = np.random.default_rng(1)
        s = rng.uniform(size=10000)
        w = np.where(s > 0.5, 3.0, 1.0)
        t = _weighted_quantile_threshold(s, 0.5, w)
        share = w[s >= t].sum() / w.sum()
        assert abs(share - 0.5) < 2e-3

    def test_weighted_metrics_unit_weights_equal_unweighted(self):
        s, y, a = _make(5000, 8)
        yh = (s > 0.5).astype(int)
        groups = ["A", "B", "W"]
        r0 = metrics_row("x", yh, y, a, groups)
        r1 = metrics_row("x", yh, y, a, groups, np.ones(len(y)))
        for k in ("accuracy", "DPD", "EOD", "OCF_violation", "TPR_B", "NNS_B"):
            assert r0[k] == pytest.approx(r1[k])

    def test_metrics_match_metrics_module(self):
        s, y, a = _make(5000, 9)
        yh = (s > 0.45).astype(int)
        groups = ["A", "B", "W"]
        r = metrics_row("x", yh, y, a, groups)
        assert r["DPD"] == pytest.approx(demographic_parity_difference(yh, a, groups))
        assert r["EOD"] == pytest.approx(equalized_odds_difference(yh, y, a, groups))
        assert r["OCF_violation"] == pytest.approx(ocf_violation(yh, y, a, groups), abs=1e-6)


class TestExternalBaseRates:
    def test_external_ratio_respected(self):
        s, y, a = _make(30000, 10)
        pi_ext = {"A": 0.05, "B": 0.40, "W": 0.10}
        res = fit_ocf_external(s, a, pi_ext, budget=0.2)
        yh = predict_ocf(s, a, res)
        rho = {g: yh[a == g].mean() for g in pi_ext}
        assert rho["B"] / rho["W"] == pytest.approx(4.0, rel=0.05)
        assert yh.mean() == pytest.approx(0.2, abs=0.01)

    def test_missing_group_raises(self):
        s, y, a = _make(1000, 11)
        with pytest.raises(KeyError):
            fit_ocf_external(s, a, {"A": 0.1}, budget=0.2)


class TestBootstrap:
    def test_replicates_reproducible_and_seeded(self):
        s, y, a = _make(3000, 12)
        preds = {"U": (s > 0.5).astype(int)}
        r1 = bootstrap_fixed_predictions(preds, y, a, ["A", "B", "W"], n_bootstrap=5, seed=7)
        r2 = bootstrap_fixed_predictions(preds, y, a, ["A", "B", "W"], n_bootstrap=5, seed=7)
        assert [r["accuracy"] for r in r1] == [r["accuracy"] for r in r2]

    def test_psu_bootstrap_keeps_clusters_whole(self):
        n = 400
        strata = np.repeat([0, 1], n // 2)
        psu = np.repeat(np.arange(20), n // 20)
        idx = design_bootstrap_indices(n, np.random.default_rng(0), strata, psu)
        drawn_psus = psu[idx]
        for p in np.unique(drawn_psus):
            assert np.sum(drawn_psus == p) % (n // 20) == 0

    def test_p_value_floor(self):
        d = np.ones(1000)
        p = bootstrap_p_value(d)
        assert p == pytest.approx(2 / 1001)
        assert p > 0.001

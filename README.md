# ocf: Outcome-Calibrated Fairness for binary decisions

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

Reference implementation and full analysis code for the manuscript

> **Outcome-calibrated fairness: a base-rate-aware criterion for equitable
> HIV-screening decision support under heterogeneous disease burden.**
> Manuscript under review (2026). Author list and citation will be added on acceptance.

OCF post-processing sets one threshold per group so that each group's
screening (selection) rate is proportional to its base rate,
`rho_a = c * pi_a`, at a fixed overall screening budget. The package
also implements demographic-parity and equalized-odds post-processing
(Hardt, Price and Srebro), group-wise isotonic calibration with a
budget-matched global threshold, survey-weighted fairness metrics, and
a design-based bootstrap.

Version 1.1.0 is the revision release. It fixes an evaluation leak in
1.0.0 (post-processing fitted on the evaluation data) and several data
coding errors; see [CHANGELOG.md](CHANGELOG.md). Results from 1.0.0 are
superseded.

## Install

```bash
pip install -e ".[all]"          # package + xgboost, fairlearn, pyarrow, matplotlib, pytest
python -m pytest tests -q        # 137 tests
```

## Use

```python
import ocf

# scores_fit, y_fit, a_fit: out-of-sample scores, labels and groups used to FIT the rule
# scores_new, a_new:        scores and groups of the people to screen
fit = ocf.fit_ocf(scores_fit, a_fit, y_fit)            # rho_a = c * pi_a, c = 1 by default
decisions = ocf.predict_ocf(scores_new, a_new, fit)

# OCF with external burden measures instead of the training labels
fit_ext = ocf.fit_ocf_external(scores_fit, a_fit, {"Black_NH": 41.9, "White_NH": 5.2, ...},
                               budget=0.30)

# Honest comparison of all methods: fit on one set, evaluate on another
res = ocf.evaluate_cross_fitted(scores_fit, y_fit, a_fit, scores_eval, y_eval, a_eval)
```

Fit the post-processor on scores that are out-of-sample for the model
(for example cross-validated scores of a calibration set), never on the
data you report performance on.

## Reproduce the paper

```bash
make synth                 # end-to-end smoke test on synthetic data (~2 min)
bash run_everything.sh     # full analysis: downloads BRFSS 2023/2024, NHANES, MEPS
```

[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) maps every table and
figure to its script and output file, and explains the nested
cross-fitting protocol, the predictor set, seeds and how data access
dates are recorded.

## Layout

```
ocf/          library: metrics, post-processors, EO (LP), evaluation, theory helpers
scripts/      00-09 pipeline, validate_nhanes.py, validate_meps.py, _shared.py, _survey.py
external/     CDC 2023 HIV diagnosis rates used as external base rates (with source)
tests/        unit tests
docs/         reproducibility guide
```

## Data

All data are public: BRFSS (CDC), NHANES (NCHS), MEPS (AHRQ) and CDC HIV
surveillance. No data are redistributed here; the scripts download them
and log the access date and checksum of every file.

## License

MIT. See [LICENSE](LICENSE).

# Reproducibility guide (revision R1)

Every table, figure and number in the revised manuscript is produced by
one script below, from public data, with fixed seeds. `bash
run_everything.sh` runs all of them in order; `make synth` runs the
whole chain on synthetic data in about two minutes.

## Evaluation protocol

Nested cross-fitting (`scripts/_shared.py`). For each repeat and each of
5 outer folds: inner 5-fold cross-validation on the outer-training part
gives out-of-fold *fitting* scores; a model trained on the whole
outer-training part scores the held-out fold. All post-processing
quantities (per-group thresholds, base rates, the OCF multiplier,
isotonic calibrators, EO mixing rates) are estimated from the fitting
scores and labels only, and applied to the held-out fold. Unmitigated,
DP, Calibration and OCF share the same screening budget (the base rate
of the fitting data). EO has no budget parameter; its rate is reported.

The original release fitted thresholds and base rates on the same data
used to evaluate them (Tables 2-3) and, in the library benchmark, on
in-sample training scores (Table 4). Results from that release are not
comparable with the revised ones.

## Paper artefact to script

| Artefact | Script | Output |
|---|---|---|
| Sample flow, missingness (S1 Table) | `02_preprocess_brfss.py --year 2024/2023` | `data/brfss_<year>_clean_sample_flow.csv`, `_missingness.csv` |
| Table 1 BRFSS columns | `02_preprocess_brfss.py` (console) | log |
| Table 1 NHANES column, case counts, ratio CI, BRFSS-NHANES correlation | `validate_nhanes.py --brfss ...` | `results_nhanes/*.csv` |
| Table 1 MEPS column (any office visit) and S1 sensitivity (home stool test) | `validate_meps.py` | `results_meps/*.csv` |
| Table 2 (4 models x 5 methods, mean/SD over folds) | `03_train_and_audit.py` | `results_2024/summary.csv`, `headline_table.csv`, `pooled_metrics.csv` |
| AUROC / Brier | `03_train_and_audit.py` | `results_2024/discrimination.csv` |
| Table 3 (bootstrap CIs and OCF contrasts; `--weighted` uses decisions from weight-fitted post-processors) | `04_bootstrap_audit.py [--weighted]` | `bootstrap_<model>[_weighted]_{summary,contrasts}.csv` |
| Sensitivity to c (budget-matched) | `05_sensitivity_c.py` | `sensitivity_c_<model>.csv` |
| Table 4 (third-party methods) | `06_benchmark_libraries.py` | `benchmark_<model>.csv`, `_folds.csv`, `_metric_crosscheck.csv` |
| Assumption checks (MLR, concordance, Assumption 4, Bayes rates) | `07_theory_checks.py` | `theory_*.csv` |
| External base rates and label-bias analysis (lambda) | `08_external_base_rates.py [--tag nhopi]` | `external_lambda_<model>[_nhopi].csv` |
| Group-specific calibration of the original scores (Editor 2, R1.3) | `10_group_calibration.py` | `group_calibration.csv`, `group_calibration_bins.csv` |
| BRFSS 2023 replication | steps 03-08 with `--data data/brfss_2023_clean.parquet` | `results_2023/` |
| Figures 1-3 | `09_figures.py` | `figures/Fig*.tif` |

## Data and access dates

`01_download_brfss.py`, `validate_nhanes.py` and `validate_meps.py`
append URL, access date (UTC) and SHA-256 of every file to
`data/download_log.json`. Use those dates as the data access dates in
the manuscript (DD/MM/YYYY).

* BRFSS 2024 and 2023 LLCP: https://www.cdc.gov/brfss/annual_data/annual_2024.html, https://www.cdc.gov/brfss/annual_data/annual_2023.html
* NHANES 2017-2018 DEMO_J, HIV_J: https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017
* MEPS 2022 HC-243: https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-243
* CDC HIV diagnosis rates 2023 (external base rates): `external/cdc_hiv_diagnoses_rate_2023.csv` (source and page in the file header)

If a download is blocked, save the files by hand into `data/`
(`LLCP<year>XPT.zip`, `DEMO_J.XPT`, `HIV_J.XPT`, `h243v9.zip`) and re-run;
the scripts then log the file modification date as the access date.

## Predictors

The same 15 predictors are used in both years: male, has_insurance,
regular_provider, cost_barrier, binge_drink, current_smoker,
heavy_drink, gen_health, diabetes, metro (numeric) and age_group,
education, income, marital, region (categorical). Race/ethnicity is the
protected attribute and is not a predictor. Renamed variables are
mapped (`_HLTHPL1`/`_HLTHPL2`, `_RFDRHV8`/`_RFDRHV9`); `_PA150R4` is
only collected in odd years and is not used. The preprocessing stops if
a source variable is missing or carries an undocumented code.

## Software

Tested with Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1,
scikit-learn 1.9.1, xgboost 3.4.1, fairlearn 0.15.0, pyarrow 26.0.1,
matplotlib 3.11.2 (`requirements-lock.txt`). `run_everything.sh`
records the versions actually used in `logs/environment.txt`.

## Seeds

Model seeds are `42 + repeat`; inner folds use `seed * 1000 + fold`;
bootstrap replicate *b* uses `default_rng(20260101 + b)`.

## Patch rerun (after the 07/12/2026 run)

`bash rerun_patch_r1.sh` re-uses the saved scores (no retraining), writes
`preds_<model>_weighted.parquet`, re-runs the weighted bootstrap and step 08
with separate output files for the main and the Other=NHOPI external rates.

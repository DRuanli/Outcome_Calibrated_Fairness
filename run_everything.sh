#!/usr/bin/env bash
# Full reproduction of the revised analysis (PLOS ONE R1).
#
#   bash run_everything.sh                 # everything, 1 repeat
#   REPEATS=3 bash run_everything.sh       # 3 repeats of the nested CV
#   MODELS="XGBoost" bash run_everything.sh
#
# Needs internet access to cdc.gov and meps.ahrq.gov for the downloads.
# If a download is blocked, put the zip/XPT files in ./data by hand
# (see docs/REPRODUCIBILITY.md) and re-run.
set -euo pipefail

DATA=${DATA:-./data}
N_BOOT=${N_BOOT:-1000}
REPEATS=${REPEATS:-1}
MODELS=${MODELS:-"LogisticRegression RandomForest MLP XGBoost"}
MAIN_MODEL=${MAIN_MODEL:-XGBoost}
EXTERNAL=${EXTERNAL:-external/cdc_hiv_diagnoses_rate_2023.csv}
mkdir -p "$DATA" logs

run() { local name=$1; shift; echo "== $name: $*"; "$@" 2>&1 | tee "logs/$name.log"; }

run 00_tests python3 -m pytest tests -q
python3 - <<'PY' | tee logs/environment.txt
import platform, importlib
print("python", platform.python_version(), platform.platform())
for m in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "fairlearn", "pyarrow", "matplotlib"]:
    try:
        print(m, importlib.import_module(m).__version__)
    except ImportError:
        print(m, "MISSING")
PY

for Y in 2024 2023; do
  [[ -f "$DATA/LLCP$Y.XPT" ]] || run 01_download_$Y python3 scripts/01_download_brfss.py --year $Y --data-dir "$DATA"
  [[ -f "$DATA/brfss_${Y}_clean.parquet" ]] || run 02_preprocess_$Y python3 scripts/02_preprocess_brfss.py --year $Y --data-dir "$DATA"
done

for Y in 2024 2023; do
  R=results_$Y; D="$DATA/brfss_${Y}_clean.parquet"
  if [[ $Y == 2024 ]]; then M="$MODELS"; else M="$MAIN_MODEL"; fi
  run 03_audit_$Y python3 scripts/03_train_and_audit.py --data "$D" --out-dir $R --models $M --repeats "$REPEATS" --reuse-scores
  for W in "" "--weighted"; do
    run 04_bootstrap_${Y}_${MAIN_MODEL}${W} python3 scripts/04_bootstrap_audit.py --data "$D" --results-dir $R --model $MAIN_MODEL --n-bootstrap "$N_BOOT" $W
  done
  run 05_c_$Y python3 scripts/05_sensitivity_c.py --data "$D" --results-dir $R --model $MAIN_MODEL
  run 07_theory_$Y python3 scripts/07_theory_checks.py --data "$D" --results-dir $R
  run 10_calibration_$Y python3 scripts/10_group_calibration.py --data "$D" --results-dir $R
  run 08_external_$Y python3 scripts/08_external_base_rates.py --data "$D" --results-dir $R --model $MAIN_MODEL --external "$EXTERNAL"
done
run 06_benchmark python3 scripts/06_benchmark_libraries.py --data "$DATA/brfss_2024_clean.parquet" --results-dir results_2024 --model $MAIN_MODEL
run 08_external_nhopi python3 scripts/08_external_base_rates.py --data "$DATA/brfss_2024_clean.parquet" --results-dir results_2024 --model $MAIN_MODEL --external external/cdc_hiv_diagnoses_rate_2023_otherNHOPI.csv --tag nhopi
run nhanes python3 scripts/validate_nhanes.py --data-dir "$DATA" --out-dir results_nhanes --brfss "$DATA/brfss_2024_clean.parquet"
run meps python3 scripts/validate_meps.py --data-dir "$DATA" --out-dir results_meps
run 09_figures python3 scripts/09_figures.py --results-dir results_2024 --model $MAIN_MODEL --out-dir figures
echo "Done. Access dates and checksums: $DATA/download_log.json"

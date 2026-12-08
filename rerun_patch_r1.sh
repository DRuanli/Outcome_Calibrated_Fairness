#!/usr/bin/env bash
# Patch rerun after the first real-data run (07/12/2026).
# Re-uses the saved nested cross-fitted scores (no model retraining) and
#  1. rebuilds decisions so the weighted analysis uses post-processors fitted
#     with survey weights (preds_<model>_weighted.parquet), then re-runs the
#     design bootstrap (both versions; contrasts now include DP/EO/Calibration
#     minus Unmitigated and every group's TPR);
#  1b. writes group-specific calibration of the original scores (step 10);
#  2. re-runs the external base-rate / label-bias analysis with distinct output
#     names for the main and the Other=NHOPI variant.
# Typical run time: well under the full pipeline (no training).
set -euo pipefail
DATA=${DATA:-./data}
N_BOOT=${N_BOOT:-1000}
REPEATS=${REPEATS:-1}
MODELS=${MODELS:-"LogisticRegression RandomForest MLP XGBoost"}
MAIN_MODEL=${MAIN_MODEL:-XGBoost}
EXTERNAL=${EXTERNAL:-external/cdc_hiv_diagnoses_rate_2023.csv}
mkdir -p logs
run() { local name=$1; shift; echo "== $name: $*"; "$@" 2>&1 | tee "logs/$name.log"; }

for Y in 2024 2023; do
  R=results_$Y; D="$DATA/brfss_${Y}_clean.parquet"
  if [[ $Y == 2024 ]]; then M="$MODELS"; else M="$MAIN_MODEL"; fi
  run patch_03_audit_$Y python3 scripts/03_train_and_audit.py --data "$D" --out-dir $R --models $M --repeats "$REPEATS" --reuse-scores
  for W in "" "--weighted"; do
    run patch_04_bootstrap_${Y}${W} python3 scripts/04_bootstrap_audit.py --data "$D" --results-dir $R --model $MAIN_MODEL --n-bootstrap "$N_BOOT" $W
  done
  run patch_10_calibration_$Y python3 scripts/10_group_calibration.py --data "$D" --results-dir $R
  run patch_08_external_$Y python3 scripts/08_external_base_rates.py --data "$D" --results-dir $R --model $MAIN_MODEL --external "$EXTERNAL"
done
run patch_08_external_nhopi python3 scripts/08_external_base_rates.py --data "$DATA/brfss_2024_clean.parquet" --results-dir results_2024 --model $MAIN_MODEL --external external/cdc_hiv_diagnoses_rate_2023_otherNHOPI.csv --tag nhopi
run patch_09_figures python3 scripts/09_figures.py --results-dir results_2024 --model $MAIN_MODEL --out-dir figures
echo "Patch rerun done."

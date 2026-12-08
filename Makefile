# Revised OCF pipeline (PLOS ONE R1). See docs/REPRODUCIBILITY.md.
PY := python3
SYNTH := data/brfss_SYNTHETIC.parquet

.PHONY: help test synth all clean
help:
	@echo "make test   - unit tests"
	@echo "make synth  - end-to-end smoke test on synthetic data (~2 min)"
	@echo "make all    - full analysis on BRFSS/NHANES/MEPS (hours; needs downloads)"

test:
	$(PY) -m pytest tests -q

$(SYNTH):
	$(PY) scripts/00_synth_brfss.py --n 40000 --out $(SYNTH)

synth: $(SYNTH)
	$(PY) scripts/03_train_and_audit.py --data $(SYNTH) --out-dir results_synth --models LogisticRegression XGBoost --outer-folds 3 --inner-folds 3
	$(PY) scripts/04_bootstrap_audit.py --data $(SYNTH) --results-dir results_synth --model XGBoost --n-bootstrap 50 --weighted
	$(PY) scripts/05_sensitivity_c.py --data $(SYNTH) --results-dir results_synth --model XGBoost --n-c 5
	$(PY) scripts/06_benchmark_libraries.py --data $(SYNTH) --results-dir results_synth --model XGBoost --inner-folds 3
	$(PY) scripts/07_theory_checks.py --data $(SYNTH) --results-dir results_synth
	$(PY) scripts/10_group_calibration.py --data $(SYNTH) --results-dir results_synth
	$(PY) scripts/08_external_base_rates.py --data $(SYNTH) --results-dir results_synth --model XGBoost --external external/cdc_hiv_diagnoses_rate_2023.csv --n-lambda 3
	$(PY) scripts/09_figures.py --results-dir results_synth --model XGBoost --out-dir results_synth/figures

all:
	bash run_everything.sh

clean:
	rm -rf results_synth figures __pycache__ .pytest_cache

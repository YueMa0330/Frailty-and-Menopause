# Reproduction record for version 1.1.0

The reference is the *Nature Communications* submission package (`Submission_Ready_v2`, revision 19/v2). All 23 reference tables (5 main tables and 18 supplementary tables counting lettered parts separately) were verified against the submitted Excel workbook (`Supplementary_Tables_S1-S16.xlsx`) and Word tables. All 21 tables carried forward from version 1.0.0 matched their original cell SHA-256 digests without a single difference; the two new tables (`S4`, `S5`) matched `Supplementary_Tables_S1-S16.xlsx` cell-for-cell (0 differences).

## Environment

Tests used 64-bit Windows, Python 3.14.6 and R 4.6.1 with `survival` 3.8-6 and `cmprsk` 2.2-12. `requirements.txt` and `requirements-analysis.txt` give the direct Python package versions. A CPU is sufficient. Installing the display dependencies in a new environment normally takes a few minutes with binary wheels. Network and disk speed affect installation and runtime. Other operating systems have not been tested.

## Public figures and tables

The aggregate workflow (`python run.py public`) reproduced all 2,602 header and data cells across 23 tables. `checks/tables.json` contains SHA-256 digests of the ordered cell strings. `run.py` compares these strings after reading each newly written CSV and checks all 14 figures (`Fig1`–`Fig5`, `FigS1`–`FigS9`) in PNG (600 dpi), editable SVG and single-page PDF formats.

Note on `FigS4` bootstrap iterations: `analysis/cutoff_benchmarks.py` runs stratified participant-level bootstrap on out-of-fold risk scores (seeded at 42; default `n_boot=150` matching the packaged `part1_cutoffs_bootstrap_ci.csv`). All displayed `S4` values match `Supplementary_Tables_S1-S16.xlsx` exactly.

## Refitting with the study panels

The 22 input headers listed in `docs/input_columns.json` are unchanged from version 1.0.0. In addition, `analysis/nested_models.py` reads traditional cardiovascular risk covariates (`bmi`/`mbmi`, `drink`/`drinkl`, `raeducl`, `hibpe`, `diabe`, `smokev`, `smoken`) from the raw interview panels (`hrs.csv`, `elsa.csv`, `charls.csv`, `share.csv`, `klosa.csv`, `mhas.csv`). Note that the six-cohort panels for `SHARE`, `KLoSA` and `MHAS` are required when refitting `run_six_cohorts()` in `analysis/nested_models.py`.

The core analysis steps carried forward from version 1.0.0 were previously validated against 52 aggregate CSV files: 51 matched within the numeric tolerances in `checks/compare.py` (relative 10⁻⁷, absolute 10⁻⁹), with the sole exception of the rejected KLoSA four-cluster silhouette candidate in Figure S2A (0.513414 on refitting vs 0.513616 in the archive; both runs selected two clusters).

The analysis retains the original random seeds. The AUC model fits unpenalised logistic regression with `C=np.inf` for scikit-learn 1.9.1. Its 12 AUC comparisons and the 12 C-index comparisons matched the source results. The sample-size checks for CHARLS use the current risk sets of 10,493 women for cardiovascular disease, 11,823 for stroke and 11,386 for diabetes.

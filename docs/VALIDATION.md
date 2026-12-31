# Reproduction record for version 1.2.0

The reference is the *Nature Communications* submission package (`Submission_Ready_v3 (v1.2.1 SI-table order)`). All 24 reference tables (3 main tables and 21 supplementary tables counting lettered parts separately) were verified against the submitted Excel workbook (`Supplementary_Tables_S1-S19.xlsx`) and Word tables. All 23 tables carried forward from version 1.1.0 matched their original cell SHA-256 digests identically (0 differences); the new Table `S19` (79 × 8 = 632 cells) captures the continuous FI × age at menopause interaction suite on the exact `Table S18` analytic samples.

## Environment

Tests used 64-bit Windows, Python 3.14.6 and R 4.6.1 with `survival` 3.8-6 and `cmprsk` 2.2-12. `requirements.txt` and `requirements-analysis.txt` give the direct Python package versions. A CPU is sufficient. Installing the display dependencies in a new environment normally takes a few minutes with binary wheels. Network and disk speed affect installation and runtime. Other operating systems have not been tested.

## Public figures and tables

The aggregate workflow (`python run.py public`) reproduced all 3,234 header and data cells across 24 tables. `checks/tables.json` contains SHA-256 digests of the ordered JSON cell arrays. `run.py` compares these digests after reading each newly written CSV and checks all 14 figures (`Fig1`–`Fig7`, `FigS1`–`FigS7`) in PNG (600 dpi), editable SVG and single-page PDF formats.

Notes:
- `Fig2` (promoted from v1.1.0 `FigS4`): `analysis/cutoff_benchmarks.py` runs stratified participant-level bootstrap on out-of-fold risk scores (seeded at 42; default `n_boot=150` matching `part1_cutoffs_bootstrap_ci.csv`).
- `Fig3` (promoted from v1.1.0 `FigS5`): right-margin `M5 vs M2 (LR test)` *P*-value annotations are rendered from `aggregates/benchmark/part2_nested_models_complete.csv` (`LR_p` column) using Matplotlib mathtext to avoid missing Arial superscript-minus glyphs.
- `S10` (`aggregates/interaction/`): binary early-menopause × binary high-FI interaction reproduction check (`binary_interaction_repro.csv` vs `S8`) matched `Table S18` exactly across all five cohort–outcome pairs (`Δn = 0`, `Δevents = 0`, `ΔRERI = 0.000000`, `ΔP = 0.000000`).

## Refitting with the study panels

The 22 core input headers listed in `docs/input_columns.json` are unchanged from versions 1.0.0 and 1.1.0. In addition, `analysis/nested_models.py` reads traditional cardiovascular risk covariates (`bmi`/`mbmi`, `drink`/`drinkl`, `raeducl`, `hibpe`, `diabe`, `smokev`, `smoken`) from the raw interview panels (`hrs.csv`, `elsa.csv`, `charls.csv`, `share.csv`, `klosa.csv`, `mhas.csv`). `analysis/continuous_interaction.py` documents the delayed-entry Cox interaction suite requiring locally prepared linked-cohort records.

The core analysis steps carried forward from version 1.0.0 were previously validated against 52 aggregate CSV files: 51 matched within the numeric tolerances in `checks/compare.py` (relative 10⁻⁷, absolute 10⁻⁹), with the sole exception of the rejected KLoSA four-cluster silhouette candidate in Figure S2A (0.513414 on refitting vs 0.513616 in the archive; both runs selected two clusters).

The analysis retains the original random seeds. The AUC model fits unpenalised logistic regression with `C=np.inf` for scikit-learn 1.9.1. Its 12 AUC comparisons and the 12 C-index comparisons matched the source results. The sample-size checks for CHARLS use the current risk sets of 10,493 women for cardiovascular disease, 11,823 for stroke and 11,386 for diabetes.

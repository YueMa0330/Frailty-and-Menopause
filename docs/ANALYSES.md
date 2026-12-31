# How the manuscript results were produced

`run.py` sets the input and output directories for each step. The public route reads `aggregates/`. During refitting, model outputs come from `outputs/refit/estimates/`. Table layouts, the fixed descriptive cells and the reconciled comparisons come from the archive in both routes.

## Analysis map

| Manuscript result | Source under `analysis/` | Summary files or directories under `aggregates/` |
| --- | --- | --- |
| Table 1 and Table S1 | `audit_sources.py`, `inputs.py`, `models.py` | `descriptive_1.json`, `descriptive_S1.json`, `link/flow.csv`, `trajectory/trajectory_gee_counts.csv` |
| Figure 1 and Table S2 | `baseline_fi.py` | `fi/continuous_fi_attained_age.csv`, `fi/binary_median_reproduction.csv`, `fi/cvd_fi_rcs_curve.csv` |
| Table S3a | `baseline_fi.py` | `fi/continuous_fi_stepwise_ses.csv`, `fi/continuous_fi_noncmd_sensitivity.csv`, `fi/continuous_fi_landmark_sensitivity.csv` |
| Table S3b | `observed.py` | `fi/baseline_observed_sensitivity.csv` |
| Figures S1–S3 and Table S4a | `cluster_diagnostics.py`, `deficits.py`, `profile_summaries.py` | `diagnostics/S3a.csv`, `diagnostics/kmeans_selection.csv`, `profiles/` |
| Table S4b | `auc.py`, `concordance.py` | `fi/S3b.csv`, `fi/S3b_cindex.csv` |
| Figure 2 and Table S5 | `cutoff_benchmarks.py` | `benchmark/part1_cutoffs_full_metrics.csv`, `benchmark/part1_cutoffs_bootstrap_ci.csv`, `benchmark/part1_summary_wide.csv`, `benchmark/part1_within_tier_gradients.csv` |
| Figure 3 and Table S6 | `nested_models.py` | `benchmark/part2_nested_models_complete.csv`, `benchmark/part2_m6_rcs_dose_response.csv`, `benchmark/part3_6cohorts_incremental_over_tradCV.csv` |
| Figure S4 and Table S7 | `competing.py`, `competing_risks.R` | `diagnostics/S4.csv`, `diagnostics/S4_cif.csv` |
| Figure 4 and Table 2 | `models.py`, `trajectory.py` | `trajectory/trajectory_gee_*.csv`, `link/membership.csv` |
| Figure 5, Table S8 and Table S9 | `models.py`, `post_report.py`, `joint_models.py` | `rmst/joint_hr.csv`, `rmst/interaction.csv`, `cvd/eligibility.csv` |
| Table S10 | `continuous_interaction.py` | `interaction/continuous_interaction.csv`, `interaction/fi_hr_by_menopause_age.csv`, `interaction/stratified_fi_hr.csv`, `interaction/binary_interaction_repro.csv` |
| Table 3 and paired contrasts | `survival_models.py`, `rmst_analysis.py` | `rmst/rmst.csv`, `rmst/paired.csv` |
| Figure 6, Table S11 and Table S12 | `patterns.py`, `pattern_sensitivity.py`, `pattern_models.py` | `pattern/` |
| Figure 7 and Table S13 | `patterns.py`, `pattern_rmst.py`, `pattern_survival.py` | `psurv/pattern_survival.csv`, `psurv/table6b.csv`, `psurv/pattern_rmst_checks.csv` |
| Figures S5–S6 and Table S14 | `models.py`, `trajectory.py`, `post_report.py` | `trajectory/menopause_outcome_*.csv`, `cvd/categorical.csv` |
| Figure S7 | `patterns.py`, `pattern_survival.py` | `psurv/km_curves.csv`, `psurv/km_risk.csv` |
| Table S15 | `models.py`, `joint_models.py` | `rmst/sensitivity_hr.csv`, `rmst/sensitivity_interaction.csv` |
| Table S16 | `survival_models.py`, `exploratory.py` | `rmst/exploratory_path.csv` |
| Tables S17–S19 | `report_timing.py`, `survival_models.py`, `models.py`, `patterns.py` | First-report models above, `link/switches.csv` and archived comparisons in `reconciled/` |

## Changes from version 1.1.0

- **Main figures promoted (Option A)**: promoted v1.1.0 `FigS4 → Fig2` (continuous vs fixed binary/multi-tier FI cut-offs) and `FigS5 → Fig3` (nested models M1–M6 and RCS dose–response, now annotated with right-margin `M5 vs M2` likelihood-ratio test *P* values using mathtext rendering). Renumbered `old Fig2–Fig5 → Fig4–Fig7` and `old FigS6–FigS9 → FigS4–FigS7`.
- **Main tables consolidated**: streamlined from 5 (`1–5`) to 3 (`1, 2, 3`), moving `old Table 2 → S2`, `old Table 3 → 2`, `old Table 4 → S8`, and `old Table 5 → 3` to match `Submission_Ready_v3`.
- **New continuous interaction analysis**: added `analysis/continuous_interaction.py`, packaged aggregate outputs under `aggregates/interaction/`, and added `Supplementary Table S10` (Parts A, B and C; 632 cells) testing continuous FI × continuous age at menopause interactions on the exact `Table S8` analytic samples.
- **Verification**: updated `checks/tables.json` to verify all 24 tables (3,234 cells); all 23 tables carried forward from v1.1.0 matched their original cell SHA-256 digests identically.

## Changes from version 1.0.0 (retained for traceability)

- Consolidated main tables from 8 to 5, added `S4`/`S5` benchmark tables and figures, and adjusted legend placements in `FigS2`, `FigS3`, `FigS4` (now `Fig2`) and `FigS6` (now `FigS4`).

## How to interpret the inputs

The first 17 rows of Table 1 retain the original baseline summaries. The three reproductive-history rows come from the study flow file. Table S1 retains the six cohorts’ panel, valid FI, baseline, clustering and mixture counts. The linkage, exclusions and GEE counts are updated from the three reproductive-history cohorts. Blank placeholders in the descriptive files are populated during table generation.

The six-cohort continuous FI models use attained age. The binary comparator uses follow-up time with baseline age bands. The discrimination analysis estimates both versions within the same five folds and derives cut points within each training fold. Cluster diagnostics refit masked k-means. The mixture memberships and fitted mixture curves come from the harmonised study inputs. No original participant assignments are distributed.

The joint exposure models start at the later of the first FI assessment and first qualifying menopause report. The reference group has menopause at 45–60 years and FI at or below the linked cohort median. Table 3 estimates standardised restricted mean survival from age 60 to 85. Supplementary Table S13 uses a different population and compares disease patterns with women having none of the three conditions. Pattern projections use age and pattern alone. Figure 7 uses staggered markers for overlapping curves without shifting any survival estimates.

In the pattern sensitivity files, `v13_` identifies the basic model before complete-case restriction. `cc_` and `adj_` identify basic and adjusted estimates in the same complete cases. The prefix is retained to make comparisons with the original output possible.

In Tables S2–S10 the first-report estimates are refitted. The cross-wave reconciled estimates and HRS month-based estimates are fixed comparisons. `reconciled/first_only_bootstrap.csv` is a separate numerical check on the HRS fixed-profile estimate. Table notes and figure legends describe the original study sample.

## Reporting scripts

`display/tables.py` assembles all 24 table cells before rounding for display. `display/figures.py` draws Figures 1, 5, 6, S1–S4 and S7. `display/plots.py` draws Figures 4, S5 and S6. `display/survival.py` draws Figure 7. `display/benchmarks.py` draws Figures 2 and 3. Colours and symbols are defined in `display/style.py`. Table titles and notes are in `aggregates/table_layout.json`. The [legends](FIGURE_LEGENDS.md) describe the individual panels.

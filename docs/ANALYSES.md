# How the manuscript results were produced

`run.py` sets the input and output directories for each step. The public route reads `aggregates/`. During refitting, model outputs come from `outputs/refit/estimates/`. Table layouts, the fixed descriptive cells and the reconciled comparisons come from the archive in both routes.

## Analysis map

| Manuscript result | Source under `analysis/` | Summary files or directories under `aggregates/` |
| --- | --- | --- |
| Table 1 and Table S1 | `audit_sources.py`, `inputs.py`, `models.py` | `descriptive_1.json`, `descriptive_S1.json`, `link/flow.csv`, `trajectory/trajectory_gee_counts.csv` |
| Figure 1 and Table 2 | `baseline_fi.py` | `fi/continuous_fi_attained_age.csv`, `fi/binary_median_reproduction.csv`, `fi/cvd_fi_rcs_curve.csv` |
| Table S2a | `baseline_fi.py` | `fi/continuous_fi_stepwise_ses.csv`, `fi/continuous_fi_noncmd_sensitivity.csv`, `fi/continuous_fi_landmark_sensitivity.csv` |
| Table S2b | `observed.py` | `fi/baseline_observed_sensitivity.csv` |
| Figures S1–S3 and Table S3a | `cluster_diagnostics.py`, `deficits.py`, `profile_summaries.py` | `diagnostics/S3a.csv`, `diagnostics/kmeans_selection.csv`, `profiles/` |
| Table S3b | `auc.py`, `concordance.py` | `fi/S3b.csv`, `fi/S3b_cindex.csv` |
| Figure 2 and Table 3 | `models.py`, `trajectory.py` | `trajectory/trajectory_gee_*.csv`, `link/membership.csv` |
| Figure 3 and Tables 4a and 4b | `models.py`, `post_report.py`, `joint_models.py` | `rmst/joint_hr.csv`, `rmst/interaction.csv`, `cvd/eligibility.csv` |
| Table 5 and paired contrasts | `survival_models.py`, `rmst_analysis.py` | `rmst/rmst.csv`, `rmst/paired.csv` |
| Figure 4 and Tables 6a and S5 | `patterns.py`, `pattern_sensitivity.py`, `pattern_models.py` | `pattern/` |
| Figure 5 and Table 6b | `patterns.py`, `pattern_rmst.py`, `pattern_survival.py` | `psurv/pattern_survival.csv`, `psurv/table6b.csv`, `psurv/pattern_rmst_checks.csv` |
| Figure S4 and Table S4 | `competing.py`, `competing_risks.R` | `diagnostics/S4.csv`, `diagnostics/S4_cif.csv` |
| Figures S5 and S6 and Table S6 | `models.py`, `trajectory.py`, `post_report.py` | `trajectory/menopause_outcome_*.csv`, `cvd/categorical.csv` |
| Figure S7 | `patterns.py`, `pattern_survival.py` | `psurv/km_curves.csv`, `psurv/km_risk.csv` |
| Table S7 | `models.py`, `joint_models.py` | `rmst/sensitivity_hr.csv`, `rmst/sensitivity_interaction.csv` |
| Table S8 | `survival_models.py`, `exploratory.py` | `rmst/exploratory_path.csv` |
| Tables S9–S11 | `report_timing.py`, `survival_models.py`, `models.py`, `patterns.py` | First-report models above, `link/switches.csv` and archived comparisons in `reconciled/` |

## How to interpret the inputs

The first 17 rows of Table 1 retain the original baseline summaries. The three reproductive-history rows come from the study flow file. Table S1 retains the six cohorts’ panel, valid FI, baseline, clustering and mixture counts. The linkage, exclusions and GEE counts are updated from the three reproductive-history cohorts. Blank placeholders in the descriptive files are populated during table generation.

The six-cohort continuous FI models use attained age. The binary comparator uses follow-up time with baseline age bands. The discrimination analysis estimates both versions within the same five folds and derives cut points within each training fold. Cluster diagnostics refit masked k-means. The mixture memberships and fitted mixture curves come from the harmonised study inputs. No original participant assignments are distributed.

The joint exposure models start at the later of the first FI assessment and first qualifying menopause report. The reference group has menopause at 45–60 years and FI at or below the linked cohort median. Table 5 estimates standardised restricted mean survival from age 60 to 85. Table 6b uses a different population and compares disease patterns with women having none of the three conditions. Pattern projections use age and pattern alone. Figure 5 uses staggered markers for overlapping curves without shifting any survival estimates.

In the pattern sensitivity files, `v13_` identifies the basic model before complete-case restriction. `cc_` and `adj_` identify basic and adjusted estimates in the same complete cases. The prefix is retained to make comparisons with the original output possible.

In Tables S9–S11 the first-report estimates are refitted. The cross-wave reconciled estimates and HRS month-based estimates are fixed comparisons. `reconciled/first_only_bootstrap.csv` is a separate numerical check on the HRS fixed-profile estimate. Table notes and figure legends describe the original study sample.

## Reporting scripts

`display/tables.py` assembles all table cells before rounding for display. `display/figures.py` draws Figures 1, 3, 4, S1–S4 and S7. `display/plots.py` draws Figures 2, S5 and S6. `display/survival.py` draws Figure 5. Colours and symbols are defined in `display/style.py`. Table titles and notes are in `aggregates/table_layout.json`. The [legends](FIGURE_LEGENDS.md) describe the individual panels.

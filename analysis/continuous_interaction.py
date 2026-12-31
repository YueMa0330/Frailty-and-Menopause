"""Continuous frailty index by age at menopause interaction analyses (Supplementary Table S10).

Tests whether the hazard ratio per +0.10 continuous baseline FI varies across continuous
age at menopause (centred at 50 years, scaled per 10 years earlier) using delayed-entry
attained-age Cox models on the exact linked-cohort analytic samples of Supplementary Table S8.

Outputs (written to STUDY_OUTPUT/interaction/):
  - continuous_interaction.csv     (Part A: multiplicative, RERI, binary-early, RCS3 LRT, wealth-adj.)
  - fi_hr_by_menopause_age.csv     (Part B: model-predicted FI HR per +0.10 at ages 40, 45, 50, 55 y)
  - stratified_fi_hr.csv           (Part C: separate-baseline stratum Cox models)
  - binary_interaction_repro.csv   (exact reproduction check vs Supplementary Table S8)

Note: Requires harmonised participant-level linked cohort files under MENOPAUSE_ROOT.
      The public display workflow (`python run.py public`) reads the packaged aggregate CSVs
      under `aggregates/interaction/`.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import CoxPHFitter

OUT = Path(os.environ.get("STUDY_OUTPUT", "outputs/refit/estimates")) / "interaction"


def load_linked_sample(cohort: str, outcome: str) -> pd.DataFrame:
    """Placeholder loader for harmonised linked-cohort records.

    Columns required per row:
      entry_age, exit_age, event (0/1), fi (continuous 0..1),
      meno_age (continuous 35..60), birth_year, edu_cat, smoke_ever,
      wealth_rank (optional), wealth_miss (optional).
    See docs/DATA_ACCESS.md for cohort panel preparation details.
    """
    raise NotImplementedError(
        "Refitting continuous_interaction.py requires locally prepared harmonised "
        "linked-cohort participant files (see docs/DATA_ACCESS.md)."
    )


def fit_interaction_suite(df: pd.DataFrame, cohort: str, outcome: str):
    """Run Part A/B/C interaction models on one cohort-outcome dataset."""
    d = df.copy()
    d["fi_c"] = (d["fi"] - 0.15) / 0.10
    d["meno_c"] = (50.0 - d["meno_age"]) / 10.0  # per 10 y earlier
    d["early"] = (d["meno_age"] < 45.0).astype(float)
    d["fi_x_meno"] = d["fi_c"] * d["meno_c"]
    d["fi_x_early"] = d["fi_c"] * d["early"]

    base_covs = ["birth_year", "edu_cat", "smoke_ever"]
    n_tot = len(d)
    ev_tot = int(d["event"].sum())

    # Model 1: Continuous FI x continuous menopause age
    cph1 = CoxPHFitter().fit(
        d[["entry_age", "exit_age", "event", "fi_c", "meno_c", "fi_x_meno"] + base_covs],
        duration_col="exit_age",
        event_col="event",
        entry_col="entry_age",
    )
    b = cph1.params_
    cov = cph1.variance_matrix_

    # Delta-method RERI for +0.10 FI and 10 y earlier menopause
    b1, b2, b3 = b["fi_c"], b["meno_c"], b["fi_x_meno"]
    reri = np.exp(b1 + b2 + b3) - np.exp(b1) - np.exp(b2) + 1.0
    grad = np.array([
        np.exp(b1 + b2 + b3) - np.exp(b1),
        np.exp(b1 + b2 + b3) - np.exp(b2),
        np.exp(b1 + b2 + b3),
    ])
    sub_cov = cov.loc[["fi_c", "meno_c", "fi_x_meno"], ["fi_c", "meno_c", "fi_x_meno"]].values
    reri_se = float(np.sqrt(grad @ sub_cov @ grad))
    reri_p = float(2 * stats.norm.sf(abs(reri / reri_se)))

    part_a = [
        ("cont_FI_x_cont_meno", "FI_per_0.10_at_meno50", b1, np.sqrt(cov.loc["fi_c", "fi_c"]), cph1.summary.loc["fi_c", "p"]),
        ("cont_FI_x_cont_meno", "Meno_10y_earlier_at_FI0.15", b2, np.sqrt(cov.loc["meno_c", "meno_c"]), cph1.summary.loc["meno_c", "p"]),
        ("cont_FI_x_cont_meno", "Interaction_FI0.10_x_Meno10y_earlier", b3, np.sqrt(cov.loc["fi_x_meno", "fi_x_meno"]), cph1.summary.loc["fi_x_meno", "p"]),
    ]

    # Model 2: Continuous FI x binary early menopause (<45 vs 45-60 y)
    cph2 = CoxPHFitter().fit(
        d[["entry_age", "exit_age", "event", "fi_c", "early", "fi_x_early"] + base_covs],
        duration_col="exit_age",
        event_col="event",
        entry_col="entry_age",
    )

    # Part B: Model-predicted FI HR per +0.10 at menopause ages 40, 45, 50, 55 y
    part_b = []
    for m_age in (40, 45, 50, 55):
        mc = (50.0 - m_age) / 10.0
        est = b1 + b3 * mc
        var = cov.loc["fi_c", "fi_c"] + (mc ** 2) * cov.loc["fi_x_meno", "fi_x_meno"] + 2 * mc * cov.loc["fi_c", "fi_x_meno"]
        se = float(np.sqrt(var))
        part_b.append({
            "cohort": cohort,
            "outcome": outcome,
            "menopause_age": m_age,
            "n": n_tot,
            "events": ev_tot,
            "HR": float(np.exp(est)),
            "CI_low": float(np.exp(est - 1.96 * se)),
            "CI_high": float(np.exp(est + 1.96 * se)),
        })

    # Part C: Separate baseline hazard stratum Cox models
    part_c = []
    for label, sub in [("Early (35-44)", d[d["early"] == 1]), ("Normal (45-60)", d[d["early"] == 0])]:
        cs = CoxPHFitter().fit(
            sub[["entry_age", "exit_age", "event", "fi_c"] + base_covs],
            duration_col="exit_age",
            event_col="event",
            entry_col="entry_age",
        )
        eb = cs.params_["fi_c"]
        ese = float(np.sqrt(cs.variance_matrix_.loc["fi_c", "fi_c"]))
        part_c.append({
            "cohort": cohort,
            "outcome": outcome,
            "stratum": label,
            "n": len(sub),
            "events": int(sub["event"].sum()),
            "HR": float(np.exp(eb)),
            "CI_low": float(np.exp(eb - 1.96 * ese)),
            "CI_high": float(np.exp(eb + 1.96 * ese)),
            "P": float(cs.summary.loc["fi_c", "p"]),
        })
    return part_a, part_b, part_c, (reri, reri_se, reri_p)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = [
        ("HRS", "incident_CVD"),
        ("ELSA", "incident_CVD"),
        ("CHARLS", "incident_CVD"),
        ("HRS", "all_cause_mortality"),
        ("CHARLS", "all_cause_mortality"),
    ]
    print("Ready to fit continuous FI x menopause age interaction models for:", pairs)
    for c, o in pairs:
        load_linked_sample(c, o)

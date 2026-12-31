"""First eligible menopause report in the sources underlying cmm_baseline.

The wave identifies the earliest contributing usable record. The vetted exposure
may reflect a later consensus (HRS and ELSA) or discordance check (all cohorts).
Neither age at menopause nor a retrospective life-history event date is the
calendar time of the first eligible record. No records are saved by this module.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from settings import ROOT

SOURCES = {
    "HRS": (
        "hrs_menopause_raw_core_person_v1.csv",
        "direct_age_first_wave",
        "raw_age_primary",
        {9: 2008, 10: 2010, 11: 2012, 12: 2014, 13: 2016, 14: 2018, 15: 2020},
    ),
    "CHARLS": (
        "charls_menopause_person_reconciled_v2.csv",
        "menopause_source_wave",
        "menopause_age_raw",
        {1: 2011, 2: 2013, 3: 2015, 4: 2018},
    ),
    "ELSA": (
        "elsa_menopause_raw_join_v2.csv",
        "menopause_source_waves",
        "menopause_age_raw",
        {4: 2008, 6: 2012, 7: 2014, 8: 2016, 9: 2018, 10: 2021},
    ),
}


@lru_cache(None)
def _timing(c, root):
    file, wave, value, years = SOURCES[c]
    t = pd.read_csv(
        Path(root) / "derived" / file, usecols=["id", wave, value], low_memory=False
    )
    t = t.dropna(subset=[value, wave, "id"]).copy()
    t["pid"] = pd.to_numeric(t.id, errors="raise").astype("int64")
    t["report_wave"] = (
        t[wave].astype(str).map(lambda a: min(int(float(x)) for x in a.split(";")))
    )
    t["report_year"] = t.report_wave.map(years)
    if t.report_year.isna().any():
        raise ValueError("Unmapped report wave for " + c)
    return t.rename(columns={value: "source_age"}).set_index(
        "pid", verify_integrity=True
    )[["report_wave", "report_year", "source_age"]]


def add_report_timing(df, root=ROOT):
    """Return row-aligned copy with report_wave, report_year, report_age.

    Inputs are cohort, pid (or id), birth_year and optionally menopause_age.
    If supplied, exposure ages must agree with the vetted original. Uses nominal
    years throughout. A later-of baseline rule must be applied by the caller.
    """
    z = df.copy()
    ids = pd.to_numeric(z["pid" if "pid" in z else "id"], errors="raise").astype(
        "int64"
    )
    if not z.cohort.isin(SOURCES).all():
        raise ValueError("Unsupported cohort")
    wave = np.zeros(len(z), dtype=int)
    year = wave.copy()
    for c in z.cohort.unique():
        mask = z.cohort.eq(c).to_numpy(dtype=bool)
        u = _timing(c, str(root)).reindex(ids[mask].to_numpy())
        if u.report_wave.isna().any():
            raise ValueError(f"{c} unmatched reports: {u.report_wave.isna().sum()}")
        if "menopause_age" in z:
            unequal = ~np.isclose(
                u.source_age.to_numpy(float),
                z.loc[mask, "menopause_age"].to_numpy(float),
                rtol=0,
                atol=1e-8,
            )
            if unequal.any():
                raise ValueError(f"{c} menopause age mismatches: {unequal.sum()}")
        wave[mask] = u.report_wave.to_numpy(int)
        year[mask] = u.report_year.to_numpy(int)
    z["report_wave"] = wave
    z["report_year"] = year
    z["report_age"] = year - pd.to_numeric(z.birth_year, errors="raise").to_numpy(float)
    return z

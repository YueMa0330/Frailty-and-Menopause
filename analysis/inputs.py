"""Select the first usable menopause report before applying age filters."""

import cohort_reader as inc
import exploratory as jr
import pattern_sensitivity as ps
import pattern_survival as pv
import post_report as po
import rmst_analysis as rm
from settings import OUT as V
from settings import RAW as raw
from settings import ROOT as root

inc.RAW = raw
from functools import lru_cache

import numpy as np
import pandas as pd
from baseline_smoking import KEY, add_smoking
from report_timing import SOURCES

j = rm.jm
tr = po.tr
ID = j.KEYS
C = j.COHORTS
files = {
    "HRS": (
        "hrs_menopause_raw_core_reports_v1.csv",
        "id",
        "wave",
        "exact_age_usable_natural",
    ),
    "CHARLS": (
        "charls_menopause_wave_raw_join.csv",
        "id_charls",
        "wave",
        "menopause_age_candidate",
    ),
    "ELSA": (
        "elsa_menopause_raw_reports_v2.csv",
        "id",
        "source_wave",
        "natural_age_candidate",
    ),
}


def save(d, name):
    p = V / (name + ".csv")
    p.parent.mkdir(exist_ok=True)
    pd.DataFrame(d).to_csv(p, index=False)


@lru_cache(None)
def source(c):
    file, i, w, a = files[c]
    u = (
        pd.read_csv(root / "derived" / file, usecols=[i, w, a], low_memory=False)
        .dropna(subset=[a])
        .rename(columns={i: "pid", w: "report_wave", a: "menopause_age"})
    )
    u.pid = pd.to_numeric(u.pid).astype("int64")
    assert not u.duplicated(["pid", "report_wave"]).any()
    first = u.sort_values("report_wave", kind="stable").drop_duplicates("pid").copy()
    first["report_year"] = first.report_wave.map(SOURCES[c][3])
    assert first.report_year.notna().all()
    first = first[first.menopause_age.between(30, 60)]
    d, _ = inc.load_panel(c)
    d = d.rename(columns={"id": "pid"})
    d.pid = d.pid.astype("int64")
    z = pd.read_csv(
        raw / (c.lower() + ".csv"),
        usecols=lambda x: (
            x.split(" (")[0].strip() in [KEY[c], "wave", "ragender", "smokev"]
        ),
        low_memory=False,
    )
    z.columns = [x.split(" (")[0].strip() for x in z]
    z = z.rename(columns={KEY[c]: "pid", "smokev": "ever"})
    z.pid = z.pid.astype("int64")
    d = d.merge(z, on=["pid", "wave"], validate="1:1")
    d = d[d.ragender.eq(0)].copy()
    assert d.ever.dropna().isin([0, 1]).all()
    b = (
        d.sort_values(["pid", "wave"])
        .drop_duplicates("pid")
        .merge(first, on="pid", validate="1:1")
    )
    b["report_age"] = b.report_year - b.birth_year
    print(
        c,
        "raw with age",
        len(b),
        "outside dates",
        b.menopause_age.gt(b.report_age).sum(),
        "death records",
        b.death_year.notna().sum(),
        flush=True,
    )
    return d, b


@lru_cache(None)
def wide():
    x = pd.concat([source(c)[1] for c in C], ignore_index=True)
    return x[x.age.between(45, 90)].copy()


@lru_cache(None)
def linked():
    f = j.panel(j.V4).drop_duplicates(ID).rename(columns={"agey_std": "entry"})
    t = []
    frames = []
    for c in C:
        q = wide().query("cohort==@c")
        l = f.merge(q, on=ID, validate="1:1")
        s = l[l.menopause_age.between(35, 60) & l.menopause_age.lt(l.entry)].copy()
        assert s.birth_year.notna().all()
        a = add_smoking(s.dropna(subset=["education"]))
        assert a.smoke_matched.all()
        a["birth_c"] = a.birth_year - 1950
        a["birth"] = a.birth_c / 10
        a["med"] = a.loc[a.baseline_ever.notna(), "fi"].median()
        a["grp"] = a.menopause_age.lt(45).astype(int) + 2 * a.fi.gt(a.med).astype(int)
        a["fi_age"] = a.entry
        a["entry_wave"] = np.maximum(a.wave_std, a.report_wave)
        a["entry_age"] = np.maximum(a.fi_age, a.report_age)
        print(
            c,
            "earlier-than-onset records",
            sum(a.report_age < a.menopause_age),
            "n",
            len(a),
            flush=True,
        )
        t.append(
            dict(
                cohort=c,
                broad=len(q),
                mean=q.menopause_age.mean(),
                sd=q.menopause_age.std(),
                early=q.menopause_age.lt(45).sum(),
                linked=len(l),
                prior=len(s),
                missedu=s.education.isna().sum(),
                miss_smoke=a.smoke_missing.sum(),
                complete=a.baseline_ever.notna().sum(),
                threshold=a.med.iloc[0],
                first_after_FI=(
                    a.report_wave.gt(a.wave_std) & a.baseline_ever.notna()
                ).sum(),
                deaths=q.death_year.le(2020).sum(),
            )
        )
        frames.append(a)
    save(t, "link/flow")
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    a = linked()
    print(pd.read_csv(V / "link/flow.csv").to_string(index=False))
    for c in ("HRS", "CHARLS"):
        b = rm.mortality(a[a.cohort.eq(c) & a.baseline_ever.notna()])
        print(c, len(b), b.event.sum(), b.groupby("grp").event.agg(["size", "sum"]))

__all__ = [
    "C",
    "ID",
    "V",
    "root",
    "files",
    "source",
    "linked",
    "wide",
    "j",
    "po",
    "rm",
    "jr",
    "tr",
    "ps",
    "pv",
    "np",
    "pd",
    "save",
    "SOURCES",
]

"""Disease risk sets and categorical sensitivity analyses."""

import joint_models as joint
import pandas as pd
import trajectory as tr

ID = joint.KEYS
# Nominal survey years used ONLY for the supplementary age-quality check.
# CHARLS wave 6 encompasses 2021-23, represented here by its midpoint.
YEAR = {
    "HRS": {w: 1990 + 2 * w for w in range(5, 16)},
    "ELSA": {w: 2000 + 2 * w for w in range(1, 10)},
    "CHARLS": {1: 2011, 2: 2013, 3: 2015, 4: 2018, 5: 2020, 6: 2022},
}


def risk(b, p, q, items, post):
    # One cohort at a time. Use every recorded positive through entry, even
    # when FI is unavailable. After entry use eligible FI visits only as in v13.
    z = b.set_index("pid").copy()
    if post:
        z["entry"] = z.entry_age
        pre = p.loc[p.wave_std.le(p.entry_wave)]
        fu = q.loc[q.wave_std.gt(q.entry_wave)]
    else:
        pre = q.loc[q.wave_std.eq(q.fi_wave)]
        fu = q.loc[q.wave_std.gt(q.fi_wave)]
    prior = pre.loc[pre[items].eq(1).any(axis=1), "pid"].unique()
    prior_fi = pre.loc[pre[items].eq(1).any(axis=1) & pre.eligible, "pid"].unique()
    hit = fu.loc[fu[items].eq(1).any(axis=1)].drop_duplicates("pid").set_index("pid")
    last = fu.drop_duplicates("pid", keep="last").set_index("pid")
    z = z.loc[~z.index.isin(prior)].copy()
    z["event"] = z.index.isin(hit.index).astype(int)
    z["stop"] = hit.agey_std.reindex(z.index).fillna(last.agey_std)
    z["stop_wave"] = hit.wave_std.reindex(z.index).fillna(last.wave_std)
    a = dict(
        n_initial=len(b),
        n_prior=len(prior),
        n_prior_only_outside_eligible_fi=len(prior) - len(prior_fi),
        n_no_later_visit=int(z.stop.isna().sum()),
        n_nonpositive_time=int(z.stop.le(z.entry).sum()),
    )
    z = z.loc[z.stop.gt(z.entry)].copy()
    assert sum(
        a[t] for t in ("n_prior", "n_no_later_visit", "n_nonpositive_time")
    ) + len(z) == len(b)
    assert (z.stop_wave > (z.entry_wave if post else z.wave_std)).all()
    if post:
        assert (z.stop > z.report_age).all() and (z.stop > z.fi_age).all()
    through = q.loc[q.wave_std.le(q.pid.map(z.stop_wave))]
    for term in ["nonincrease", "year_discrepancy", "bad_age"]:
        z[term] = z.index.isin(through.loc[through[term], "pid"])
        a["n_" + term] = int(z[term].sum())
    a.update(
        n=len(z),
        events=int(z.event.sum()),
        person_years=float((z.stop - z.entry).sum()),
        n_report_wave_after_fi=int((z.report_wave > z.wave_std).sum()),
        n_entry_age_delayed=int((z.entry > z.fi_age).sum()),
    )
    return z.reset_index(), a


def categorical(z, cohort, outcome, scenario):
    for c, s, d in tr.samples(z):
        if c != cohort:
            continue
        w = d.copy().reset_index(drop=True)
        w["start"] = w.entry
        X = pd.DataFrame(
            {
                "early_<45": w.menopause_age.lt(45).astype(int),
                "late_>=55": w.menopause_age.ge(55).astype(int),
            }
        )
        fit = tr.fit(w, X)
        for term in X:
            a = fit.summary.loc[term]
            yield dict(
                scenario=scenario,
                cohort=c,
                sample=s,
                outcome=outcome,
                n_women=len(w),
                n_events=int(w.event.sum()),
                adjustment=tr.ADJ,
                contrast=term,
                hr=a["exp(coef)"],
                ci_low=a["exp(coef) lower 95%"],
                ci_high=a["exp(coef) upper 95%"],
                p_value=a.p,
                reference="45-54",
            )

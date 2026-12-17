"""Check linked sample sizes and menopause report timing."""

from inputs import ID, C, files, j, linked, pd, root, save, source, wide

f = pd.read_csv(
    j.V4, usecols=ID + ["fi", "n_def", "wave_std", "agey_std"], low_memory=False
)
f = f[f.cohort.isin(C)].copy()
f.pid = pd.to_numeric(f.pid).astype("int64")
l = linked()
q = wide()
out = []
for c in C:
    t = q[q.cohort == c]
    s = l[(l.cohort == c) & l.baseline_ever.notna()]
    p = f[(f.cohort == c) & f.pid.isin(t.pid)]
    miss = p[~p.pid.isin(p.loc[p.fi.between(0, 1), "pid"])]
    top = t[t.menopause_age > t.report_age]
    bad = s[s.menopause_age > s.report_age]
    print(
        c,
        t.education_source.unique(),
        t.report_year.value_counts().to_dict(),
        len(top),
        len(bad),
        bad.eval("menopause_age-report_age").value_counts().to_dict(),
        len(t) - p.pid.nunique(),
        miss.pid.nunique(),
        miss.n_def.max(),
        flush=True,
    )
    assert miss.n_def.max() < 10 or miss.empty
    out.append(
        dict(
            cohort=c,
            broad=len(t),
            broad_onset_gt_nominal_age=len(top),
            first_fi_eligible_onset_gt_nominal_age=len(bad),
            no_FI=miss.pid.nunique(),
            max_def=miss.n_def.max(),
            unmatched=len(t) - p.pid.nunique(),
            initial_age_mean=t.age.mean(),
            education=t.education_source.iloc[0],
            earliest_year=t.report_year.min(),
            latest_year=t.report_year.max(),
            min_death=source(c)[0].death_year.min(),
            max_death=source(c)[0].death_year.max(),
        )
    )
    if c == "CHARLS":
        a = pd.read_csv(root / "derived" / files[c][0], low_memory=False).rename(
            columns={"id_charls": "pid", "wave": "report_wave"}
        )
        a.pid = pd.to_numeric(a.pid).astype("int64")
        print(
            t.merge(
                a, on=["pid", "report_wave"]
            ).menopause_age_candidate_source.value_counts()
        )
save(out, "link/source_checks")

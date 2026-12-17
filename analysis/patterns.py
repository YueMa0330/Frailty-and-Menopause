"""Fit disease-pattern odds, mortality and survival models."""

from inputs import C, np, pd, ps, pv, save, wide


def patterns():
    b = wide().copy()
    b = b[b.menopause_age.between(35, 60) & b.menopause_age.lt(b.age)].copy()
    assert b.birth_year.notna().all()
    cv = b.heart.eq(1) | b.stroke.eq(1)
    known = (
        (cv | (b.heart.eq(0) & b.stroke.eq(0)))
        & b.diabetes.notna()
        & b.hypertension.notna()
    )
    idx = (
        cv.astype(int)
        + 2 * b.hypertension.eq(1).astype(int)
        + 4 * b.diabetes.eq(1).astype(int)
    )
    b["pattern"] = idx.map(
        dict(
            enumerate(
                [
                    "NoCMD",
                    "CVD",
                    "HTN",
                    "CVD+HTN",
                    "DM",
                    "CVD+DM",
                    "HTN+DM",
                    "CVD+HTN+DM",
                ]
            )
        )
    ).where(known)
    b["death"] = (b.death_year.le(2020) & b.age_death.notna()).astype(int)
    b["exit_age"] = np.where(b.death.eq(1), b.age_death, 2020 - b.birth_year)
    b["entry_age"] = np.maximum(b.age, b.report_age)
    b["fu_years"] = b.exit_age - b.entry_age
    b["complete"] = b[["education", "ever"]].notna().all(axis=1)
    tab = []
    hr = []
    allhr = []
    flow = []
    out = {
        name: []
        for name in [
            "km_curves",
            "km_risk",
            "km_checks",
            "table6b",
            "pattern_survival",
            "pattern_rmst_checks",
        ]
    }
    for c in C:
        d = b[b.cohort.eq(c)]
        z = d.dropna(subset=["pattern"])
        tab.append(ps.compare(z))
        f = d[d.fu_years.gt(0)].copy()
        u = f.dropna(subset=["pattern"])
        flow.append(
            dict(
                cohort=c,
                n=len(d),
                known=len(z),
                complete=z.complete.sum(),
                after_entry=len(f),
                deaths=f.death.sum(),
                known_surv=len(u),
                cc_surv=u.complete.sum(),
                predate=(d.wave < d.report_wave).sum(),
            )
        )
        if c == "ELSA":
            continue
        hr.append(ps.compare(u, 30))
        allhr.append(ps.compare(u, 1))
        f["id"] = f.pid
        f["initial_age"] = f.age
        f["age"] = f.entry_age
        data = (*pv.s7(f, c, pv.TICKS[c]), *pv.table6b(f, c, pv.SEEDS[c]))
        for name, t in zip(out, data):
            out[name].append(t)
        print(c, data[-1].to_string(index=False), flush=True)
    for name, t in out.items():
        save(pd.concat(t), "psurv/" + name)
    for k, d, fn, measure in [
        ("table6a_sensitivity", tab, "table6a", "OR"),
        ("tableS5_timing", hr, "pattern_hr", "HR"),
        ("tableS5_all", allhr, "all_hr", "HR"),
    ]:
        f = pd.concat(d)
        save(f, "pattern/" + k)
        save(ps.primary(f, measure).rename(columns={"HR": "hr"}), "pattern/" + fn)
    save(flow, "pattern/flow")


if __name__ == "__main__":
    patterns()

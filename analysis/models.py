"""Fit GEE, mixture membership, incident disease, joint exposures and sensitivities."""

from inputs import ID, C, V, j, linked, np, pd, po, rm, root, save, tr, wide
from scipy.stats import norm
from statsmodels.api import Logit


def membership():
    path = root / "submission/release_v9/results"
    x = pd.read_csv(path / "fi_gbtm_assignments.csv", dtype={"pid": str})
    y = pd.read_csv(
        path / "sociodem_person.csv.gz",
        usecols=["id", "cohort", "edu"],
        dtype={"id": str},
    ).rename(columns={"id": "pid"})
    for t in [x, y]:
        t.drop(index=t[~t.cohort.isin(C)].index, inplace=True)
        t.pid = pd.to_numeric(t.pid).astype("int64")
    g = x.merge(y, on=ID, how="left", validate="1:1").merge(
        wide()[ID + ["menopause_age"]], on=ID, validate="1:1"
    )
    g.edu = pd.to_numeric(g.edu, errors="coerce")
    g["earlier"] = (50 - g.menopause_age) / 10
    g["const"] = 1.0
    g["edu2"] = g.edu.eq(2).astype(float)
    g["edu3"] = g.edu.eq(3).astype(float)
    rows = []
    for c in C:
        q = g[g.cohort == c]
        for k in sorted(set(q.group) - {1}):
            d = q[q.group.isin([1, k])]
            row = dict(cohort=c, group=k)
            for key, z in [("", d), ("cc_", d[d.edu.isin([1, 2, 3])])]:
                m = Logit(
                    z.group.eq(k).astype(float), z[["const", "earlier", "edu2", "edu3"]]
                ).fit(maxiter=500, disp=False)
                assert m.mle_retvals["converged"]
                b = m.params.earlier
                s = m.bse.earlier
                row.update(
                    {
                        key + name: v
                        for name, v in zip(
                            ["n", "OR", "lo", "hi", "p"],
                            [
                                len(z),
                                np.exp(b),
                                np.exp(b - 1.96 * s),
                                np.exp(b + 1.96 * s),
                                2 * norm.sf(abs(b / s)),
                            ],
                        )
                    }
                )
            rows.append(row)
    save(rows, "link/membership")


def run():
    allb = linked()
    b = allb.dropna(subset=["baseline_ever"]).copy()
    p = pd.read_csv(
        j.V5,
        usecols=ID
        + ["agey_std", "wave_std", "fi", "hearte_def", "stroke_def", "diabe_def"],
        low_memory=False,
    )
    p = p[p.cohort.isin(C)].dropna(subset=["pid", "wave_std"]).copy()
    p.pid = pd.to_numeric(p.pid).astype("int64")
    p = (
        p.merge(
            allb[ID + ["wave_std", "birth_year", "entry_wave"]].rename(
                columns={"wave_std": "fi_wave"}
            ),
            on=ID,
            validate="m:1",
        )
        .sort_values(ID + ["wave_std"])
        .reset_index(drop=True)
    )
    assert not p.duplicated(ID + ["wave_std"]).any()
    p["eligible"] = (
        p.fi.between(0, 1)
        & p.agey_std.gt(40)
        & p.agey_std.le(95)
        & p.wave_std.ge(p.fi_wave)
    )
    q = p[p.eligible].copy()
    q["year"] = [po.YEAR[c][w] for c, w in zip(q.cohort, q.wave_std)]
    q["nonincrease"] = q.groupby(ID).agey_std.diff().le(0)
    q["year_discrepancy"] = (q.birth_year + q.agey_std - q.year).abs().gt(2)
    q["bad_age"] = q.nonincrease | q.year_discrepancy
    g = q.merge(
        b[
            ID
            + [
                "menopause_age",
                "birth_c",
                "education",
                "smoking",
                "hysterectomy",
                "report_age",
                "report_wave",
            ]
        ],
        on=ID,
        validate="m:1",
    )
    g["age_c"] = g.agey_std - 60
    g["age_c2"] = g.age_c**2
    g["meno_c"] = g.menopause_age - 50
    g["age_x_meno"] = g.age_c * g.meno_c
    tr.OUT = V / "trajectory"
    tr.gee_models(g[g.wave_std.ge(g.entry_wave)].reset_index(drop=True))
    tr.OUT = V / "trajectory/retrospective"
    tr.OUT.mkdir(exist_ok=True)
    tr.gee_models(g)
    membership()
    w = j.add_wealth(b)
    hr = []
    ints = []
    sens = []
    sint = []
    validation = []
    flow = []
    cats = []
    spl = []
    audit = []
    for c in C:
        ac, bc, wc, pc, qc = [t[t.cohort.eq(c)].copy() for t in [allb, b, w, p, q]]

        def disease(x, items):
            return po.risk(
                x, pc[pc.pid.isin(x.pid)], qc[qc.pid.isin(x.pid)], items, True
            )

        for out in [j.CVD] if c == "ELSA" else [j.CVD, j.MORT]:
            if out == j.CVD:
                ep = lambda x: disease(x, tr.ITEMS["cvd"])[0]
            else:
                ep = rm.mortality
            d = ep(bc)
            e = ep(ac)
            f = ep(wc)
            assert np.array_equal(d.pid, f.pid)
            h, i, a, _ = j.results(d, out, verify=True)
            hr.extend(h)
            ints.append(i)
            validation.append(a)
            print(c, out, len(d), d.event.sum(), flush=True)
            scenarios = {
                "wealth": (f, True),
                "wealth_complete": (f.dropna(subset=["wealth"]), True),
            }
            for v in [0, 1]:
                scenarios["missing_smoking_as_" + str(v)] = (
                    e.assign(smoking=e.baseline_ever.fillna(v), smoke_missing=0),
                    False,
                )
            valid = pc.loc[
                pc.wave_std.eq(pc.entry_wave)
                & pc.hearte_def.notna()
                & pc.stroke_def.notna(),
                "pid",
            ]
            complete = d[d.pid.isin(valid)]
            if out == j.CVD:
                scenarios["complete_baseline_CVD"] = (complete, False)
                scenarios["age_check"] = (d[~d.bad_age], False)
            scenarios["report_age_check"] = (d[d.menopause_age <= d.report_age], False)
            audit.append(
                dict(
                    cohort=c,
                    outcome=out,
                    n=len(d),
                    events=d.event.sum(),
                    years=(d.stop - d.entry).sum(),
                    delayed=(d.entry > d.fi_age).sum(),
                    onset_after_report=(d.menopause_age > d.report_age).sum(),
                    complete_cvd_entry=len(complete),
                    age_issue=d.bad_age.sum() if out == j.CVD else None,
                )
            )
            for lab, (data, extra) in scenarios.items():
                h, i, _, _ = j.results(data, out, wealth=extra)
                fields = dict(
                    scenario=lab,
                    wealth_missing=data.wealth.isna().sum() if extra else None,
                )
                sens.extend(dict(**r, **fields) for r in h)
                sint.append(dict(**i, **fields))
        for outcome, items in tr.ITEMS.items():
            z, a = disease(bc, items)
            flow.append(dict(cohort=c, outcome=outcome, **a))
            cats.extend(po.categorical(z, c, outcome, "first_report"))
            if outcome == "cvd":
                cats.extend(po.categorical(z[~z.bad_age], c, outcome, "age_check"))
            for co, sample, data in tr.samples(z):
                if co != c:
                    continue
                data = data.reset_index(drop=True)
                data["start"] = data.entry
                X = pd.DataFrame(
                    tr.spline(data.menopause_age),
                    columns=["rcs" + str(i) for i in range(5)],
                )
                model = tr.fit(data, X)
                beta = model.params_.loc[X.columns].to_numpy()
                cov = model.variance_matrix_.loc[X.columns, X.columns].to_numpy()
                grid = np.arange(40, 58.01, 0.5)
                for ma, row in zip(grid, tr.spline(grid)):
                    lp = row @ beta
                    se = np.sqrt(max(0, row @ cov @ row))
                    spl.append(
                        dict(
                            cohort=c,
                            sample=sample,
                            outcome=outcome,
                            n_women=len(data),
                            n_events=int(data.event.sum()),
                            menopause_age=ma,
                            reference_age=50,
                            hr=np.exp(lp),
                            ci_low=np.exp(lp - 1.96 * se),
                            ci_high=np.exp(lp + 1.96 * se),
                        )
                    )
        for k, t in [
            ("rmst/joint_hr", hr),
            ("rmst/interaction", ints),
            ("rmst/sensitivity_hr", sens),
            ("rmst/sensitivity_interaction", sint),
            ("cvd/validation", validation),
            ("cvd/eligibility", flow),
            ("cvd/audit", audit),
            ("cvd/categorical", cats),
            ("trajectory/menopause_outcome_rcs_recalculated", spl),
        ]:
            save(t, k)
        save(
            [r for r in cats if r["scenario"] == "first_report"],
            "trajectory/menopause_outcome_categorical_sensitivity",
        )
    assert len(hr) == 20 and len(spl) == 555


if __name__ == "__main__":
    run()

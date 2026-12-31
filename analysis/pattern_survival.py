"""Kaplan–Meier curves and paired bootstrap projections for Supplementary Table S13."""

import numpy as np
import pandas as pd
from pattern_models import PAT
from pattern_rmst import AGE, GRID, SEEDS as SEEDS, Model, spline
from statsmodels.api import GLM, families
from statsmodels.duration.survfunc import SurvfuncRight

DRAWS = 1000
TICKS = {"HRS": [0, 3, 6, 9, 12], "CHARLS": [0, 3, 6, 9]}
MEASURES = ["rmst85", "yll85", "rmst100", "yll100"]


def km(d, end):
    t, e = d.fu_years.to_numpy(float), d.death.to_numpy(int)
    assert np.isfinite(t).all() and (t > 0).all() and np.isin(e, [0, 1]).all()
    times = np.unique(np.r_[0.0, t[(t <= end) & (e == 1)], float(end)])
    risk = np.array([(t >= u).sum() for u in times])
    events = np.array([e[t == u].sum() for u in times])
    assert risk.min() >= 100 and (events <= risk).all()
    mortality = 1 - np.cumprod(1 - events / risk)
    assert (np.diff(mortality) >= 0).all()
    reference = SurvfuncRight(t, e)
    index = np.searchsorted(reference.surv_times, times, side="right")
    np.testing.assert_allclose(
        mortality, 1 - np.r_[1.0, reference.surv_prob][index], atol=1.0e-12
    )
    return pd.DataFrame(
        dict(year=times, n_risk=risk, deaths=events, mortality=mortality)
    )


def s7(d, cohort, ticks):
    curves, risks, checks = [], [], []
    for early, label in [(True, "35–44"), (False, "45–60")]:
        s = d[d.menopause_age.lt(45).eq(early)]
        key = dict(cohort=cohort, menopause_age=label)
        line = km(s, ticks[-1])
        curves.append(line.assign(**key))
        for year in ticks:
            risks.append(dict(**key, year=year, n_risk=int(s.fu_years.ge(year).sum())))
        assert line.deaths.sum() == s.loc[s.fu_years.le(ticks[-1]), "death"].sum()
        checks.append(
            dict(
                **key,
                n=len(s),
                deaths=int(s.death.sum()),
                missing_pattern=int(s.pattern.isna().sum()),
                person_years=s.fu_years.sum(),
                max_followup=s.fu_years.max(),
                horizon=ticks[-1],
                ticks=" ".join(map(str, ticks)),
                deaths_displayed=int(line.deaths.sum()),
                final_risk=int(line.n_risk.iat[-1]),
                final_mortality=line.mortality.iat[-1],
            )
        )
    assert sum(x["n"] for x in checks) == len(d)
    return (
        pd.concat(curves, ignore_index=True),
        pd.DataFrame(risks),
        pd.DataFrame(checks),
    )


def verify_model(model, surv, knots):
    """Check point estimates against an independent grouped Poisson GLM."""
    d = model.d
    assert (d.fu_years % 1 == 0).all()
    mids = np.arange(d.age.min() + 0.5, d.exit_age.max(), 1.0)
    counts = []
    for j, p in enumerate(model.names):
        s = d[d.pattern.eq(p)]
        for a in mids:
            risk = int((s.age.lt(a) & s.exit_age.gt(a)).sum())
            if risk:
                counts.append(
                    [j, a, risk, int(s.loc[s.exit_age.eq(a + 0.5), "death"].sum())]
                )
    j, age, py, deaths = np.array(counts).T
    assert py.sum() == d.fu_years.sum() and deaths.sum() == d.death.sum()
    k = np.quantile(np.log(np.repeat(age, py.astype(int))), np.arange(1, 6) / 6)
    np.testing.assert_allclose(knots, k)
    X = np.column_stack([spline(age, k), np.eye(model.g)[j.astype(int), 1:]])
    fit = GLM(deaths, X, family=families.Poisson(), exposure=py).fit(tol=1e-12)
    assert fit.converged
    hazards = np.exp(
        (spline(GRID, k) @ fit.params[:5])[None, :]
        + np.r_[0.0, fit.params[5:]][:, None]
    )
    pred = np.column_stack(
        [
            np.exp(-np.trapezoid(hazards[:, : i + 1], dx=0.25, axis=1))
            for i in range(0, len(GRID), 4)
        ]
    )
    np.testing.assert_allclose(pred, surv, atol=1e-8, rtol=0.0)
    return np.max(np.abs(pred - surv))


def table6b(d, cohort, seed):
    b = d[d.age.between(50, 85)].dropna(subset=["pattern"])
    model = Model(b)
    z = model.d
    est, surv, k = model.fit(np.ones(model.n))
    error = verify_model(model, surv, k)
    rng = np.random.default_rng(seed)
    sims = np.empty((DRAWS, *est.shape))
    sims_s = np.empty((DRAWS, *surv.shape))
    for i in range(DRAWS):
        weights = np.bincount(rng.integers(model.n, size=model.n), minlength=model.n)
        sims[i], sims_s[i], _ = model.fit(weights)
    assert np.isfinite(sims).all() and np.isfinite(sims_s).all()
    for col, end in [(0, 85), (2, 100)]:
        np.testing.assert_allclose(
            sims[:, :, col], np.trapezoid(sims_s[:, :, : end - 59], axis=2)
        )
        np.testing.assert_allclose(
            sims[:, :, col + 1], sims[:, :1, col] - sims[:, :, col]
        )
    lo, hi = np.percentile(sims, [2.5, 97.5], axis=0)
    sl, sh = np.percentile(sims_s, [2.5, 97.5], axis=0)
    rows, curves = [], []
    for j, name in enumerate(model.names):
        group = z[z.pattern.eq(name)]
        key = dict(cohort=cohort, pattern=name)
        row = dict(**key, n=len(group), deaths=int(group.death.sum()))
        for l, field in enumerate(MEASURES):
            row[field], row[field + "_lo"], row[field + "_hi"] = (
                est[j, l],
                lo[j, l],
                hi[j, l],
            )
        rows.append(row)
        curves.extend(
            dict(**key, age=a, survival=surv[j, t], lo=sl[j, t], hi=sh[j, t])
            for t, a in enumerate(AGE)
        )
    counts = {
        f"at{a}": int((z.age.lt(a) & z.exit_age.ge(a)).sum()) for a in [60, 85, 95, 100]
    }
    checks = dict(
        cohort=cohort,
        n=len(z),
        deaths=int(z.death.sum()),
        seed=seed,
        refits=DRAWS,
        person_years=z.fu_years.sum(),
        min_entry=z.age.min(),
        max_entry=z.age.max(),
        max_exit=z.exit_age.max(),
        max_death_age=z.loc[z.death.eq(1), "exit_age"].max(),
        **counts,
        knots_age=" ".join(f"{x:.2f}" for x in np.exp(k)),
        min_initial_age=z.initial_age.min(),
        max_initial_age=z.initial_age.max(),
        age_eligible=len(d[d.age.between(50, 85)]),
        known_pattern=len(b),
        sparse_n=len(b) - len(z),
        sparse_patterns=" ".join(p for p in PAT if p not in model.names),
        delayed_n=int(z.age.gt(z.initial_age).sum()),
        omitted_pre_report_years=(z.age - z.initial_age).sum(),
        max_abs_glm_survival_error=error,
    )
    assert sum(r["n"] for r in rows) == len(z) and sum(
        r["deaths"] for r in rows
    ) == int(z.death.sum())
    return pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame([checks])

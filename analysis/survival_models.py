"""Standardise survival to age 85 and estimate paired bootstrap intervals."""

from inputs import SOURCES, j, jr, linked, np, pd, rm, root, save
from settings import ARCHIVE


def survival():
    a = linked().dropna(subset=["baseline_ever"])
    old = rm.load().dropna(subset=["baseline_ever"])
    switches = []
    pairs = []
    expl = []
    tests = []
    tables = {
        k: [] for k in ["rmst", "rmst_report_fixed", "rmst_report_reduced", "km_report"]
    }
    for c, seed in rm.SEEDS.items():
        d = rm.mortality(a[a.cohort.eq(c)])
        prev = rm.mortality(old[old.cohort.eq(c)])
        both = d.pid.isin(prev.pid)
        extra = d[~both]
        src, _, field, _ = SOURCES[c]
        v = pd.read_csv(
            root / "derived" / src, usecols=["id", field], low_memory=False
        ).dropna(subset=[field])
        for lab, z in [
            ("common", d[both]),
            ("first_only", extra),
            ("first_only_no_reconciled_age", extra[~extra.pid.isin(v.id)]),
            ("first_only_other_age", extra[extra.pid.isin(v.id)]),
            ("reconciled_only", prev[~prev.pid.isin(d.pid)]),
        ]:
            switches.append(
                dict(
                    cohort=c,
                    subset=lab,
                    n=len(z),
                    deaths=z.event.sum(),
                    median_FI=z.fi.median(),
                    median_age=z.entry.median(),
                )
            )
        save(switches, "link/switches")
        tab, km = rm.support(d, "first_report")
        save(tab, "rmst/support_" + c)
        m = j.Cox(d)
        r = j.Cox(d.assign(birth=0.0))
        b, v, h = m.fit()
        br, vr, hr = r.fit()
        m.verify(b, v, h)
        r.verify(br, vr, hr)
        mix = rm.Mixture(m)
        w = np.ones(len(d))
        points = [mix.estimate(b, h, w), m.rmst(b, h, w), r.rmst(br, hr, w), km]
        if c == "HRS":
            np.testing.assert_allclose(
                points[1],
                pd.read_csv(ARCHIVE / "reconciled/first_only_bootstrap.csv").RMST_years,
                atol=1e-8,
            )
        print(c, points, flush=True)
        rng = np.random.default_rng(seed)
        draws = np.empty((3, 1000, 4))
        for i in range(1000):
            w = np.bincount(rng.integers(m.n, size=m.n), minlength=m.n)
            bb, _, hh = m.fit(w, b)
            rb, _, rh = r.fit(w, br)
            draws[0, i] = mix.estimate(bb, hh, w)
            draws[1, i] = m.rmst(bb, hh, w)
            draws[2, i] = r.rmst(rb, rh, w)
            if i in (0, 499, 999):
                for k, (mm, coef, adapter) in enumerate(
                    [(m, bb, mix), (m, bb, None), (r, rb, None)]
                ):
                    tests.append(
                        dict(
                            cohort=c,
                            replicate=i + 1,
                            model=k,
                            **rm.independent(mm, w, coef, draws[k, i], adapter),
                        )
                    )
        for k, name in enumerate(tables):
            tables[name].extend(
                rm.summarize(
                    d, points[k], [b, b, br, None][k], draws[k] if k < 3 else None
                )
            )
            save(tables[name], "rmst/" + name)
        for k in (0, 1):
            lo, hi = np.quantile(draws[k, :, 2] - draws[k, :, 3], [0.025, 0.975])
            pairs.append(
                dict(
                    cohort=c,
                    model=k,
                    late_minus_early_high=points[k][2] - points[k][3],
                    lo=lo,
                    hi=hi,
                )
            )
        save(pairs, "rmst/paired")
        save(tests, "rmst/validation")
        expl.append(jr.paths(d, seed))
        save(expl, "rmst/exploratory_path")
        print(c, "done", flush=True)


if __name__ == "__main__":
    survival()

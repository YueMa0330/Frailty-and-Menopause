"""Product of coefficients for Table S8."""

from rmst_analysis import NBOOT, jm, np


def paths(d, seed):
    age = (50.0 - d.menopause_age.to_numpy(float)) / 10.0
    fi = d.fi.to_numpy(float)
    n = len(d)
    z = d[["birth", "education", "smoking"]].to_numpy(float)
    z -= z.mean(axis=0)
    reduced, full = jm.Cox(d), jm.Cox(d)
    reduced.X = np.column_stack([age, z])
    full.X = np.column_stack([age, fi / 0.1, z])
    # Age when FI was measured belongs in its OLS model. Entry applies only to survival.
    A = np.column_stack([np.ones(n), age, (d.fi_age.to_numpy(float) - 60) / 10, z])

    def ols(w):
        return np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * fi))[1]

    beta0, V0, H0 = reduced.fit()
    beta1, V1, H1 = full.fit()
    reduced.verify(beta0, V0, H0)
    full.verify(beta1, V1, H1)
    a = ols(np.ones(n))
    assert np.isclose(a, np.linalg.lstsq(A, fi, rcond=None)[0][1], atol=1e-12, rtol=0)

    def summary(a, coef0, coef1):
        b = coef1[1] / 0.1
        return np.array(
            [
                a,
                b,
                a * b,
                np.exp(coef0[0]),
                np.exp(coef1[0]),
                np.exp(coef1[1]),
                np.exp(a * b),
            ]
        )

    estimates = summary(a, beta0, beta1)
    names = [
        "a_FI_per_10y_earlier",
        "b_logHR_per_FI_unit",
        "ab_logHR",
        "HR_earlier_without_FI",
        "HR_earlier_with_FI",
        "HR_per_010_FI",
        "exp_ab",
    ]
    boot = np.empty((NBOOT, len(estimates)))
    rng = np.random.default_rng(seed)
    for i in range(NBOOT):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        bb0, _, _ = reduced.fit(w, beta0)
        bb1, _, _ = full.fit(w, beta1)
        boot[i] = summary(ols(w), bb0, bb1)
    assert np.isfinite(boot).all()
    low, high = np.quantile(boot, [0.025, 0.975], axis=0)
    row = dict(
        cohort=d.cohort.iloc[0],
        n=n,
        deaths=int(d.event.sum()),
        seed=seed,
        bootstrap_replicates=NBOOT,
    )
    for term, point, lo, hi in zip(names, estimates, low, high):
        row[term] = point
        row[term + "_CI_low"] = lo
        row[term + "_CI_high"] = hi
    return row

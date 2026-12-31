"""Refit menopause analyses with smoking recorded at the first FI visit.

Run with access to the original cohort and study input directories. Outputs
contain only aggregate statistics. All confidence intervals are pointwise.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from baseline_smoking import KEY
from lifelines import CoxPHFitter
from patsy import dmatrix
from settings import OUT as BASE_OUTPUT
from statsmodels.genmod.cov_struct import Independence

OUT = BASE_OUTPUT / "trajectory"

COV = ["birth_c", "education", "smoking"]
ITEMS = {
    "cvd": ["hearte_def", "stroke_def"],
    "stroke": ["stroke_def"],
    "diabetes": ["diabe_def"],
}
ADJ = "birth year minus 1950, numeric cohort education, ever smoked at first FI wave (complete cases)"


def samples(d):
    for c in KEY:
        g = d[d.cohort == c].copy()
        yield c, "all", g
        if c != "CHARLS":
            # Retain women with unknown status. Only reported hysterectomy is excluded.
            yield c, "known_no_hysterectomy", g[g.hysterectomy.ne(1)].copy()


def gee_models(d):
    coef = []
    pred = []
    counts = []
    contrasts = []
    for c, s, g in samples(d):
        n = g.groupby("pid").size()
        common = dict(cohort=c, sample=s, n_women=len(n), n_rows=len(g))
        counts.append(
            dict(
                **common,
                n_single=(n == 1).sum(),
                n_multiple=(n >= 2).sum(),
                n_unknown_hyst=g.drop_duplicates("pid").hysterectomy.isna().sum(),
                n_known_hyst=g.drop_duplicates("pid").hysterectomy.eq(1).sum(),
                n_wave6_charls=(g.wave_std.eq(6) & g.cohort.eq("CHARLS")).sum(),
            )
        )
        X = sm.add_constant(
            g[["age_c", "age_c2", "meno_c"] + COV + ["age_x_meno"]].astype(float),
            has_constant="add",
        )
        m = sm.GEE(
            g.fi.astype(float),
            X,
            groups=g.pid,
            cov_struct=Independence(),
            family=sm.families.Gaussian(),
        ).fit(cov_type="robust")
        assert m.converged
        for t, v in m.params.items():
            coef.append(
                dict(
                    **common,
                    term=t,
                    estimate=v,
                    se_robust=m.bse[t],
                    p_value=m.pvalues[t],
                    ci_low=v - 1.96 * m.bse[t],
                    ci_high=v + 1.96 * m.bse[t],
                )
            )
        print(
            c,
            s,
            len(n),
            len(g),
            "single",
            (n == 1).sum(),
            "meno_c and interaction",
            m.params[["meno_c", "age_x_meno"]].to_dict(),
            m.pvalues[["meno_c", "age_x_meno"]].to_dict(),
            flush=True,
        )
        ages = np.arange(55, 81)
        designs = {}
        # Average the baseline covariates over distinct women in this analytic sample.
        means = g.drop_duplicates("pid")[COV].mean().to_dict()
        for ma in [40, 45, 50]:
            p = pd.DataFrame(
                dict(
                    const=1.0,
                    age_c=ages - 60,
                    age_c2=(ages - 60) ** 2,
                    meno_c=ma - 50,
                    **means,
                    age_x_meno=(ages - 60) * (ma - 50),
                )
            )
            designs[ma] = p[m.params.index].to_numpy()
            mu = designs[ma] @ m.params.to_numpy()
            se = np.sqrt(
                np.einsum(
                    "ij,jk,ik->i", designs[ma], m.cov_params().to_numpy(), designs[ma]
                )
            )
            for age, v, e in zip(ages, mu, se):
                pred.append(
                    dict(
                        **common,
                        menopause_age=ma,
                        age=age,
                        predicted_fi=v,
                        ci_low=v - 1.96 * e,
                        ci_high=v + 1.96 * e,
                    )
                )
        diff = designs[40] - designs[50]
        est = diff @ m.params.to_numpy()
        se = np.sqrt(np.einsum("ij,jk,ik->i", diff, m.cov_params().to_numpy(), diff))
        for age, v, e in zip(ages, est, se):
            contrasts.append(
                dict(
                    **common,
                    age=age,
                    contrast="40 vs 50",
                    difference_fi=v,
                    ci_low=v - 1.96 * e,
                    ci_high=v + 1.96 * e,
                )
            )
    for name, rows in [
        ("coefficients", coef),
        ("predictions", pred),
        ("counts", counts),
        ("contrasts", contrasts),
    ]:
        pd.DataFrame(rows).to_csv(OUT / f"trajectory_gee_{name}.csv", index=False)


def spline(x):
    # Keep all five basis columns for the original ridge-penalized specification.
    expr = "cr(x, knots=(45,50,54), lower_bound=40, upper_bound=58)-1"
    mat = np.asarray(dmatrix(expr, {"x": np.asarray(x, dtype=float)}))
    return mat - np.asarray(dmatrix(expr, {"x": [50.0]}))[0]


def fit(z, X):
    data = pd.concat([X, z[COV + ["start", "stop", "event"]]], axis=1)
    assert data.notna().all().all()
    model = CoxPHFitter(penalizer=0.001)
    model.fit(data, duration_col="stop", event_col="event", entry_col="start")
    return model

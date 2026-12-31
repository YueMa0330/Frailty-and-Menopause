"""Age-specific risk sets, survival standardisation and independent fit checks."""

import joint_models as jm
import numpy as np
from report_timing import add_report_timing
from statsmodels.duration.hazard_regression import PHReg

SEEDS = {"HRS": 13041, "CHARLS": 13042}
NBOOT = 1000


def load():
    x = add_report_timing(jm.make_base())
    x["fi_age"] = x.entry
    return x


def mortality(x, delayed=True):
    if delayed:
        x = x.assign(entry=np.maximum(x.fi_age, x.report_age))
    return jm.endpoint(x, jm.MORT)


def support(d, label):
    ages = np.arange(60, 86)
    rows, km = [], []
    for g, name in enumerate(jm.GROUPS + ["All"]):
        q = d if name == "All" else d[d.grp.eq(g)]
        r = (q.entry.to_numpy()[:, None] < ages) & (q.stop.to_numpy()[:, None] >= ages)
        events = (
            (q.stop.to_numpy()[:, None] == ages) & q.event.to_numpy(bool)[:, None]
        ).sum(0)
        n = r.sum(0)
        assert (n > 0).all() and (events <= n).all()
        assert np.all(q.stop % 1 == 0) and np.all(q.entry % 1 == 0)
        if name != "All":
            km.append(np.r_[1.0, np.cumprod(1 - events[1:-1] / n[1:-1])].sum())
        for k, t in enumerate(ages):
            by = q.birth_year[r[:, k]]
            rows.append(
                dict(
                    cohort=d.cohort.iloc[0],
                    entry_rule=label,
                    group=name,
                    age=t,
                    at_risk=n[k],
                    deaths=events[k],
                    birth_min=by.min(),
                    birth_max=by.max(),
                    birth_median=by.median(),
                    distinct_birth_years=by.nunique(),
                    frac_full_sample_without_birth_support=(
                        ~d.birth_year.isin(by)
                    ).mean(),
                )
            )
    return rows, np.asarray(km)


class Mixture:
    """Average exp(birth effect) at each age, then standardize survival on joint education and smoking."""

    def __init__(self, m):
        assert m.covs == ["birth", "education", "smoking"]
        self.m = m
        self.keep = (m.t > 60) & (m.t < 85)
        self.widths = np.diff(np.r_[60, m.t[self.keep], 85])
        self.profiles, self.idx = np.unique(m.X[:, 4:], axis=0, return_inverse=True)
        self.idx = self.idx.ravel()

    def estimate(self, b, h, w):
        m = self.m
        at = m.risk(w)[self.keep]
        assert np.all(at > 0)
        birth = m.risk(w * np.exp(m.X[:, 3] * b[3]))[self.keep] / at
        H = np.r_[0.0, np.cumsum(h[self.keep] * birth)]
        profile = np.exp(self.profiles @ b[4:])
        p = np.bincount(self.idx, w, minlength=len(self.profiles)) / w.sum()
        return np.array(
            [
                p @ np.exp(-np.outer(mult * profile, H)) @ self.widths
                for mult in np.exp(np.r_[0.0, b[:3]])
            ]
        )


def independent(m, w, b, expected, mix=None):
    """Expand integer weights, use statsmodels and recompute hazards and survival person by person."""
    ix = np.repeat(np.arange(m.n), w.astype(int))
    x, s, t, e = m.X[ix], m.start[ix], m.stop[ix], m.E[ix]
    ref = PHReg(t, x, status=e, entry=np.nextafter(s, np.inf), ties="breslow").fit(
        disp=False, maxiter=100
    )
    beta = ref.params
    hazard = []
    r = np.exp(x @ beta)
    for age in range(61, 85):
        risk = (s < age) & (t >= age)
        h = ((e == 1) & (t == age)).sum() / r[risk].sum()
        if mix is not None:
            h *= np.exp(x[risk, 3] * beta[3]).mean()
        hazard.append(h)
    H = np.r_[0, np.cumsum(hazard)]
    k = 4 if mix is not None else 3
    profile = x[:, k:] @ beta[k:]
    values = np.array(
        [
            np.exp(-np.outer(np.exp(profile + factor), H)).sum(1).mean()
            for factor in np.r_[0, beta[:3]]
        ]
    )
    err = np.max(np.abs(values - expected))
    errb = np.max(np.abs(beta - b))
    assert err < 1e-7 and errb < 1e-7, (err, errb)
    return dict(max_abs_beta_error=errb, max_abs_rmst_error=err)


def summarize(d, point, b, draws=None):
    n = len(d)
    if draws is not None:
        assert draws.shape == (NBOOT, 4) and 0 < draws.min() <= draws.max() <= 25
        paired = np.column_stack([draws, draws[:, [0]] - draws])
        lo, hi = np.quantile(paired, [0.025, 0.975], axis=0)
        # Verify quantile interpolation and reference minus group pairing independently.
        for j in range(8):
            sample = sorted(a[j] if j < 4 else a[0] - a[j - 4] for a in draws)
            for q, bound in [(0.025, lo[j]), (0.975, hi[j])]:
                p = (NBOOT - 1) * q
                i = int(p)
                assert (
                    abs(sample[i] + (p - i) * (sample[i + 1] - sample[i]) - bound)
                    < 1e-10
                )
    else:
        lo = hi = np.full(8, np.nan)
    result = []
    for j, name in enumerate(jm.GROUPS):
        q = d[d.grp.eq(j)]
        result.append(
            dict(
                cohort=d.cohort.iloc[0],
                group=name,
                n=len(q),
                deaths=int(q.event.sum()),
                FI_median_cut=d.med.iloc[0],
                HR_vs_NormalLowFI=np.exp(np.r_[0.0, b[:3]][j])
                if b is not None
                else np.nan,
                RMST_years=point[j],
                RMST_CI_low=lo[j],
                RMST_CI_high=hi[j],
                YLL_vs_NormalLowFI_years=point[0] - point[j],
                YLL_CI_low=lo[j + 4],
                YLL_CI_high=hi[j + 4],
                bootstrap_replicates=NBOOT if draws is not None else 0,
                seed=SEEDS[d.cohort.iloc[0]] if draws is not None else None,
                RMST_start_age=60,
                RMST_stop_age=85,
                at_risk_age60=int(((d.entry < 60) & (d.stop >= 60)).sum()),
                at_risk_age85=int(((d.entry < 85) & (d.stop >= 85)).sum()),
            )
        )
    assert sum(row["n"] for row in result) == n
    return result

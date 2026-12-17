"""Attained-age Cox models, interactions and the reconciled comparison sample."""

import numpy as np
import pandas as pd
from baseline_smoking import KEY, RAW, add_smoking
from scipy.stats import norm
from settings import ROOT
from statsmodels.duration.hazard_regression import PHReg

BASE = ROOT / "submission/release_v9/results/cmm_baseline.csv.gz"
V4 = ROOT / "derived/multicohort_fi_panel_v4.csv"
V5 = ROOT / "derived/multicohort_fi_panel_v5_with_charls_w6.csv"
COHORTS = ["HRS", "ELSA", "CHARLS"]
KEYS = ["cohort", "pid"]
GROUPS = ["Normal+LowFI", "Early+LowFI", "Normal+HighFI", "Early+HighFI"]
MORT = "all_cause_mortality"
CVD = "incident_CVD"
Z = norm.ppf(0.975)
NBOOT = 1000


def panel(path):
    d = pd.read_csv(
        path,
        usecols=KEYS + ["wave_std", "agey_std", "fi", "hearte_def", "stroke_def"],
        low_memory=False,
    )
    d = (
        d.loc[
            d.cohort.isin(COHORTS)
            & d.fi.between(0, 1)
            & d.agey_std.gt(40)
            & d.agey_std.le(95)
        ]
        .dropna(subset=["pid", "wave_std"])
        .copy()
    )
    d.pid = pd.to_numeric(d.pid, errors="raise").astype("int64")
    assert not d.duplicated(KEYS + ["wave_std"]).any()
    d["positive"] = d[["hearte_def", "stroke_def"]].eq(1).any(axis=1)
    d["incomplete"] = d[["hearte_def", "stroke_def"]].isna().any(axis=1)
    return d.sort_values(KEYS + ["wave_std"], kind="stable")


def make_base():
    b = pd.read_csv(
        BASE,
        usecols=[
            "cohort",
            "id",
            "birth_year",
            "education",
            "menopause_age",
            "age_death",
            "death_year",
            "wave",
            "year",
            "age",
        ],
        low_memory=False,
    ).rename(columns={"id": "pid"})
    b.pid = pd.to_numeric(b.pid, errors="raise").astype("int64")
    f = panel(V4).drop_duplicates(KEYS).rename(columns={"agey_std": "entry"})
    d = f.merge(b, on=KEYS, validate="1:1")
    d = (
        d.loc[d.menopause_age.between(35, 60) & (d.menopause_age < d.entry)]
        .dropna(subset=["birth_year", "education"])
        .copy()
    )
    d["birth"] = (d.birth_year - 1950) / 10
    d = add_smoking(d)
    d["med"] = d.cohort.map(
        d.dropna(subset=["baseline_ever"]).groupby("cohort").fi.median()
    )
    d["grp"] = (d.menopause_age < 45).astype(int) + 2 * (d.fi > d.med).astype(int)
    assert d.smoke_matched.all(), d.groupby("cohort").smoke_matched.mean()
    assert d.age_death.isna().equals(d.death_year.isna())
    assert (d.age_death.dropna() == (d.death_year - d.birth_year).dropna()).all()
    fu = panel(V5).merge(
        d[KEYS + ["wave_std"]].rename(columns={"wave_std": "entry_wave"}),
        on=KEYS,
        validate="m:1",
    )
    fu = fu.loc[fu.wave_std > fu.entry_wave]
    last = fu.drop_duplicates(KEYS, keep="last")[KEYS + ["agey_std"]].rename(
        columns={"agey_std": "last_age"}
    )
    hits = (
        fu.loc[fu.positive]
        .drop_duplicates(KEYS)[KEYS + ["agey_std"]]
        .rename(columns={"agey_std": "event_age"})
    )
    d = d.merge(last, on=KEYS, how="left", validate="1:1").merge(
        hits, on=KEYS, how="left", validate="1:1"
    )
    return d


def add_wealth(d):
    sets = []
    for c, w in [("HRS", "atotb"), ("ELSA", "hatotb"), ("CHARLS", "hatotfa")]:
        cols = {KEY[c]: "pid", "wave": "wave_std", w: "wealth"}
        x = pd.read_csv(
            RAW / (c.lower() + ".csv"),
            usecols=lambda col: col.split(" (")[0].strip() in cols,
            low_memory=False,
        )
        x.columns = [cols[col.split(" (")[0].strip()] for col in x.columns]
        x.pid = pd.to_numeric(x.pid).astype("int64")
        s = d.loc[d.cohort.eq(c)].merge(
            x, on=["pid", "wave_std"], how="left", validate="1:1"
        )
        # Midranks preserve ties, negative net wealth is a valid observation.
        s["wealth_rank"] = s.groupby("wave_std").wealth.rank(method="average", pct=True)
        s["wealth_missing"] = s.wealth_rank.isna().astype(int)
        s["wealth_rank"] = s.wealth_rank.fillna(0.5) - 0.5
        sets.append(s)
    return pd.concat(sets, ignore_index=True)


def endpoint(base, outcome):
    if outcome == CVD:
        d = base.loc[~base.positive].copy()
        d["event"] = d.event_age.notna().astype(int)
        d["stop"] = d.event_age.fillna(d.last_age)
    else:
        d = base.copy()
        d["event"] = d.death_year.le(2020).astype(int)
        d["stop"] = np.where(d.event.eq(1), d.age_death, 2020 - d.birth_year)
    return d.loc[d.stop > d.entry].reset_index(drop=True)


class Cox:
    """Left-open delayed entry, Breslow ties, Newton scoring, one row per woman."""

    def __init__(self, d, wealth=False):
        self.start = d.entry.to_numpy(float)
        self.stop = d.stop.to_numpy(float)
        self.E = d.event.to_numpy(int)
        self.t = np.unique(self.stop[self.E == 1])
        # The contiguous event-time risk interval is [lo,hi) for each woman.
        self.lo = np.searchsorted(self.t, self.start, side="right")
        self.hi = np.searchsorted(self.t, self.stop, side="right")
        self.n = len(d)
        assert np.all(self.start < self.stop) and d.pid.is_unique
        names = ["birth", "education", "smoking", "smoke_missing"]
        if wealth:
            names += ["wealth_rank", "wealth_missing"]
        self.covs = [v for v in names if d[v].nunique() > 1]
        self.X = np.column_stack(
            [(d.grp == j).astype(float) for j in [1, 2, 3]]
            + [d[self.covs].to_numpy(float)]
        )
        self.X[:, 3:] -= self.X[:, 3:].mean(axis=0)
        self.profiles, self.profile = np.unique(
            self.X[:, 3:], axis=0, return_inverse=True
        )
        self.profile = self.profile.ravel()
        assert np.isfinite(self.X).all()

    def risk(self, w):
        k = len(self.t) + 1
        return np.cumsum(
            np.bincount(self.lo, w, minlength=k) - np.bincount(self.hi, w, minlength=k)
        )[:-1]

    def fit(self, w=None, start_beta=None):
        X = self.X
        if w is None:
            w = np.ones(self.n)
        b = np.zeros(X.shape[1]) if start_beta is None else start_beta.copy()
        events = w * self.E
        ne = np.bincount(
            self.hi[self.E == 1] - 1, weights=events[self.E == 1], minlength=len(self.t)
        )
        ex = events @ X
        for _ in range(40):
            r = w * np.exp(X @ b)
            s0 = self.risk(r)
            if np.any(s0[ne > 0] <= 0):
                raise ArithmeticError("Non-positive event risk denominator")
            s0[ne == 0] = 1
            dh = ne / s0
            means = np.column_stack([self.risk(r * x) for x in X.T]) / s0[:, None]
            score = ex - ne @ means
            # Integral of the second risk moment, evaluated by participant.
            H = np.r_[0, np.cumsum(dh)]
            weights = r * (H[self.hi] - H[self.lo])
            info = X.T @ (X * weights[:, None]) - means.T @ (means * ne[:, None])
            if np.max(np.abs(score)) < 1e-7:
                return b, np.linalg.inv(info), dh
            step = np.linalg.solve(info, score)
            b += step / max(1.0, np.max(np.abs(step)) / 2)
        raise ArithmeticError("Newton did not converge")

    def verify(self, b, V, dh):
        # PHReg ordinarily includes women entering at an event age. Move entry
        # one representable number upward to implement the same (entry,stop] rule.
        ref = PHReg(
            self.stop,
            self.X,
            status=self.E,
            entry=np.nextafter(self.start, np.inf),
            ties="breslow",
        ).fit(disp=False, maxiter=100)
        err = np.max(np.abs(b - ref.params))
        errcov = np.max(np.abs(V - ref.cov_params()))
        at = (self.start[:, None] < self.t) & (self.stop[:, None] >= self.t)
        num = ((self.stop[:, None] == self.t) & (self.E[:, None] == 1)).sum(axis=0)
        errh = np.max(np.abs(dh - num / (np.exp(self.X @ b) @ at)))
        assert err < 1e-6 and errcov < 1e-6 and errh < 1e-7, (err, errcov, errh)
        return dict(
            max_abs_beta_error=err,
            max_abs_covariance_error=errcov,
            max_abs_breslow_error=errh,
        )

    def rmst(self, b, dh, w):
        # Sum the exact areas of the right-continuous survival steps on [60,85].
        inside = (self.t > 60) & (self.t < 85)
        widths = np.diff(np.r_[60, self.t[inside], 85])
        H = np.r_[0.0, np.cumsum(dh[inside])]
        freq = (
            np.bincount(self.profile, weights=w, minlength=len(self.profiles)) / w.sum()
        )
        risks = np.exp(self.profiles @ b[3:])
        return np.array(
            [
                freq @ np.exp(-np.outer(risks * mult, H)) @ widths
                for mult in np.exp(np.r_[0.0, b[:3]])
            ]
        )


def results(d, outcome, wealth=False, verify=False):
    m = Cox(d, wealth)
    b, V, dh = m.fit()
    c = d.cohort.iloc[0]
    detail = dict(cohort=c, outcome=outcome, FI_median_cut=d.med.iloc[0])
    audit = dict(
        **detail,
        n=len(d),
        events=int(d.event.sum()),
        smoking_missing=int(d.smoke_missing.sum()),
        smoking_missing_events=int((d.smoke_missing * d.event).sum()),
        covariates=",".join(m.covs),
    )
    if verify:
        audit.update(m.verify(b, V, dh))
    rows = []
    for j, label in enumerate(GROUPS):
        g = d.loc[d.grp == j]
        loghr = b[j - 1] if j else 0
        se = np.sqrt(V[j - 1, j - 1]) if j else np.nan
        rows.append(
            dict(
                **detail,
                group=label,
                n=len(g),
                events=int(g.event.sum()),
                HR=np.exp(loghr),
                CI_low=np.exp(loghr - Z * se),
                CI_high=np.exp(loghr + Z * se),
                P_vs_reference=2 * norm.sf(abs(loghr / se)),
            )
        )
    a, h, x = np.exp(b[:3])
    reri = x - a - h + 1
    ap = reri / x

    def sd(g):
        return np.sqrt(g @ V[:3, :3] @ g)

    sr = sd(np.array([-a, -h, x]))
    sa = sd(np.array([-a, -h, a + h - 1]) / x)
    contrast = np.array([-1.0, -1.0, 1.0])
    p = 2 * norm.sf(abs((contrast @ b[:3]) / sd(contrast)))
    interact = dict(
        **detail,
        n=len(d),
        events=int(d.event.sum()),
        RERI_HR_scale=reri,
        RERI_CI_low=reri - Z * sr,
        RERI_CI_high=reri + Z * sr,
        AP_RERI_over_HR11=ap,
        AP_CI_low=ap - Z * sa,
        AP_CI_high=ap + Z * sa,
        multiplicative_interaction_P=p,
    )
    return rows, interact, audit, (m, b, dh)

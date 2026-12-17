"""Continuous baseline FI models using v4 baseline and v5 CHARLS wave 6 only.

All source files are read-only; outputs are written only in the local results directory.
The script explicitly checks Table 2's CHARLS risk-set/event totals before
fitting continuous-FI models.
"""

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from settings import OUT as RESULTS
from settings import RES, ROOT

OUT = RESULTS / "fi"
P4 = ROOT / "derived/multicohort_fi_panel_v4.csv"
P5 = ROOT / "derived/multicohort_fi_panel_v5_with_charls_w6.csv"
OUTCOMES = {
    "cvd": ["hearte_def", "stroke_def"],
    "stroke": ["stroke_def"],
    "diabetes": ["diabe_def"],
}
COHORTS = ["HRS", "ELSA", "CHARLS", "SHARE", "KLoSA", "MHAS"]


# IDs are normalized before merging: preserve string IDs; pad numeric CHARLS IDs to 12 digits.
def norm_id(x, cohort):
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if cohort == "CHARLS" and s.isdigit():
        s = s.zfill(12)
    return s


def read_panel(path):
    d = pd.read_csv(path, low_memory=False)
    d["pid"] = [norm_id(i, c) for i, c in zip(d.pid, d.cohort)]
    for c in ["wave_std", "agey_std", "fi"] + [
        x for xs in OUTCOMES.values() for x in xs
    ]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


# v4 determines baseline and all follow-up. v5 contributes only CHARLS wave 6.
p4 = read_panel(P4)
p5 = read_panel(P5)
# v4 valid rows define the baseline universe. v5 contributes only CHARLS wave 6 follow-up.
p4_valid = p4.dropna(subset=["fi", "agey_std", "wave_std", "pid"])
p4_valid = p4_valid[p4_valid.fi.between(0, 1)].sort_values(
    ["cohort", "pid", "wave_std"], kind="mergesort"
)
ch6 = p5[(p5.cohort == "CHARLS") & (p5.wave_std == 6)].copy()
# Ensure appended wave does not duplicate an existing v4 observation.
key = ["cohort", "pid", "wave_std"]
panel = p4
# append v5 CHARLS wave 6 rows with keys absent from v4
v4keys = set(map(tuple, p4[key].drop_duplicates().to_numpy()))
ch6 = ch6[[tuple(x) not in v4keys for x in ch6[key].to_numpy()]]
panel = pd.concat([p4, ch6], ignore_index=True, sort=False)
panel = panel.dropna(subset=["fi", "agey_std", "wave_std", "pid"])
panel = panel[panel.fi.between(0, 1)].sort_values(
    ["cohort", "pid", "wave_std"], kind="mergesort"
)

base_full = p4_valid.groupby(["cohort", "pid"], sort=False).head(1).copy()
base_full = base_full.rename(
    columns={"fi": "fi0", "agey_std": "age0", "wave_std": "wave0"}
)
# Preserve the Table 2 cohort medians from all valid v4 baseline rows before age filtering.
median_by_cohort = base_full.groupby("cohort").fi0.median()
base = base_full[base_full.age0.gt(40) & base_full.age0.le(95)].copy()
base["tier_median"] = (base.fi0 > base.cohort.map(median_by_cohort)).astype(int)
# Exclude n_def plus the four CMD deficits from non-CMD FI.
all_items = [c for c in panel.columns if c.endswith("_def") and c != "n_def"]
removed = {"hearte_def", "stroke_def", "diabe_def", "hibpe_def"}
non_items = [c for c in all_items if c not in removed]
base["fi_noncmd0"] = base[non_items].mean(axis=1)
base["tier_median"] = base["tier_median"].astype(int)

# Baseline covariates: harmonized person table has mode education and first nonmissing partnered/wealth.
# Smoking table is a person-level max over waves (future-informed), so not valid as baseline adjustment.
soc = pd.read_csv(RES / "sociodem_person.csv.gz", low_memory=False)
soc["id"] = [norm_id(i, c) for i, c in zip(soc.id, soc.cohort)]
base = base.merge(
    soc[["cohort", "id", "edu", "partnered", "wealth_t3"]].rename(
        columns={"id": "pid"}
    ),
    on=["cohort", "pid"],
    how="left",
)
for c in ["edu", "partnered", "wealth_t3"]:
    base[c] = pd.to_numeric(base[c], errors="coerce")
base["edu"] = base.edu.where(base.edu.isin([1, 2, 3]))

# Baseline and follow-up events, retaining original prevalent exclusion.
baseidx = base.set_index(["cohort", "pid"])
records = []
landmarks = []
for (coh, pid), g in panel.groupby(["cohort", "pid"], sort=False):
    if (coh, pid) not in baseidx.index:
        continue
    b = baseidx.loc[(coh, pid)]
    if isinstance(b, pd.DataFrame):
        b = b.iloc[0]
    g = g[g.wave_std >= float(b.wave0)].sort_values("wave_std", kind="mergesort")
    if g.empty:
        continue
    for outcome, cols in OUTCOMES.items():
        # Conditions already present at baseline are removed from this risk set.
        if any(pd.notna(b.get(c)) and b.get(c) == 1 for c in cols):
            continue
        pos = g[
            [
                any(pd.notna(r.get(c)) and r.get(c) == 1 for c in cols)
                for _, r in g.iterrows()
            ]
        ]
        if len(pos):
            event_age = float(pos.agey_std.iloc[0])
            event = 1
            event_wave = float(pos.wave_std.iloc[0])
        else:
            event_age = float(g.agey_std.iloc[-1])
            event = 0
            event_wave = np.nan
        dur = event_age - float(b.age0)
        if dur <= 0:
            continue
        row = {
            "cohort": coh,
            "pid": pid,
            "outcome": outcome,
            "t": dur,
            "event": event,
            "age0": float(b.age0),
            "age_end": event_age,
            "fi0": float(b.fi0),
            "fi_noncmd0": float(b.fi_noncmd0),
            "tier_median": int(b.tier_median),
            "event_wave": event_wave,
            "wave0": float(b.wave0),
            "edu": b.get("edu", np.nan),
            "partnered": b.get("partnered", np.nan),
            "wealth_t3": b.get("wealth_t3", np.nan),
        }
        records.append(row)
        # Landmark: move time origin to first follow-up; omit those with event at that visit.
        follow = g[g.wave_std > float(b.wave0)]
        if len(follow):
            first_fu = follow.iloc[0]
            prevalent_landmark = any(
                pd.notna(first_fu.get(c)) and first_fu.get(c) == 1 for c in cols
            )
            if not prevalent_landmark:
                later = follow[follow.wave_std > float(first_fu.wave_std)]
                pos2 = (
                    later[
                        [
                            any(pd.notna(r.get(c)) and r.get(c) == 1 for c in cols)
                            for _, r in later.iterrows()
                        ]
                    ]
                    if len(later)
                    else later
                )
                if len(pos2):
                    age2 = float(pos2.agey_std.iloc[0])
                    ev2 = 1
                    w2 = float(pos2.wave_std.iloc[0])
                else:
                    age2 = float(follow.agey_std.iloc[-1])
                    ev2 = 0
                    w2 = np.nan
                dt = age2 - float(first_fu.agey_std)
                if dt > 0:
                    row2 = row.copy()
                    row2.update(
                        t=dt,
                        event=ev2,
                        age0=float(first_fu.agey_std),
                        age_end=age2,
                        landmark_wave=float(first_fu.wave_std),
                        event_wave=w2,
                    )
                    landmarks.append(row2)

risk = pd.DataFrame(records)
land = pd.DataFrame(landmarks)


# Cox helper; age attained with delayed entry, age-band adjusted follow-up model to reproduce binary Table 2.
def fit_ph(d, xcols, time="t", event="event", entry=None, ties="efron"):
    X = d[xcols].astype(float).copy()
    # Drop constant covariates to prevent singular fits.
    X = X.loc[:, X.nunique(dropna=True) > 1]
    mod = sm.PHReg(
        d[time].to_numpy(float),
        X.to_numpy(float),
        status=d[event].to_numpy(int),
        entry=None if entry is None else d[entry].to_numpy(float),
        ties=ties,
    )
    fit = mod.fit(method="bfgs", maxiter=2000)
    return fit, list(X.columns)


def statrow(fit, names, term):
    j = names.index(term)
    b = float(fit.params[j])
    se = float(fit.bse[j])
    return {
        "HR": float(np.exp(b)),
        "CI_low": float(np.exp(b - 1.96 * se)),
        "CI_high": float(np.exp(b + 1.96 * se)),
        "P": float(fit.pvalues[j]),
    }


# Binary comparator replicates original model: follow-up time, baseline-age bands, Efron.
binrows = []
controws = []
nonrows = []
landrows = []
covrows = []
for (coh, outcome), d0 in risk.groupby(["cohort", "outcome"], sort=False):
    d = d0.copy()
    d["ageband"] = pd.cut(d.age0, [40, 55, 65, 75, 95], labels=[1, 2, 3, 4]).astype(
        float
    )
    d = d.dropna(subset=["ageband"])
    Xband = pd.get_dummies(d.ageband, prefix="ageband", drop_first=True, dtype=float)
    # Table 2 reproduction
    try:
        X = pd.concat(
            [
                d[["tier_median"]].astype(float).reset_index(drop=True),
                Xband.reset_index(drop=True),
            ],
            axis=1,
        )
        X = X.rename(columns={"tier_median": "hi"})
        f = sm.PHReg(
            d.t.to_numpy(float),
            X.to_numpy(float),
            status=d.event.to_numpy(int),
            ties="efron",
        ).fit(method="bfgs", maxiter=2000)
        nm = list(X.columns)
        s = statrow(f, nm, "hi")
        binrows.append(
            {
                "cohort": coh,
                "outcome": outcome,
                "n_risk": len(d),
                "events": int(d.event.sum()),
                "n_low": int((d.tier_median == 0).sum()),
                "n_high": int((d.tier_median == 1).sum()),
                **s,
            }
        )
    except Exception:
        raise
    # Continuous attained-age delayed-entry, per 0.10 FI (exact attained age endpoint)
    d["fi_per010"] = d.fi0 / 0.10
    try:
        f, nm = fit_ph(d, ["fi_per010"], time="age_end", entry="age0")
        controws.append(
            {
                "cohort": coh,
                "outcome": outcome,
                "model": "M1 attained-age delayed-entry",
                "n": len(d),
                "events": int(d.event.sum()),
                "FI_mean": d.fi0.mean(),
                "FI_SD": d.fi0.std(),
                **statrow(f, nm, "fi_per010"),
            }
        )
    except Exception:
        raise
    # M2 adds education, partnered, within-cohort wealth tertile; complete-case.
    cov = ["edu", "partnered", "wealth_t3"]
    cc = d.dropna(subset=cov).copy()
    if len(cc) and cc.event.sum() > 0:
        ed = pd.get_dummies(
            cc.edu.astype(int), prefix="edu", drop_first=True, dtype=float
        )
        wh = pd.get_dummies(
            cc.wealth_t3.astype(int), prefix="wealth", drop_first=True, dtype=float
        )
        X = pd.concat(
            [
                cc[["fi_per010", "partnered"]].astype(float).reset_index(drop=True),
                ed.reset_index(drop=True),
                wh.reset_index(drop=True),
            ],
            axis=1,
        )
        try:
            f = sm.PHReg(
                cc.age_end.to_numpy(float),
                X.to_numpy(float),
                status=cc.event.to_numpy(int),
                entry=cc.age0.to_numpy(float),
                ties="efron",
            ).fit(method="bfgs", maxiter=3000)
            nm = list(X.columns)
            covrows.append(
                {
                    "cohort": coh,
                    "outcome": outcome,
                    "model": "M2 + education/partnered/wealth tertile",
                    "n": len(cc),
                    "events": int(cc.event.sum()),
                    **statrow(f, nm, "fi_per010"),
                }
            )
        except Exception:
            raise
    # Non-CMD FI continuous, same attained-age model.
    d["noncmd_per010"] = d.fi_noncmd0 / 0.10
    try:
        f, nm = fit_ph(d, ["noncmd_per010"], time="age_end", entry="age0")
        nonrows.append(
            {
                "cohort": coh,
                "outcome": outcome,
                "model": "FI excluding heart/stroke/diabetes/hypertension",
                "n": len(d),
                "events": int(d.event.sum()),
                **statrow(f, nm, "noncmd_per010"),
            }
        )
    except Exception:
        raise
    # First-follow-up landmark sensitivity.
    ld = land[(land.cohort == coh) & (land.outcome == outcome)].copy()
    if len(ld) and ld.event.sum() > 0:
        ld["fi_per010"] = ld.fi0 / 0.10
        try:
            f, nm = fit_ph(ld, ["fi_per010"], time="age_end", entry="age0")
            landrows.append(
                {
                    "cohort": coh,
                    "outcome": outcome,
                    "model": "Landmark at first follow-up; first-follow-up events excluded",
                    "n": len(ld),
                    "events": int(ld.event.sum()),
                    **statrow(f, nm, "fi_per010"),
                }
            )
        except Exception:
            raise

# RCS dose response for CVD: explicit linear FI term + 2 restricted cubic components;
# cohort-specific knots at 5th,35th,65th,95th percentile and reference FI=0.10.
rcsrows = []


def rcs_basis(x, knots):
    x = np.asarray(x, float)
    k = np.asarray(knots, float)
    K = len(k)
    cols = [x]
    den = k[-1] - k[-2]
    for j in range(K - 2):
        term = (
            np.maximum(x - k[j], 0) ** 3
            - np.maximum(x - k[-2], 0) ** 3 * (k[-1] - k[j]) / den
            + np.maximum(x - k[-1], 0) ** 3 * (k[-2] - k[j]) / den
        )
        cols.append(term / (k[-1] - k[0]) ** 2)
    return np.column_stack(cols)


for coh, d0 in risk[risk.outcome == "cvd"].groupby("cohort"):
    d = d0.copy()
    knots = np.unique(np.quantile(d.fi0, [0.05, 0.35, 0.65, 0.95]))
    # FI may be discrete in KLoSA; use however many distinct quantile knots exist.
    if len(knots) < 2:
        knots = np.array([float(d.fi0.min()), float(d.fi0.max())])
    B = rcs_basis(d.fi0.to_numpy(), knots)
    names = ["FI_linear"] + [f"FI_rcs_{i}" for i in range(1, B.shape[1])]
    X = pd.DataFrame(B, columns=names, index=d.index)
    try:
        f = sm.PHReg(
            d.age_end.to_numpy(float),
            X.to_numpy(float),
            status=d.event.to_numpy(int),
            entry=d.age0.to_numpy(float),
            ties="efron",
        ).fit(method="bfgs", maxiter=4000)
        V = np.asarray(f.cov_params(), float)
        beta = np.asarray(f.params, float)
        grid = np.linspace(float(d.fi0.min()), float(d.fi0.max()), 101)
        Bg = rcs_basis(grid, knots)
        B0 = rcs_basis(np.array([0.10]), knots)[0]
        for val, bv in zip(grid, Bg):
            delta = bv - B0
            lp = float(delta @ beta)
            se = float(np.sqrt(max(0, delta @ V @ delta)))
            rcsrows.append(
                {
                    "cohort": coh,
                    "FI": val,
                    "reference_FI": 0.10,
                    "HR_vs_ref": np.exp(lp),
                    "CI_low": np.exp(lp - 1.96 * se),
                    "CI_high": np.exp(lp + 1.96 * se),
                    "linear_term_included": True,
                    "knots": ";".join(f"{z:.5f}" for z in knots),
                    "observed_min": float(d.fi0.min()),
                    "observed_max": float(d.fi0.max()),
                    "n": len(d),
                    "events": int(d.event.sum()),
                }
            )
    except Exception:
        raise

# Per-cohort risk set audit plus expected CHARLS table totals.
risk_audit = (
    risk.groupby(["cohort", "outcome"])
    .agg(
        n_risk=("pid", "size"),
        events=("event", "sum"),
        low_tier=("tier_median", lambda x: int((x == 0).sum())),
        high_tier=("tier_median", lambda x: int((x == 1).sum())),
    )
    .reset_index()
)
expected = {"cvd": (10493, 2590), "stroke": (11823, 740), "diabetes": (11386, 1722)}
for outcome, (n, e) in expected.items():
    r = risk_audit[(risk_audit.cohort == "CHARLS") & (risk_audit.outcome == outcome)]
    got = (int(r.n_risk.iloc[0]), int(r.events.iloc[0])) if len(r) else None
    if got != (n, e):
        raise AssertionError(
            "CHARLS TABLE2 TARGET MISMATCH", outcome, "expected", (n, e), "got", got
        )

# Output prevalence and covariate missingness/proxy suitability.
base.groupby("cohort").agg(
    n_baseline=("pid", "size"),
    age_mean=("age0", "mean"),
    fi_mean=("fi0", "mean"),
    fi_median=("fi0", "median"),
    fi_sd=("fi0", "std"),
    noncmd_mean=("fi_noncmd0", "mean"),
).reset_index().to_csv(OUT / "baseline_summary.csv", index=False)
base.groupby("cohort")[["edu", "partnered", "wealth_t3"]].agg(["count", "mean"]).to_csv(
    OUT / "covariate_coverage.csv"
)
pd.DataFrame(binrows).to_csv(OUT / "binary_median_reproduction.csv", index=False)
pd.DataFrame(controws).to_csv(OUT / "continuous_fi_attained_age.csv", index=False)
pd.DataFrame(covrows).to_csv(OUT / "continuous_fi_stepwise_ses.csv", index=False)
pd.DataFrame(nonrows).to_csv(OUT / "continuous_fi_noncmd_sensitivity.csv", index=False)
pd.DataFrame(landrows).to_csv(
    OUT / "continuous_fi_landmark_sensitivity.csv", index=False
)
pd.DataFrame(rcsrows).to_csv(OUT / "cvd_fi_rcs_curve.csv", index=False)
risk_audit.to_csv(OUT / "riskset_audit.csv", index=False)

meta = {
    "baseline": "multicohort_fi_panel_v4.csv, one earliest row by cohort/pid/wave after FI 0-1 and age >40 <=95; CHARLS IDs zero-padded to 12 digits",
    "followup": "all v4 rows plus only v5 CHARLS wave_std==6 rows not in v4; baseline remains v4",
    "outcomes": OUTCOMES,
    "prevalent": "exclude outcome present at baseline; first later positive row is incident event; censor at last age",
    "binary_replication": "follow-up time Cox, baseline age-band dummy covariates (40,55]/(55,65]/(65,75]/(75,95], Efron ties; median high is FI strictly greater than cohort median",
    "continuous_primary": "attained age time scale with delayed entry at baseline age; Efron ties; HR per 0.10 FI",
    "RCS": "CVD attained-age Cox with explicit linear FI term plus 2 restricted cubic components, knots at FI quantiles 5/35/65/95, reference FI 0.10, predictions over cohort-specific observed min-max",
    "landmark": "exclude women whose event is positive at first follow-up; begin age-time risk at that first follow-up age",
    "nonCMD": "baseline mean of non-CMD deficit items after excluding heart disease, stroke, diabetes and hypertension items",
    "SES": "education, partnered, wealth_t3 from person-level harmonized table; wealth_t3 is a within-cohort tertile of household wealth or income, and some fields use first non-missing/modal across waves, so this is an approximate baseline SES sensitivity",
    "outputs": "CSV files in the local results directory",
}
(OUT / "analysis_metadata.json").write_text(
    json.dumps(meta, indent=2), encoding="utf-8"
)
print(
    "\nCHARLS risk-set audit:\n",
    risk_audit[risk_audit.cohort == "CHARLS"].to_string(index=False),
)
print(
    "\nBinary reproduction:\n",
    pd.DataFrame(binrows)[pd.DataFrame(binrows).cohort == "CHARLS"].to_string(
        index=False
    ),
)
print("\nContinuous models:\n", pd.DataFrame(controws).to_string(index=False))
print("\nStepwise SES:\n", pd.DataFrame(covrows).to_string(index=False))
print("\nLandmark:\n", pd.DataFrame(landrows).to_string(index=False))
print("\nDone; outputs:", OUT)

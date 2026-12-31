"""Confirmed-negative and endpoint-assessable sensitivity for continuous baseline FI.

Aggregate outputs only. The original risk-set totals are asserted before fitting.
"""

from settings import OUT as BASE_OUTPUT
from settings import ROOT

OUT = BASE_OUTPUT / "fi"
ROOT = ROOT / "derived"

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

ITEMS = {
    "cvd": ["hearte_def", "stroke_def"],
    "stroke": ["stroke_def"],
    "diabetes": ["diabe_def"],
}
EXPECTED = {
    "HRS": [(15539, 3819), (17647, 1687), (15972, 2679)],
    "ELSA": [(7290, 1347), (8152, 380), (7942, 594)],
    "CHARLS": [(10493, 2590), (11823, 740), (11386, 1722)],
    "SHARE": [(40964, 5814), (45052, 2388), (41915, 3576)],
    "KLoSA": [(4383, 323), (4684, 161), (4193, 386)],
    "MHAS": [(8094, 1185), (8129, 202), (6276, 666)],
}


def read_panel(name, extra=False):
    d = pd.read_csv(
        ROOT / name,
        usecols=[
            "cohort",
            "pid",
            "wave_std",
            "agey_std",
            "fi",
            "hearte_def",
            "stroke_def",
            "diabe_def",
        ],
        low_memory=False,
    )
    if extra:
        d = d.loc[d.cohort.eq("CHARLS") & d.wave_std.eq(6)].copy()
    d.pid = d.pid.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    ch = d.cohort.eq("CHARLS") & d.pid.str.isdigit()
    d.loc[ch, "pid"] = d.loc[ch, "pid"].str.zfill(12)
    return d.loc[d.fi.between(0, 1)].dropna(subset=["wave_std", "agey_std", "pid"])


def calculate():
    p = read_panel("multicohort_fi_panel_v4.csv")
    assert not ((p.cohort == "CHARLS") & (p.wave_std == 6)).any()
    add = read_panel("multicohort_fi_panel_v5_with_charls_w6.csv", True)
    jobs = []
    for c, expected in EXPECTED.items():
        s = p.loc[p.cohort == c].sort_values(["pid", "wave_std"], kind="stable")
        b = (
            s.drop_duplicates("pid")
            .set_index("pid")
            .rename(columns={"agey_std": "age0", "wave_std": "wave0"})
        )
        b = b.loc[(b.age0 > 40) & (b.age0 <= 95)].copy()
        if c == "CHARLS":
            s = pd.concat([s, add], ignore_index=True)
        s = s.join(b[["wave0"]], on="pid", how="inner")
        s = s.loc[s.wave_std > s.wave0]
        last = s.drop_duplicates("pid", keep="last").set_index("pid").agey_std
        for idx, (o, cols) in enumerate(ITEMS.items()):
            h = s[cols].eq(1).any(axis=1)
            # One positive component confirms the composite, even if the other is missing.
            known = h | s[cols].eq(0).all(axis=1)
            first = s.loc[h].drop_duplicates("pid").set_index("pid").agey_std
            assessed = (
                s.loc[known]
                .drop_duplicates("pid", keep="last")
                .set_index("pid")
                .agey_std
            )
            d = b.loc[~b[cols].eq(1).any(axis=1)].copy()
            d["event"] = d.index.isin(first.index).astype(int)
            d["original_stop"] = first.reindex(d.index).fillna(last)
            orig = d.loc[d.original_stop > d.age0]
            counts = (len(orig), int(orig.event.sum()))
            assert counts == expected[idx], (c, o, counts, expected[idx])
            audit = dict(
                cohort=c,
                outcome=o,
                original_n=counts[0],
                original_events=counts[1],
                baseline_any_missing=int(orig[cols].isna().any(axis=1).sum()),
                baseline_all_missing=int(orig[cols].isna().all(axis=1).sum()),
                baseline_heart_missing=int(orig.hearte_def.isna().sum())
                if o == "cvd"
                else None,
                baseline_stroke_missing=int(orig.stroke_def.isna().sum())
                if o == "cvd"
                else None,
            )
            d["stop"] = first.reindex(d.index).fillna(assessed)
            strict = d.loc[d[cols].eq(0).all(axis=1) & d.stop.gt(d.age0)].copy()
            audit["strict_outside_original"] = int(
                (~strict.index.isin(orig.index)).sum()
            )
            jobs.append((audit, strict))
    print("All 18 original risk sets and event counts match Table 2.", flush=True)
    rows = []
    for audit, d in jobs:
        ne = int(d.event.sum())
        row = dict(
            **audit, n=len(d), events=ne, HR=np.nan, CI_low=np.nan, CI_high=np.nan
        )
        if ne > 0 and d.fi.nunique() > 1:
            fit = PHReg(
                d.stop.to_numpy(float),
                d.fi.to_numpy(float)[:, None] / 0.10,
                status=d.event.to_numpy(int),
                entry=d.age0.to_numpy(float),
                ties="efron",
            ).fit(method="bfgs", maxiter=2000, disp=False)
            assert (
                fit.mle_retvals["converged"]
                if hasattr(fit, "mle_retvals")
                else np.isfinite(fit.bse[0])
            )
            est = fit.params[0]
            lo, hi = est + 1.96 * fit.bse[0] * np.array([-1.0, 1.0])
            row.update(HR=np.exp(est), CI_low=np.exp(lo), CI_high=np.exp(hi))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "baseline_observed_sensitivity.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    calculate()

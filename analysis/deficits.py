"""Verify the full-sample dip inputs and describe observed deficit counts. Aggregate exports only."""

from settings import OUT as BASE_OUTPUT
from settings import ROOT

OUT = BASE_OUTPUT / "diagnostics"

import numpy as np
import pandas as pd
from diptest import diptest


def counts(cohort, sample, d):
    n = len(d)
    zero, one = (int(d.deficits.eq(j).sum()) for j in (0, 1))
    return dict(
        cohort=cohort,
        sample=sample,
        women=d.pid.nunique(),
        observations=n,
        min_items=int(d.n_def.min()),
        max_items=int(d.n_def.max()),
        complete_at_max_items=int(d.n_def.eq(d.n_def.max()).sum()),
        mean_deficits=d.deficits.mean(),
        zero=zero,
        zero_pct=100 * zero / n,
        one=one,
        one_pct=100 * one / n,
        zero_or_one_pct=100 * (zero + one) / n,
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain active.")
    panel = pd.read_csv(ROOT / "derived/multicohort_fi_panel_v4.csv", low_memory=False)
    archive = pd.read_csv(
        ROOT / "submission/release_v9/results/cluster_kmeans_v9_features.csv",
        low_memory=False,
    )
    rows, dips = [], []
    for cohort in ("KLoSA", "SHARE"):
        d = panel.loc[panel.cohort.eq(cohort) & panel.fi.between(0, 1)].copy()
        assert d[["pid", "wave_std", "agey_std"]].notna().all().all()
        d["pid"] = d.pid.astype(str)
        d = d.sort_values(["pid", "wave_std"], kind="stable")
        items = d.filter(regex="_def$").drop(columns=["n_def"])
        assert (items.isna() | items.isin([0, 1])).all().all()
        assert items.count(axis=1).eq(d.n_def).all()
        d["deficits"] = items.sum(axis=1).astype(int)
        assert np.allclose(d.deficits / d.n_def, d.fi, rtol=0, atol=1e-12)
        b = d.drop_duplicates("pid")
        rows.append(counts(cohort, "earliest_valid_v4", b))
        rows.append(
            counts(
                cohort,
                "earliest_valid_v4_age_gt40_le95",
                b.loc[b.agey_std.gt(40) & b.agey_std.le(95)],
            )
        )
        win = d.loc[d.agey_std.ge(50) & d.agey_std.lt(85)].copy()
        win["age_bin"] = (win.agey_std // 5).astype(int) * 5
        by_bin = win.pivot_table(
            index="pid", columns="age_bin", values="fi", aggfunc="mean"
        ).dropna(thresh=3)
        m = by_bin.to_numpy(float)
        zmean = np.nanmean((m - np.nanmean(m, axis=0)) / np.nanstd(m, axis=0), axis=1)
        ref = archive.loc[archive.cohort.eq(cohort)].set_index("pid")
        assert len(ref) == len(m) and ref.index.is_unique
        assert np.allclose(
            zmean, ref.zmean.reindex(by_bin.index).to_numpy(), rtol=0, atol=1e-12
        )
        dip, p = diptest(zmean)
        dips.append(
            dict(
                cohort=cohort,
                women=len(zmean),
                dip=dip,
                p_interpolated=p,
                p_display="<0.001" if p < 0.001 else f"{p:.3f}",
                distinct_zmeans_rounded_12=len(np.unique(np.round(zmean, 12))),
            )
        )
        visits = win.loc[win.pid.isin(by_bin.index)]
        rows.append(
            counts(
                cohort, "profile_first_visit_50_to_lt85", visits.drop_duplicates("pid")
            )
        )
        rows.append(counts(cohort, "profile_all_visits_50_to_lt85", visits))
    for label, data in [("observed_deficits", rows), ("profile_dip", dips)]:
        out = pd.DataFrame(data)
        out.to_csv(OUT / (label + ".csv"), index=False)
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()

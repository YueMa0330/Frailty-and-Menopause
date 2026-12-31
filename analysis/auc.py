"""Rebuild Table S3b. No individual records are exported.

Requires Python, pandas, numpy, scikit-learn. MENOPAUSE_ROOT points to the
project holding the harmonised analysis panels. Table 2 counts are checked
against riskset_audit.csv from baseline_fi.py.
"""

from settings import OUT as BASE_OUTPUT
from settings import ROOT

OUT = BASE_OUTPUT / "fi"
AUDIT = OUT / "riskset_audit.csv"
OLD = OUT / "S3b.csv"


import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

RES = ROOT / "submission/release_v9/results"
PANEL = ROOT / "derived/multicohort_fi_panel_v4.csv"
W6 = ROOT / "derived/multicohort_fi_panel_v5_with_charls_w6.csv"
COHORTS = ["HRS", "ELSA", "CHARLS", "SHARE", "KLoSA", "MHAS"]
OUTCOMES = {"cvd": ["hearte_def", "stroke_def"], "diabetes": ["diabe_def"]}
ID = ["cohort", "pid"]
KEY = ID + ["wave_std"]
COLS = KEY + ["agey_std", "fi", "hearte_def", "stroke_def", "diabe_def"]


def load_panel(path):
    d = pd.read_csv(path, usecols=COLS, low_memory=False)
    d["pid"] = d.pid.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    ch = d.cohort.eq("CHARLS") & d.pid.str.isnumeric()
    d.loc[ch, "pid"] = d.loc[ch, "pid"].str.zfill(12)
    return d


def valid(d):
    return d.loc[
        d.fi.between(0, 1) & d.agey_std.notna() & d.wave_std.notna()
    ].sort_values(KEY, kind="stable")


def analysis_sets():
    d, w = load_panel(PANEL), load_panel(W6)
    w = w.loc[w.cohort.eq("CHARLS") & w.wave_std.eq(6)]
    w = w.loc[~pd.MultiIndex.from_frame(w[KEY]).isin(pd.MultiIndex.from_frame(d[KEY]))]
    b = valid(d).drop_duplicates(ID).set_index(ID)
    b = b.loc[b.agey_std.gt(40) & b.agey_std.le(95)].rename(
        columns={"agey_std": "age", "wave_std": "wave0"}
    )
    follow = valid(pd.concat([d, w], ignore_index=True)).join(
        b[["wave0"]], on=ID, how="inner"
    )
    follow = follow.loc[follow.wave_std.ge(follow.wave0)]
    assert not follow.duplicated(KEY).any()
    last_age = follow.drop_duplicates(ID, keep="last").set_index(ID).agey_std
    for outcome, cols in OUTCOMES.items():
        eligible = b.loc[~b[cols].eq(1).any(axis=1)].copy()
        positives = (
            follow.loc[follow[cols].eq(1).any(axis=1)].drop_duplicates(ID).set_index(ID)
        )
        age_at_event = positives.agey_std.reindex(eligible.index)
        end = age_at_event.fillna(last_age)
        eligible["event"] = age_at_event.notna().astype(int)
        eligible["time"] = end - eligible.age
        eligible = eligible.loc[eligible.time.gt(0)].copy()
        observed = (
            follow.loc[
                follow.wave_std.gt(follow.wave0) & follow[cols].notna().any(axis=1)
            ]
            .drop_duplicates(ID)
            .set_index(ID)
        )
        eligible["no_later_report"] = ~eligible.index.isin(observed.index)
        eligible["incomplete_baseline"] = eligible[cols].isna().any(axis=1)
        for cohort in COHORTS:
            yield cohort, outcome, eligible.loc[cohort].sort_index()


def paired_auc(d):
    y = d.event.to_numpy(int)
    fi_age = d[["fi", "age"]].to_numpy(float)
    assert d.index.is_unique and np.bincount(y).min() >= 5
    oof = np.full((len(y), 2), np.nan)
    cutpoints = []
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(
        fi_age, y
    ):
        z = StandardScaler().fit(fi_age[tr]).transform(fi_age)
        median = np.median(fi_age[tr, 0])
        cutpoints.append(median)
        binary = np.column_stack([fi_age[:, 0] > median, z[:, 1]])
        for j, design in enumerate([z, binary]):
            # Unpenalised likelihood in scikit-learn 1.9.
            model = LogisticRegression(
                C=np.inf, solver="lbfgs", tol=1e-10, max_iter=2000
            )
            model.fit(design[tr], y[tr])
            assert model.n_iter_[0] < 2000
            oof[te, j] = model.predict_proba(design[te])[:, 1]
    assert np.isfinite(oof).all()
    a, b = [roc_auc_score(y, p) for p in oof.T]
    result = dict(
        n=len(d),
        events=int(y.sum()),
        auc_continuous=a,
        auc_median=b,
        delta=a - b,
        training_fi_median_min=min(cutpoints),
        training_fi_median_max=max(cutpoints),
        baseline_item_missing=int(d.incomplete_baseline.sum()),
        no_later_report=int(d.no_later_report.sum()),
    )
    return result


def main():
    rows, baseline = [], []
    for c, o, d in analysis_sets():
        rows.append(dict(cohort=c, outcome=o, **paired_auc(d)))
        for wave, w in d.groupby("wave0"):
            for col in OUTCOMES[o]:
                baseline.append(
                    dict(
                        cohort=c,
                        outcome=o,
                        wave=wave,
                        item=col,
                        n=len(w),
                        item_missing=w[col].isna().sum(),
                        events=w.event.sum(),
                        events_among_missing=w.loc[w[col].isna(), "event"].sum(),
                    )
                )
    out = pd.DataFrame(rows)
    assert len(out) == 12 and np.allclose(
        out.delta, out.auc_continuous - out.auc_median
    )
    if AUDIT.exists():
        check = out.merge(
            pd.read_csv(AUDIT),
            on=["cohort", "outcome"],
            validate="1:1",
            suffixes=("", "_table2"),
        )
        assert (
            len(check) == 12
            and check.n.eq(check.n_risk).all()
            and check.events.eq(check.events_table2).all()
        )
    out.to_csv(OUT / "S3b.csv", index=False)
    pd.DataFrame(baseline).to_csv(OUT / "baseline_item_audit.csv", index=False)
    print(out.to_string(index=False))
    print(
        "Overall mean difference, continuous wins:",
        out.delta.mean(),
        (out.delta > 0).sum(),
    )


if __name__ == "__main__":
    main()

"""Cross-validated age-scale Cox discrimination for S3b.

Outputs only under the local output directory. The source panel is read-only.
For each cohort/outcome, five identical stratified folds train (i) continuous
baseline FI and (ii) train-fold median binary FI Cox models. Concordance is
computed on held-out rows by enumerating valid delayed-entry risk pairs:
for event i at age t_i, j is comparable iff entry_j < t_i and exit_j > t_i.
Events tied at t_i are excluded because exit_j is not strictly later. Score
ties receive half credit. Fold results are aggregated by comparable-pair count.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from settings import OUT as BASE_OUTPUT
from settings import ROOT

OUT = BASE_OUTPUT / "fi"
AUDIT = OUT / "riskset_audit.csv"
OLD = OUT / "S3b.csv"

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.tools.sm_exceptions import ConvergenceWarning

PANEL = ROOT / "derived/multicohort_fi_panel_v4.csv"
W6 = ROOT / "derived/multicohort_fi_panel_v5_with_charls_w6.csv"
COHORTS = ["HRS", "ELSA", "CHARLS", "SHARE", "KLoSA", "MHAS"]
OUTCOMES = {"cvd": ["hearte_def", "stroke_def"], "diabetes": ["diabe_def"]}
KEY = ["cohort", "pid", "wave_std"]
ID = ["cohort", "pid"]
COLS = KEY + ["agey_std", "fi", "hearte_def", "stroke_def", "diabe_def"]
SEED = 42


def load_panel(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, usecols=COLS, low_memory=False)
    d["pid"] = d.pid.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    ch = d.cohort.eq("CHARLS") & d.pid.str.isnumeric()
    d.loc[ch, "pid"] = d.loc[ch, "pid"].str.zfill(12)
    for c in ["wave_std", "agey_std", "fi", "hearte_def", "stroke_def", "diabe_def"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def valid(d: pd.DataFrame) -> pd.DataFrame:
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
        eligible["age0"] = eligible.age
        eligible["age_end"] = end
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


def fit_cox(d: pd.DataFrame, feature: str):
    x = d[[feature]].to_numpy(float)
    # A one-feature model has no singular dummy columns; fit age endpoint with
    # delayed entry at baseline age. Efron handles tied event ages.
    # PHReg includes exact entry ties. Move each entry to its next floating-point
    # value to implement (entry, exit] at observed ages without changing exits.
    mod = PHReg(
        d.age_end.to_numpy(float),
        x,
        status=d.event.to_numpy(int),
        entry=np.nextafter(d.age0.to_numpy(float), np.inf),
        ties="efron",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fit = mod.fit(method="newton", maxiter=200, disp=False, tol=1e-10)
    if not np.isfinite(fit.params).all() or not np.all(
        np.abs(mod.score(fit.params)) < 1e-5
    ):
        raise RuntimeError(
            "non-finite Cox coefficient or residual score above tolerance"
        )
    return fit


def concordance_delayed(entry, exit_age, event, score):
    """Return (concordant, tied_score, discordant, total) for one validation fold.

    Higher score means higher hazard. For each event i, compare only subjects j
    who entered before i's event age and whose exit is strictly later. A tied
    event endpoint is therefore not comparable. Score ties count 0.5.
    """
    entry = np.asarray(entry, float)
    exit_age = np.asarray(exit_age, float)
    event = np.asarray(event, int)
    score = np.asarray(score, float)
    c = t = d = 0
    for i in np.flatnonzero(event == 1):
        risk = (entry < exit_age[i]) & (exit_age > exit_age[i])
        risk[i] = False
        n = int(risk.sum())
        if n == 0:
            continue
        diff = score[i] - score[risk]
        c += int((diff > 0).sum())
        t += int((diff == 0).sum())
        d += int((diff < 0).sum())
    return c, t, d, c + t + d


def brute_force_reference(entry, exit_age, event, score):
    # Independent nested-loop implementation used as a reproducibility check.
    c = t = d = total = 0
    for i in range(len(event)):
        if int(event[i]) != 1:
            continue
        for j in range(len(event)):
            if j == i or not (entry[j] < exit_age[i] < exit_age[j]):
                continue
            total += 1
            if score[i] > score[j]:
                c += 1
            elif score[i] == score[j]:
                t += 1
            else:
                d += 1
    return c, t, d, total


def run_one(d: pd.DataFrame, cohort: str, outcome: str):
    assert d.index.is_unique and (d.age_end > d.age0).all()
    d = d.copy().reset_index(drop=True)
    y = d.event.to_numpy(int)
    assert np.bincount(y).min() >= 5
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(skf.split(d, y), 1):
        train = d.iloc[tr].copy()
        test = d.iloc[te].copy()
        med = float(train.fi.median())
        train["fi_cont"] = train.fi / 0.10
        test["fi_cont"] = test.fi / 0.10
        train["fi_binary"] = (train.fi > med).astype(float)
        test["fi_binary"] = (test.fi > med).astype(float)
        for model, feature in [
            ("continuous", "fi_cont"),
            ("train_fold_median_binary", "fi_binary"),
        ]:
            fit = fit_cox(train, feature)
            score = test[feature].to_numpy(float) * fit.params[0]
            assert np.isfinite(score).all()
            got = concordance_delayed(test.age0, test.age_end, test.event, score)
            sample = np.random.default_rng(42 + fold).choice(
                len(te), size=160, replace=False
            )
            args = [
                v[sample]
                for v in (
                    test.age0.to_numpy(),
                    test.age_end.to_numpy(),
                    test.event.to_numpy(),
                    score,
                )
            ]
            assert concordance_delayed(*args) == brute_force_reference(*args)
            times = test.age_end[test.event.eq(1)].to_numpy()
            n_entered = np.searchsorted(np.sort(test.age0), times, side="left")
            n_left = np.searchsorted(np.sort(test.age_end), times, side="right")
            assert got[3] == int((n_entered - n_left).sum()) > 0
            rows.append(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "fold": fold,
                    "model": model,
                    "n_train": len(train),
                    "events_train": int(train.event.sum()),
                    "n_validation": len(test),
                    "events_validation": int(test.event.sum()),
                    "train_fi_median": med,
                    "concordant": got[0],
                    "score_ties": got[1],
                    "discordant": got[2],
                    "comparable_pairs": got[3],
                    "c_index": (got[0] + 0.5 * got[1]) / got[3] if got[3] else np.nan,
                    "cox_coef": float(fit.params[0]),
                    "abs_cox_score": abs(float(fit.model.score(fit.params)[0])),
                }
            )
    return rows


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain active.")
    # At age 60 only the final three comparators are eligible. Exclude same-age
    # entries, future entries, tied deaths, and censoring at the event age.
    fixture = (
        [55, 60, 61, 51, 52, 54, 58, 57],
        [60, 65, 65, 60, 60, 64, 63, 63],
        [1, 0, 0, 1, 0, 0, 0, 0],
        [2, 8, 8, 2, 8, 1, 2, 3],
    )
    assert (
        concordance_delayed(*fixture) == brute_force_reference(*fixture) == (2, 2, 2, 6)
    )
    all_rows, risk_rows = [], []
    for cohort, outcome, d in analysis_sets():
        risk_rows.append(
            {
                "cohort": cohort,
                "outcome": outcome,
                "n": len(d),
                "events": int(d.event.sum()),
                "incomplete_baseline": int(d.incomplete_baseline.sum()),
                "no_later_report": int(d.no_later_report.sum()),
            }
        )
        all_rows.extend(run_one(d, cohort, outcome))
    folds = pd.DataFrame(all_rows)
    risk = pd.DataFrame(risk_rows)
    # Pair-count weighted aggregation, keeping continuous and binary folds paired.
    agg = (
        folds.assign(weighted_c=folds.concordant + 0.5 * folds.score_ties)
        .groupby(["cohort", "outcome", "model"], as_index=False)
        .agg(
            n_validation=("n_validation", "sum"),
            events_validation=("events_validation", "sum"),
            concordant=("concordant", "sum"),
            score_ties=("score_ties", "sum"),
            discordant=("discordant", "sum"),
            comparable_pairs=("comparable_pairs", "sum"),
            weighted_c=("weighted_c", "sum"),
        )
    )
    agg["c_index"] = agg.weighted_c / agg.comparable_pairs
    keys = ["cohort", "outcome"]
    assert len(risk) == 12 and len(folds) == 120 and len(agg) == 24
    assert folds.groupby(keys + ["fold"]).comparable_pairs.nunique().eq(1).all()
    wide = risk[keys + ["n", "events"]].copy()
    for label, var in [
        ("continuous", "c_continuous"),
        ("train_fold_median_binary", "c_median"),
    ]:
        part = agg.loc[agg.model.eq(label)].rename(columns={"c_index": var})
        cols = [var] + (["comparable_pairs"] if label == "continuous" else [])
        wide = wide.merge(part[keys + cols], on=keys, validate="1:1")
    wide["delta"] = wide.c_continuous - wide.c_median
    chk = agg.merge(risk, on=keys, validate="m:1")
    assert (
        chk.n.eq(chk.n_validation).all() and chk.events.eq(chk.events_validation).all()
    )
    m = risk.merge(
        pd.read_csv(AUDIT)[keys + ["n_risk", "events"]],
        on=keys,
        validate="1:1",
        suffixes=("", "_table2"),
    )
    m = m.merge(
        pd.read_csv(OLD)[
            keys + ["n", "events", "training_fi_median_min", "training_fi_median_max"]
        ],
        on=keys,
        validate="1:1",
        suffixes=("", "_auc"),
    )
    assert (
        len(m) == 12 and m.n.eq(m.n_risk).all() and m.events.eq(m.events_table2).all()
    )
    assert m.n.eq(m.n_auc).all() and m.events.eq(m.events_auc).all()
    medians = (
        folds.groupby(keys, as_index=False)
        .train_fi_median.agg(["min", "max"])
        .reset_index(drop=True)
    )
    m = m.merge(medians, on=keys, validate="1:1")
    assert np.allclose(m["min"], m.training_fi_median_min) and np.allclose(
        m["max"], m.training_fi_median_max
    )
    m.to_csv(OUT / "S3b_cindex_table2_audit.csv", index=False)
    wide.to_csv(OUT / "S3b_cindex.csv", index=False)
    folds.to_csv(OUT / "S3b_cindex_per_fold.csv", index=False)
    agg.to_csv(OUT / "S3b_cindex_aggregated_long.csv", index=False)
    meta = {
        "seed": SEED,
        "folds": 5,
        "stratification": "event status within each cohort and outcome",
        "ties": "0.5 credit for equal scores. Exclude all equal exits and entry at the event age.",
        "risk_pair_rule": "entry_j < event_age_i < exit_j",
        "model": "PHReg (entry, exit] with Efron event ties. FI per 0.10 or FI > training median.",
        "aggregation": "Sum concordant + half tied scores across held-out folds, divide by sum comparable pairs.",
        "validation": "Independent 160-row nested-loop check in each validation fold and model, toy tie fixture, and all pair denominators by sorted entry/exit counts. Table 2 and AUC counts match in all 12 sets.",
    }
    (OUT / "S3b_cindex_methodology.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(wide.to_string(index=False))
    print("Risk sets:\n", risk.to_string(index=False))


if __name__ == "__main__":
    main()

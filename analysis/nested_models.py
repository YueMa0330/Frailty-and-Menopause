"""Evaluate incremental value of continuous FI beyond traditional CV risk factors.

Runs:
1. Seven nested models (M1, M2, M3, M3b, M4, M5, M6) in linked complete-case cohorts
   across both attained-age and follow-up time scales (total FI and 19-item non-CMD FI).
2. Model 6 multivariable-adjusted restricted cubic spline curves (reference FI = 0.05).
3. Six-cohort baseline Cox models adding FI beyond traditional CV risk factors.

Outputs under STUDY_OUTPUT/benchmark/:
- part2_nested_models_complete.csv
- part2_m6_rcs_dose_response.csv
- part3_6cohorts_incremental_over_tradCV.csv
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.model_selection import StratifiedKFold
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.tools.sm_exceptions import ConvergenceWarning

import concordance as conc
import inputs as inp
import joint_models as jm
import post_report as po
import rmst_analysis as rm
from settings import OUT, RAW

OUT_DIR = OUT / "benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fast_multi_concordance(entry, exit_t, event, scores_mat):
    entry = np.asarray(entry, float)
    exit_t = np.asarray(exit_t, float)
    event = np.asarray(event, int)
    ev_idx = np.where(event == 1)[0]
    m_cols = scores_mat.shape[1]
    conc_sum = np.zeros(m_cols)
    tied_sum = np.zeros(m_cols)
    tot = 0
    for i in ev_idx:
        ti = exit_t[i]
        comp = (entry < ti) & (exit_t > ti)
        n_c = int(comp.sum())
        if n_c == 0:
            continue
        tot += n_c
        diff = scores_mat[i] - scores_mat[comp]
        conc_sum += (diff > 0).sum(axis=0)
        tied_sum += (diff == 0).sum(axis=0)
    return (conc_sum + 0.5 * tied_sum) / tot


def boot_c_se(entry_a, exit_a, ev_a, scores_dict, n_boot=200, seed=42):
    rng = np.random.default_rng(seed)
    ev_idx = np.where(ev_a == 1)[0]
    nonev_idx = np.where(ev_a == 0)[0]
    keys = list(scores_dict.keys())
    S = np.column_stack([scores_dict[k] for k in keys])
    boot_mat = np.zeros((n_boot, len(keys)))
    for b_i in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(ev_idx, size=len(ev_idx), replace=True),
                rng.choice(nonev_idx, size=len(nonev_idx), replace=True),
            ]
        )
        boot_mat[b_i] = fast_multi_concordance(entry_a[idx], exit_a[idx], ev_a[idx], S[idx])
    return {k: boot_mat[:, j] for j, k in enumerate(keys)}


def rcs_basis(x, knots):
    x = np.asarray(x, float)
    k = len(knots)
    t_km1, t_k = knots[-2], knots[-1]
    pos3 = lambda u: np.maximum(u, 0.0) ** 3
    cols = [x]
    denom = (t_k - knots[0]) ** 2
    for j in range(k - 2):
        tj = knots[j]
        cols.append(
            (
                pos3(x - tj)
                - pos3(x - t_km1) * (t_k - tj) / (t_k - t_km1)
                + pos3(x - t_k) * (t_km1 - tj) / (t_k - t_km1)
            )
            / denom
        )
    return np.column_stack(cols)


def get_knots(x):
    qs = np.quantile(x, [0.05, 0.35, 0.65, 0.95])
    if len(np.unique(np.round(qs, 8))) == 4:
        return qs
    qs3 = np.quantile(x, [0.10, 0.50, 0.90])
    if len(np.unique(np.round(qs3, 8))) == 3:
        return qs3
    pos = x[x > 0]
    q_pos = np.quantile(pos, [0.50, 0.90])
    return np.array([0.0, q_pos[0], q_pos[1]])


def fit_cox(d, cols, scale="age"):
    X = d[cols].to_numpy(float)
    keep = [i for i in range(X.shape[1]) if np.std(X[:, i]) > 1e-12]
    if scale == "age":
        mod = PHReg(
            d.age_end.to_numpy(float),
            X[:, keep],
            status=d.event.to_numpy(int),
            entry=np.nextafter(d.age0.to_numpy(float), np.inf),
            ties="efron",
        )
    else:
        mod = PHReg(
            d.fu_time.to_numpy(float),
            X[:, keep],
            status=d.event.to_numpy(int),
            ties="efron",
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = mod.fit(method="newton", maxiter=200, disp=False, tol=1e-9)
    return fit, [cols[i] for i in keep]


def run_linked():
    allb = inp.linked()
    b = allb.dropna(subset=["baseline_ever"]).copy()
    p = pd.read_csv(
        jm.V5,
        usecols=["cohort", "pid", "agey_std", "wave_std", "fi", "hearte_def", "stroke_def", "diabe_def"],
        low_memory=False,
    )
    p = p[p.cohort.isin(jm.COHORTS)].dropna(subset=["pid", "wave_std"]).copy()
    p["pid"] = pd.to_numeric(p["pid"]).astype("int64")
    p = (
        p.merge(
            allb[["cohort", "pid", "wave_std", "birth_year", "entry_wave"]].rename(
                columns={"wave_std": "fi_wave"}
            ),
            on=["cohort", "pid"],
            validate="m:1",
        )
        .sort_values(["cohort", "pid", "wave_std"])
        .reset_index(drop=True)
    )
    p["eligible"] = (
        p.fi.between(0, 1)
        & p.agey_std.gt(40)
        & p.agey_std.le(95)
        & p.wave_std.ge(p.fi_wave)
    )
    q = p[p.eligible].copy()
    q["year"] = [po.YEAR[c][w] for c, w in zip(q.cohort, q.wave_std)]
    q["nonincrease"] = q.groupby(["cohort", "pid"]).agey_std.diff().le(0)
    q["year_discrepancy"] = (q.birth_year + q.agey_std - q.year).abs().gt(2)
    q["bad_age"] = q.nonincrease | q.year_discrepancy

    v4_cols = pd.read_csv(jm.V4, nrows=0).columns.tolist()
    all_def = [c for c in v4_cols if c.endswith("_def") and c != "n_def"]
    noncmd_def = [
        c
        for c in all_def
        if c not in {"hearte_def", "stroke_def", "diabe_def", "hibpe_def"}
    ]
    v4 = pd.read_csv(
        jm.V4, usecols=["cohort", "pid", "wave_std"] + noncmd_def, low_memory=False
    )
    v4 = v4[v4.cohort.isin(["HRS", "ELSA", "CHARLS"])].dropna(subset=["pid", "wave_std"]).copy()
    v4["pid"] = pd.to_numeric(v4["pid"]).astype("int64")
    v4["fi_noncmd"] = v4[noncmd_def].mean(axis=1)

    key_map = {"HRS": "hhidpn", "ELSA": "idauniqc", "CHARLS": "ID"}
    raw_cache = {}
    for coh in ["HRS", "ELSA", "CHARLS"]:
        fp = RAW / f"{coh.lower()}.csv"
        cols_all = pd.read_csv(fp, nrows=0).columns.tolist()
        want = [
            key_map[coh], "wave", "hibpe", "diabe", "smokev",
            "smoken", "bmi", "mbmi", "drink", "drinkl", "raeducl",
        ]
        use = [col for col in cols_all if col.split(" (")[0].strip() in want]
        r = pd.read_csv(fp, usecols=use, low_memory=False)
        r.columns = [col.split(" (")[0].strip() for col in r.columns]
        r["pid"] = pd.to_numeric(r[key_map[coh]]).astype("int64")
        r["wave_std"] = pd.to_numeric(r["wave"]).astype("int64")
        if "bmi" not in r and "mbmi" in r:
            r["bmi"] = r["mbmi"]
        if "drink" not in r and "drinkl" in r:
            r["drink"] = r["drinkl"]
        for col in ["hibpe", "diabe", "smokev", "smoken", "bmi", "drink", "raeducl"]:
            if col in r:
                r[col] = pd.to_numeric(r[col], errors="coerce")
        raw_cache[coh] = r[["pid", "wave_std", "hibpe", "diabe", "smokev", "smoken", "bmi", "drink", "raeducl"]]

    def build_linked_ds(c, out):
        bc = b[b.cohort.eq(c)].copy()
        pc = p[p.cohort.eq(c)].copy()
        qc = q[q.cohort.eq(c)].copy()
        if out == "CVD":
            ds, _ = po.risk(
                bc, pc[pc.pid.isin(bc.pid)], qc[qc.pid.isin(bc.pid)],
                ["hearte_def", "stroke_def"], True,
            )
        else:
            ds = rm.mortality(bc)
        ds = ds.merge(
            v4[["cohort", "pid", "wave_std", "fi_noncmd"]],
            on=["cohort", "pid", "wave_std"],
            how="left",
        )
        r = raw_cache[c]
        m_en = ds.merge(r, left_on=["pid", "entry_wave"], right_on=["pid", "wave_std"], how="left", suffixes=("", "_en"))
        m_fi = ds.merge(r, on=["pid", "wave_std"], how="left", suffixes=("", "_fi"))
        for col in ["hibpe", "diabe", "smokev", "smoken", "bmi", "drink", "raeducl"]:
            m_en[col] = m_en[col].fillna(m_fi[col])
        r_prior = r[r.pid.isin(ds.pid)].merge(ds[["pid", "entry_wave"]], on="pid")
        r_prior = r_prior[r_prior.wave_std <= r_prior.entry_wave].sort_values(["pid", "wave_std"])
        bmi_last = r_prior.dropna(subset=["bmi"]).groupby("pid").tail(1)[["pid", "bmi"]].rename(columns={"bmi": "bmi_prior"})
        m_en = m_en.merge(bmi_last, on="pid", how="left")
        m_en["bmi"] = m_en["bmi"].fillna(m_en["bmi_prior"])
        m_en["age0"] = m_en["entry"]
        m_en["age_end"] = m_en["stop"]
        m_en["fu_time"] = m_en["stop"] - m_en["entry"]
        return m_en

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows_out = []
    curve_rows = []
    model_names = ["M1_tradCV", "M2_plusMeno", "M3_binMed", "M3b_bin025", "M4_tier3", "M5_contFI", "M6_rcsFI"]

    for scale in ["age", "followup"]:
        for c, out in [("HRS", "CVD"), ("HRS", "MORT"), ("ELSA", "CVD"), ("CHARLS", "CVD"), ("CHARLS", "MORT")]:
            d = (
                build_linked_ds(c, out)
                .dropna(subset=["hibpe", "diabe", "smokev", "smoken", "bmi", "drink", "birth", "education", "menopause_age", "fi", "fi_noncmd"])
                .copy()
                .reset_index(drop=True)
            )
            d = d[d.fu_time > 0].copy().reset_index(drop=True)
            d["age_c"] = (d["age0"] - d["age0"].mean()) / 10.0
            d["bmi_c"] = d["bmi"] - d["bmi"].mean()
            d["meno_c"] = (50.0 - d["menopause_age"]) / 10.0
            m1_cols = (["age_c"] if scale == "followup" else []) + [
                "birth", "education", "hibpe", "diabe", "smokev", "smoken", "bmi_c", "drink"
            ]
            m2_cols = m1_cols + ["meno_c"]

            for fi_type, fi_col in [("total_FI", "fi"), ("nonCMD_FI", "fi_noncmd")]:
                d["fi_use"] = d[fi_col]
                d["fi_010"] = d["fi_use"] / 0.10
                d["bin_025"] = (d["fi_use"] >= 0.25).astype(float)
                d["t3_pre"] = ((d["fi_use"] > 0.10) & (d["fi_use"] < 0.25)).astype(float)
                d["t3_frail"] = (d["fi_use"] >= 0.25).astype(float)
                d["bin_med_all"] = (d["fi_use"] > d["fi_use"].median()).astype(float)
                k_all = get_knots(d["fi_use"].to_numpy(float))
                B_all = rcs_basis(d["fi_use"].to_numpy(float), k_all)
                rcols_all = [f"rcs_{j}" for j in range(B_all.shape[1])]
                for j, rc in enumerate(rcols_all):
                    d[rc] = B_all[:, j]

                f1, u1 = fit_cox(d, m1_cols, scale)
                f2, u2 = fit_cox(d, m2_cols, scale)
                f3m, u3m = fit_cox(d, m2_cols + ["bin_med_all"], scale)
                f3c, u3c = fit_cox(d, m2_cols + ["bin_025"], scale)
                f4, u4 = fit_cox(d, m2_cols + ["t3_pre", "t3_frail"], scale)
                f5, u5 = fit_cox(d, m2_cols + ["fi_010"], scale)
                f6, u6 = fit_cox(d, m2_cols + rcols_all, scale)
                f_t4c, _ = fit_cox(d, m2_cols + ["t3_pre", "t3_frail", "fi_010"], scale)

                if scale == "age" and fi_type == "total_FI":
                    r_idx = [u6.index(rc) for rc in rcols_all]
                    beta_r = f6.params[r_idx]
                    cov_r = f6.cov_params()[np.ix_(r_idx, r_idx)]
                    B_ref = rcs_basis([0.05], k_all)[0]
                    grid = np.array([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50])
                    B_g = rcs_basis(grid, k_all) - B_ref
                    lp = B_g @ beta_r
                    se = np.sqrt(np.diag(B_g @ cov_r @ B_g.T))
                    for xi, lpi, sei in zip(grid, lp, se):
                        curve_rows.append(
                            {
                                "cohort": c, "outcome": out, "fi": xi,
                                "HR": np.exp(lpi),
                                "lo": np.exp(lpi - 1.96 * sei),
                                "hi": np.exp(lpi + 1.96 * sei),
                            }
                        )

                acc = {m: [0, 0, 0, 0] for m in model_names}
                oof = {m: np.zeros(len(d)) for m in model_names}
                for tr_idx, va_idx in skf.split(d, d.event):
                    tr = d.iloc[tr_idx].copy()
                    va = d.iloc[va_idx].copy()
                    med_tr = tr["fi_use"].median()
                    tr["bin_med_tr"] = (tr["fi_use"] > med_tr).astype(float)
                    va["bin_med_tr"] = (va["fi_use"] > med_tr).astype(float)
                    ktr = get_knots(tr["fi_use"].to_numpy(float))
                    Btr = rcs_basis(tr["fi_use"].to_numpy(float), ktr)
                    Bva = rcs_basis(va["fi_use"].to_numpy(float), ktr)
                    rtcols = [f"rt_{j}" for j in range(Btr.shape[1])]
                    for j, rc in enumerate(rtcols):
                        tr[rc] = Btr[:, j]
                        va[rc] = Bva[:, j]
                    specs = {
                        "M1_tradCV": m1_cols, "M2_plusMeno": m2_cols,
                        "M3_binMed": m2_cols + ["bin_med_tr"], "M3b_bin025": m2_cols + ["bin_025"],
                        "M4_tier3": m2_cols + ["t3_pre", "t3_frail"],
                        "M5_contFI": m2_cols + ["fi_010"], "M6_rcsFI": m2_cols + rtcols,
                    }
                    en_va = va.age0.to_numpy(float) if scale == "age" else np.zeros(len(va))
                    ex_va = va.age_end.to_numpy(float) if scale == "age" else va.fu_time.to_numpy(float)
                    for mn, cols in specs.items():
                        fit, used = fit_cox(tr, cols, scale)
                        sc = va[used].to_numpy(float) @ fit.params
                        oof[mn][va_idx] = sc
                        cc, tt, dd, tot = conc.concordance_delayed(en_va, ex_va, va.event.to_numpy(int), sc)
                        acc[mn][0] += cc
                        acc[mn][1] += tt
                        acc[mn][2] += dd
                        acc[mn][3] += tot

                cvals = {m: (acc[m][0] + 0.5 * acc[m][1]) / acc[m][3] for m in model_names}
                en_all = d.age0.to_numpy(float) if scale == "age" else np.zeros(len(d))
                ex_all = d.age_end.to_numpy(float) if scale == "age" else d.fu_time.to_numpy(float)
                boot_c = boot_c_se(en_all, ex_all, d.event.to_numpy(int), oof, n_boot=200, seed=42)
                n_ev = int(d.event.sum())
                full_map = {
                    "M1_tradCV": (f1, u1, None), "M2_plusMeno": (f2, u2, f1),
                    "M3_binMed": (f3m, u3m, f2), "M3b_bin025": (f3c, u3c, f2),
                    "M4_tier3": (f4, u4, f2), "M5_contFI": (f5, u5, f2), "M6_rcsFI": (f6, u6, f5),
                }
                for mn in model_names:
                    fobj, ucols, base_f = full_map[mn]
                    lr = 2.0 * (fobj.llf - base_f.llf) if base_f is not None else np.nan
                    df_d = len(ucols) - len(base_f.params) if base_f is not None else np.nan
                    plr = float(chi2.sf(max(0.0, lr), df_d)) if (base_f is not None and df_d > 0) else np.nan
                    se_c = float(np.std(boot_c[mn], ddof=1))
                    d_m2 = boot_c[mn] - boot_c["M2_plusMeno"]
                    d_m4 = boot_c[mn] - boot_c["M4_tier3"]
                    hr_fi = hr_lo = hr_hi = p_fi = np.nan
                    if mn == "M5_contFI":
                        b_fi = float(f5.params[-1])
                        s_fi = float(f5.bse[-1])
                        hr_fi = float(np.exp(b_fi))
                        hr_lo = float(np.exp(b_fi - 1.96 * s_fi))
                        hr_hi = float(np.exp(b_fi + 1.96 * s_fi))
                        p_fi = float(2.0 * norm.sf(abs(b_fi / s_fi)))
                    lr_cm4 = float(2.0 * (f_t4c.llf - f4.llf))
                    p_cm4 = float(chi2.sf(max(0.0, lr_cm4), 1))
                    lr_m4c = float(2.0 * (f_t4c.llf - f5.llf))
                    p_m4c = float(chi2.sf(max(0.0, lr_m4c), 2))
                    rows_out.append(
                        {
                            "scale": scale, "cohort": c, "outcome": out, "fi_type": fi_type,
                            "n": len(d), "events": n_ev, "model": mn, "df": len(ucols),
                            "c_index": cvals[mn], "c_se_boot": se_c,
                            "c_ci_lo": cvals[mn] - 1.96 * se_c, "c_ci_hi": cvals[mn] + 1.96 * se_c,
                            "dC_vs_M1": cvals[mn] - cvals["M1_tradCV"],
                            "dC_vs_M2": cvals[mn] - cvals["M2_plusMeno"],
                            "dC_vs_M2_se": float(np.std(d_m2, ddof=1)),
                            "dC_vs_M2_p": float(2 * norm.sf(abs((cvals[mn] - cvals["M2_plusMeno"]) / max(1e-9, np.std(d_m2, ddof=1))))) if mn not in ("M1_tradCV", "M2_plusMeno") else np.nan,
                            "dC_vs_M4": cvals[mn] - cvals["M4_tier3"],
                            "dC_vs_M4_se": float(np.std(d_m4, ddof=1)),
                            "llf": float(fobj.llf), "AIC": float(-2 * fobj.llf + 2 * len(ucols)),
                            "BIC": float(-2 * fobj.llf + np.log(n_ev) * len(ucols)),
                            "LR_vs_ref": float(lr) if pd.notna(lr) else np.nan, "LR_df": df_d, "LR_p": plr,
                            "M5_HR_per_010": hr_fi, "M5_HR_lo": hr_lo, "M5_HR_hi": hr_hi, "M5_p": p_fi,
                            "LR_cont_beyond_M4": lr_cm4, "p_cont_beyond_M4": p_cm4,
                            "LR_M4_beyond_cont": lr_m4c, "p_M4_beyond_cont": p_m4c,
                        }
                    )
            print(f"Linked done {scale:8s} {c:6s} {out:4s}", flush=True)

    pd.DataFrame(rows_out).to_csv(OUT_DIR / "part2_nested_models_complete.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(OUT_DIR / "part2_m6_rcs_dose_response.csv", index=False)


def run_six_cohorts():
    cfg = {
        "HRS": ("hrs.csv", "hhidpn"),
        "ELSA": ("elsa.csv", "idauniqc"),
        "CHARLS": ("charls.csv", "ID"),
        "SHARE": ("share.csv", "mergeid"),
        "KLoSA": ("klosa.csv", "pid"),
        "MHAS": ("mhas.csv", "rahhidnp"),
    }
    raw_covs = {}
    for coh, (fn, pidcol) in cfg.items():
        fp = RAW / fn
        cols_all = pd.read_csv(fp, nrows=0).columns.tolist()
        want = [pidcol, "wave", "rabyear", "hibpe", "diabe", "smokev", "smoken", "bmi", "mbmi", "raeducl"]
        use = [col for col in cols_all if col.split(" (")[0].strip() in want]
        r = pd.read_csv(fp, usecols=use, low_memory=False)
        r.columns = [col.split(" (")[0].strip() for col in r.columns]
        pid = r[pidcol].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        if coh == "CHARLS":
            m = pid.str.isnumeric()
            pid.loc[m] = pid.loc[m].str.zfill(12)
        r["pid"] = pid
        r["wave0"] = pd.to_numeric(r["wave"], errors="coerce")
        if "bmi" not in r and "mbmi" in r:
            r["bmi"] = r["mbmi"]
        for col in ["rabyear", "hibpe", "diabe", "smokev", "smoken", "bmi", "raeducl"]:
            r[col] = pd.to_numeric(r[col], errors="coerce") if col in r else np.nan
        raw_covs[coh] = r[["pid", "wave0", "rabyear", "hibpe", "diabe", "smokev", "smoken", "bmi", "raeducl"]]

    v4_cols = pd.read_csv(conc.PANEL, nrows=0).columns.tolist()
    all_def = [c for c in v4_cols if c.endswith("_def") and c != "n_def"]
    noncmd_def = [c for c in all_def if c not in {"hearte_def", "stroke_def", "diabe_def", "hibpe_def"}]
    v4_extra = pd.read_csv(conc.PANEL, usecols=["cohort", "pid", "wave_std"] + noncmd_def, low_memory=False)
    v4_extra["pid"] = v4_extra.pid.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    ch_m = v4_extra.cohort.eq("CHARLS") & v4_extra.pid.str.isnumeric()
    v4_extra.loc[ch_m, "pid"] = v4_extra.loc[ch_m, "pid"].str.zfill(12)
    v4_extra["wave0"] = pd.to_numeric(v4_extra["wave_std"], errors="coerce")
    v4_extra["fi_noncmd"] = v4_extra[noncmd_def].mean(axis=1)
    v4_extra = v4_extra[["cohort", "pid", "wave0", "fi_noncmd"]]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows6 = []
    mnames = ["M1_tradCV", "M3_binMed", "M3b_bin025", "M4_tier3", "M5_contFI", "M6_rcsFI"]
    for coh, out, d in conc.analysis_sets():
        d = d.reset_index().assign(cohort=coh).merge(v4_extra, on=["cohort", "pid", "wave0"], how="left")
        d = d.merge(raw_covs[coh], on=["pid", "wave0"], how="left")
        req = ["rabyear", "raeducl", "hibpe", "diabe", "smokev", "smoken", "fi", "fi_noncmd"]
        d_cc = d.dropna(subset=req).copy().reset_index(drop=True)
        d_cc["birth_c"] = (d_cc["rabyear"] - 1950.0) / 10.0
        d_cc["edu2"] = (d_cc["raeducl"] == 2).astype(float)
        d_cc["edu3"] = (d_cc["raeducl"] == 3).astype(float)
        base_cols = ["birth_c", "edu2", "edu3", "hibpe", "diabe", "smokev", "smoken"]

        for fi_type, fi_col in [("total_FI", "fi"), ("nonCMD_FI", "fi_noncmd")]:
            d_cc["fi_use"] = d_cc[fi_col]
            d_cc["fi_010"] = d_cc["fi_use"] / 0.10
            d_cc["bin_025"] = (d_cc["fi_use"] >= 0.25).astype(float)
            d_cc["t3_pre"] = ((d_cc["fi_use"] > 0.10) & (d_cc["fi_use"] < 0.25)).astype(float)
            d_cc["t3_frail"] = (d_cc["fi_use"] >= 0.25).astype(float)
            d_cc["bin_med_all"] = (d_cc["fi_use"] > d_cc["fi_use"].median()).astype(float)
            k_all = get_knots(d_cc["fi_use"].to_numpy(float))
            B_all = rcs_basis(d_cc["fi_use"].to_numpy(float), k_all)
            rcols = [f"rcs_{j}" for j in range(B_all.shape[1])]
            for j, rc in enumerate(rcols):
                d_cc[rc] = B_all[:, j]

            f1, u1 = fit_cox(d_cc, base_cols)
            f4, u4 = fit_cox(d_cc, base_cols + ["t3_pre", "t3_frail"])
            f5, u5 = fit_cox(d_cc, base_cols + ["fi_010"])
            f6, u6 = fit_cox(d_cc, base_cols + rcols)
            ft4c, _ = fit_cox(d_cc, base_cols + ["t3_pre", "t3_frail", "fi_010"])

            acc = {m: [0, 0, 0, 0] for m in mnames}
            for tr_idx, va_idx in skf.split(d_cc, d_cc.event):
                tr = d_cc.iloc[tr_idx].copy()
                va = d_cc.iloc[va_idx].copy()
                med_tr = tr["fi_use"].median()
                tr["bin_med_tr"] = (tr["fi_use"] > med_tr).astype(float)
                va["bin_med_tr"] = (va["fi_use"] > med_tr).astype(float)
                ktr = get_knots(tr["fi_use"].to_numpy(float))
                Btr = rcs_basis(tr["fi_use"].to_numpy(float), ktr)
                Bva = rcs_basis(va["fi_use"].to_numpy(float), ktr)
                rtcols = [f"rt_{j}" for j in range(Btr.shape[1])]
                for j, rc in enumerate(rtcols):
                    tr[rc] = Btr[:, j]
                    va[rc] = Bva[:, j]
                specs = {
                    "M1_tradCV": base_cols, "M3_binMed": base_cols + ["bin_med_tr"],
                    "M3b_bin025": base_cols + ["bin_025"], "M4_tier3": base_cols + ["t3_pre", "t3_frail"],
                    "M5_contFI": base_cols + ["fi_010"], "M6_rcsFI": base_cols + rtcols,
                }
                for mn, cols in specs.items():
                    fit, used = fit_cox(tr, cols)
                    sc = va[used].to_numpy(float) @ fit.params
                    cc, tt, dd, tot = conc.concordance_delayed(va.age0, va.age_end, va.event, sc)
                    acc[mn][0] += cc
                    acc[mn][1] += tt
                    acc[mn][2] += dd
                    acc[mn][3] += tot

            cv = {m: (acc[m][0] + 0.5 * acc[m][1]) / acc[m][3] for m in mnames}
            lr_m5_m1 = float(2.0 * (f5.llf - f1.llf))
            lr_cont_m4 = float(2.0 * (ft4c.llf - f4.llf))
            lr_m4_cont = float(2.0 * (ft4c.llf - f5.llf))
            lr_rcs_m5 = float(2.0 * (f6.llf - f5.llf))
            b_fi = float(f5.params[-1])
            s_fi = float(f5.bse[-1])
            rows6.append(
                {
                    "cohort": coh, "outcome": out, "fi_type": fi_type, "n": len(d_cc), "events": int(d_cc.event.sum()),
                    "C_M1_tradCV": cv["M1_tradCV"], "C_M3_binMed": cv["M3_binMed"], "C_M3b_bin025": cv["M3b_bin025"],
                    "C_M4_tier3": cv["M4_tier3"], "C_M5_contFI": cv["M5_contFI"], "C_M6_rcsFI": cv["M6_rcsFI"],
                    "dC_M5_vs_M1": cv["M5_contFI"] - cv["M1_tradCV"],
                    "dC_M5_vs_M4": cv["M5_contFI"] - cv["M4_tier3"],
                    "LR_M5_vs_M1": lr_m5_m1, "p_M5_vs_M1": float(chi2.sf(max(0.0, lr_m5_m1), 1)),
                    "LR_cont_beyond_M4": lr_cont_m4, "p_cont_beyond_M4": float(chi2.sf(max(0.0, lr_cont_m4), 1)),
                    "LR_M4_beyond_cont": lr_m4_cont, "p_M4_beyond_cont": float(chi2.sf(max(0.0, lr_m4_cont), 2)),
                    "LR_M6_vs_M5": lr_rcs_m5, "p_M6_vs_M5": float(chi2.sf(max(0.0, lr_rcs_m5), len(u6) - len(u5))),
                    "M5_HR_per_010": float(np.exp(b_fi)), "M5_HR_lo": float(np.exp(b_fi - 1.96 * s_fi)), "M5_HR_hi": float(np.exp(b_fi + 1.96 * s_fi)),
                }
            )
        print(f"6-cohort done {coh:6s} {out:8s}", flush=True)

    pd.DataFrame(rows6).to_csv(OUT_DIR / "part3_6cohorts_incremental_over_tradCV.csv", index=False)


def run():
    run_linked()
    run_six_cohorts()


if __name__ == "__main__":
    run()

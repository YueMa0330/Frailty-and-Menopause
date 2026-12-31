"""Benchmark continuous FI against binary/multi-tier cut-offs across six cohorts.

Outputs under STUDY_OUTPUT/benchmark/:
- part1_cutoffs_full_metrics.csv
- part1_cutoffs_bootstrap_ci.csv
- part1_summary_wide.csv
- part1_within_tier_gradients.csv
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.model_selection import StratifiedKFold
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.tools.sm_exceptions import ConvergenceWarning

import concordance as conc
from settings import OUT

OUT_DIR = OUT / "benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fit_cox_multi(d, cols):
    X = d[cols].to_numpy(float)
    keep = [i for i in range(X.shape[1]) if np.std(X[:, i]) > 1e-12]
    mod = PHReg(
        d.age_end.to_numpy(float),
        X[:, keep],
        status=d.event.to_numpy(int),
        entry=np.nextafter(d.age0.to_numpy(float), np.inf),
        ties="efron",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = mod.fit(method="newton", maxiter=200, disp=False, tol=1e-10)
    return fit, [cols[i] for i in keep]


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
    if len(pos) >= 2:
        q_pos = np.quantile(pos, [0.50, 0.90])
        if q_pos[1] > q_pos[0] > 0:
            return np.array([0.0, q_pos[0], q_pos[1]])
    return np.array([0.0, np.median(x) + 1e-4, np.quantile(x, 0.95)])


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


def load_noncmd_fi():
    v4_cols = pd.read_csv(conc.PANEL, nrows=0).columns.tolist()
    all_def = [c for c in v4_cols if c.endswith("_def") and c != "n_def"]
    noncmd_def = [
        c
        for c in all_def
        if c not in {"hearte_def", "stroke_def", "diabe_def", "hibpe_def"}
    ]
    v4 = pd.read_csv(
        conc.PANEL,
        usecols=["cohort", "pid", "wave_std"] + noncmd_def,
        low_memory=False,
    )
    v4["pid"] = (
        v4.pid.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    )
    ch_m = v4.cohort.eq("CHARLS") & v4.pid.str.isnumeric()
    v4.loc[ch_m, "pid"] = v4.loc[ch_m, "pid"].str.zfill(12)
    v4["wave0"] = pd.to_numeric(v4["wave_std"], errors="coerce")
    v4["fi_noncmd"] = v4[noncmd_def].mean(axis=1)
    return v4[["cohort", "pid", "wave0", "fi_noncmd"]]


def run(n_boot=150):
    v4_noncmd = load_noncmd_fi()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=conc.SEED)

    full_rows = []
    wide_rows = []
    within_rows = []
    boot_rows = []
    specs = ["bin_med", "bin_021", "bin_025", "tier3", "tier4", "cont_fi", "rcs_fi"]
    boot_specs = ["bin_med", "bin_021", "bin_025", "tier3", "tier4", "cont_fi"]

    for coh, out, d in conc.analysis_sets():
        d = (
            d.reset_index()
            .assign(cohort=coh)
            .merge(v4_noncmd, on=["cohort", "pid", "wave0"], how="left")
        )
        n_tot = len(d)
        n_ev = int(d.event.sum())
        d["fi_010"] = d["fi"] / 0.10
        d["fi_noncmd_010"] = d["fi_noncmd"] / 0.10
        d["bin_021"] = (d["fi"] >= 0.21).astype(float)
        d["bin_025"] = (d["fi"] >= 0.25).astype(float)
        d["t3_pre"] = ((d["fi"] > 0.10) & (d["fi"] < 0.25)).astype(float)
        d["t3_frail"] = (d["fi"] >= 0.25).astype(float)
        d["t4_1"] = ((d["fi"] > 0.10) & (d["fi"] <= 0.21)).astype(float)
        d["t4_2"] = ((d["fi"] > 0.21) & (d["fi"] <= 0.30)).astype(float)
        d["t4_3"] = (d["fi"] > 0.30).astype(float)

        # Full-sample nested likelihood tests and AIC/BIC
        f_bmed, _ = fit_cox_multi(
            d.assign(bmed=(d.fi > d.fi.median()).astype(float)), ["bmed"]
        )
        f_b021, _ = fit_cox_multi(d, ["bin_021"])
        f_b025, _ = fit_cox_multi(d, ["bin_025"])
        f_t3, _ = fit_cox_multi(d, ["t3_pre", "t3_frail"])
        f_t4, _ = fit_cox_multi(d, ["t4_1", "t4_2", "t4_3"])
        f_cont, _ = fit_cox_multi(d, ["fi_010"])

        k_all = get_knots(d.fi.to_numpy(float))
        B_all = rcs_basis(d.fi.to_numpy(float), k_all)
        rcols = [f"r{j}" for j in range(B_all.shape[1])]
        d_rcs = d.copy()
        for j, rc in enumerate(rcols):
            d_rcs[rc] = B_all[:, j]
        f_rcs, _ = fit_cox_multi(d_rcs, rcols)

        f_t3_plus_cont, _ = fit_cox_multi(d, ["t3_pre", "t3_frail", "fi_010"])
        lr_cont_beyond_t3 = 2.0 * (f_t3_plus_cont.llf - f_t3.llf)
        p_cont_beyond_t3 = float(chi2.sf(max(0.0, lr_cont_beyond_t3), 1))
        b_cw = float(f_t3_plus_cont.params[-1])
        se_cw = float(f_t3_plus_cont.bse[-1])
        lr_t3_beyond_cont = 2.0 * (f_t3_plus_cont.llf - f_cont.llf)
        p_t3_beyond_cont = float(chi2.sf(max(0.0, lr_t3_beyond_cont), 2))

        # Within-tier continuous FI risk gradients
        for tname, mask in [
            ("Robust (<=0.10)", d.fi <= 0.10),
            ("Pre-frail (0.10-0.25)", (d.fi > 0.10) & (d.fi < 0.25)),
            ("Frail (>=0.25)", d.fi >= 0.25),
        ]:
            sub = d[mask].copy()
            n_s = len(sub)
            ev_s = int(sub.event.sum())
            if ev_s >= 10 and sub.fi.std() > 1e-6:
                fs, _ = fit_cox_multi(sub, ["fi_010"])
                b_s = float(fs.params[0])
                se_s = float(fs.bse[0])
                within_rows.append(
                    {
                        "cohort": coh,
                        "outcome": out,
                        "tier": tname,
                        "n": n_s,
                        "events": ev_s,
                        "fi_min": float(sub.fi.min()),
                        "fi_max": float(sub.fi.max()),
                        "fi_iqr": float(sub.fi.quantile(0.75) - sub.fi.quantile(0.25)),
                        "hr_per_0.10": float(np.exp(b_s)),
                        "ci_low": float(np.exp(b_s - 1.96 * se_s)),
                        "ci_high": float(np.exp(b_s + 1.96 * se_s)),
                        "p": float(2.0 * norm.sf(abs(b_s / se_s))),
                    }
                )

        # 5-fold cross-validation
        acc = {m: [0, 0, 0, 0] for m in specs}
        oof = {m: np.zeros(n_tot) for m in specs}
        for tr_idx, va_idx in skf.split(d, d.event):
            tr = d.iloc[tr_idx].copy()
            va = d.iloc[va_idx].copy()
            med = tr.fi.median()
            tr["bin_med"] = (tr.fi > med).astype(float)
            va["bin_med"] = (va.fi > med).astype(float)
            ktr = get_knots(tr.fi.to_numpy(float))
            Btr = rcs_basis(tr.fi.to_numpy(float), ktr)
            Bva = rcs_basis(va.fi.to_numpy(float), ktr)
            rtcols = [f"rt{j}" for j in range(Btr.shape[1])]
            for j, rc in enumerate(rtcols):
                tr[rc] = Btr[:, j]
                va[rc] = Bva[:, j]
            mdefs = {
                "bin_med": ["bin_med"],
                "bin_021": ["bin_021"],
                "bin_025": ["bin_025"],
                "tier3": ["t3_pre", "t3_frail"],
                "tier4": ["t4_1", "t4_2", "t4_3"],
                "cont_fi": ["fi_010"],
                "rcs_fi": rtcols,
            }
            for mn, cols in mdefs.items():
                fobj, used = fit_cox_multi(tr, cols)
                sc = va[used].to_numpy(float) @ fobj.params
                oof[mn][va_idx] = sc
                cc, tt, dd, tot = conc.concordance_delayed(
                    va.age0, va.age_end, va.event, sc
                )
                acc[mn][0] += cc
                acc[mn][1] += tt
                acc[mn][2] += dd
                acc[mn][3] += tot

        cvals = {m: (acc[m][0] + 0.5 * acc[m][1]) / acc[m][3] for m in specs}
        full_map = {
            "bin_med": (f_bmed, 1),
            "bin_021": (f_b021, 1),
            "bin_025": (f_b025, 1),
            "tier3": (f_t3, 2),
            "tier4": (f_t4, 3),
            "cont_fi": (f_cont, 1),
            "rcs_fi": (f_rcs, len(rcols)),
        }
        for mn in specs:
            fobj, df_m = full_map[mn]
            aic = -2.0 * fobj.llf + 2.0 * df_m
            bic = -2.0 * fobj.llf + np.log(n_ev) * df_m
            full_rows.append(
                {
                    "cohort": coh,
                    "outcome": out,
                    "n": n_tot,
                    "events": n_ev,
                    "pairs": acc[mn][3],
                    "spec": mn,
                    "df": df_m,
                    "c_index": cvals[mn],
                    "delta_c_cont_minus_spec": cvals["cont_fi"] - cvals[mn],
                    "llf": float(fobj.llf),
                    "AIC": float(aic),
                    "BIC": float(bic),
                    "delta_AIC_vs_cont": float(aic - (-2.0 * f_cont.llf + 2.0)),
                    "delta_BIC_vs_cont": float(
                        bic - (-2.0 * f_cont.llf + np.log(n_ev))
                    ),
                }
            )
        wide_rows.append(
            {
                "cohort": coh,
                "outcome": out,
                "n": n_tot,
                "events": n_ev,
                "c_bin_med": cvals["bin_med"],
                "c_bin_021": cvals["bin_021"],
                "c_bin_025": cvals["bin_025"],
                "c_tier3": cvals["tier3"],
                "c_tier4": cvals["tier4"],
                "c_cont": cvals["cont_fi"],
                "c_rcs": cvals["rcs_fi"],
                "dC_cont_vs_med": cvals["cont_fi"] - cvals["bin_med"],
                "dC_cont_vs_021": cvals["cont_fi"] - cvals["bin_021"],
                "dC_cont_vs_025": cvals["cont_fi"] - cvals["bin_025"],
                "dC_cont_vs_tier3": cvals["cont_fi"] - cvals["tier3"],
                "dC_cont_vs_tier4": cvals["cont_fi"] - cvals["tier4"],
                "LR_cont_beyond_tier3": lr_cont_beyond_t3,
                "p_cont_beyond_tier3": p_cont_beyond_t3,
                "within_tier_HR_per_010": float(np.exp(b_cw)),
                "within_tier_HR_lo": float(np.exp(b_cw - 1.96 * se_cw)),
                "within_tier_HR_hi": float(np.exp(b_cw + 1.96 * se_cw)),
                "LR_tier3_beyond_cont": lr_t3_beyond_cont,
                "p_tier3_beyond_cont": p_t3_beyond_cont,
                "dAIC_tier3_minus_cont": (-2 * f_t3.llf + 4) - (-2 * f_cont.llf + 2),
                "dBIC_tier3_minus_cont": (-2 * f_t3.llf + 2 * np.log(n_ev))
                - (-2 * f_cont.llf + np.log(n_ev)),
            }
        )

        # Stratified bootstrap on out-of-fold risk scores
        rng = np.random.default_rng(42)
        ev_idx = np.where(d.event.to_numpy(int) == 1)[0]
        ne_idx = np.where(d.event.to_numpy(int) == 0)[0]
        S = np.column_stack([oof[m] for m in boot_specs])
        en_a = d.age0.to_numpy(float)
        ex_a = d.age_end.to_numpy(float)
        ev_a = d.event.to_numpy(int)
        bmat = np.zeros((n_boot, len(boot_specs)))
        for bi in range(n_boot):
            idx = np.concatenate(
                [rng.choice(ev_idx, len(ev_idx), True), rng.choice(ne_idx, len(ne_idx), True)]
            )
            bmat[bi] = fast_multi_concordance(en_a[idx], ex_a[idx], ev_a[idx], S[idx])
        idx_cont = boot_specs.index("cont_fi")
        for j, m in enumerate(boot_specs):
            se_c = float(np.std(bmat[:, j], ddof=1))
            se_d = float(np.std(bmat[:, idx_cont] - bmat[:, j], ddof=1))
            dc = cvals["cont_fi"] - cvals[m]
            p_d = (
                float(2.0 * norm.sf(abs(dc / se_d)))
                if (m != "cont_fi" and se_d > 0)
                else np.nan
            )
            boot_rows.append(
                {
                    "cohort": coh,
                    "outcome": out,
                    "spec": m,
                    "c_index": cvals[m],
                    "c_se": se_c,
                    "c_lo": cvals[m] - 1.96 * se_c,
                    "c_hi": cvals[m] + 1.96 * se_c,
                    "dC_cont_minus_spec": dc,
                    "dC_se": se_d,
                    "dC_lo": dc - 1.96 * se_d,
                    "dC_hi": dc + 1.96 * se_d,
                    "dC_p": p_d,
                }
            )
        print(
            f"{coh:6s} {out:8s} | dC(cont-tier3)={cvals['cont_fi']-cvals['tier3']:+.4f} "
            f"| LR(cont|3-tier)={lr_cont_beyond_t3:.2f}",
            flush=True,
        )

    pd.DataFrame(full_rows).to_csv(OUT_DIR / "part1_cutoffs_full_metrics.csv", index=False)
    pd.DataFrame(wide_rows).to_csv(OUT_DIR / "part1_summary_wide.csv", index=False)
    pd.DataFrame(within_rows).to_csv(OUT_DIR / "part1_within_tier_gradients.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "part1_cutoffs_bootstrap_ci.csv", index=False)


if __name__ == "__main__":
    run()

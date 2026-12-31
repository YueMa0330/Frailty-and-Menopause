"""Build 24 display tables matching Submission_Ready_v3 from model estimates, benchmark and interaction aggregates."""

import json, csv
from paths import INPUT, OUTPUT, ARCHIVE


def load(f):
    base = ARCHIVE if f.startswith("reconciled/") else INPUT
    with (base / f).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def js(f):
    return json.loads((ARCHIVE / f).read_text(encoding="utf-8-sig"))


def n(x):
    return f"{int(float(x)):,}"


def val(x, d=2):
    return f"{float(x):.{d}f}".replace("-", "−")


def ci(r, k, l="ci_low", u="ci_high", d=2):
    return f"{val(r[k], d)} ({val(r[l], d)} to {val(r[u], d)})"


def p(x):
    return "<0.001" if float(x) < 0.001 else val(x, 3)


def key(r):
    return r["cohort"], r["pattern"]


def jo(r):
    return r["cohort"], r["outcome"], r.get("scenario")


def jhr(r):
    return ci(r, "HR", "CI_low", "CI_high")


def reri(r, d=3):
    return ci(r, "RERI_HR_scale", "RERI_CI_low", "RERI_CI_high", d)


def age(r):
    return [
        "<45" if r["group"].startswith("Early") else "≥45",
        "Higher" if "High" in r["group"] else "Lower",
    ]


def out(r):
    return "CVD" if r["outcome"] == "incident_CVD" else "Death"


def order(r):
    return (out(r), ["HRS", "ELSA", "CHARLS"].index(r["cohort"]))


def counts(r):
    return n(r["n"]) + "/" + n(r["events"])


T = {t["id"]: t for t in js("table_layout.json")}
for key_id in ["1", "S1"]:
    T[key_id]["rows"] = js("descriptive_" + key_id + ".json")

# Align all six-cohort models by cohort and outcome before formatting.
cohorts = ["HRS", "ELSA", "CHARLS", "SHARE", "KLoSA", "MHAS"]


def by_outcome(name):
    rows = load("fi/" + name + ".csv")
    indexed = {(r["cohort"], r["outcome"]): r for r in rows}
    assert len(indexed) == len(rows)
    return indexed


def ratio(r):
    return ci(r, "HR", "CI_low", "CI_high")


continuous = by_outcome("continuous_fi_attained_age")
binary = by_outcome("binary_median_reproduction")
observed = by_outcome("baseline_observed_sensitivity")
sensitivity = [
    by_outcome("continuous_fi_" + name)
    for name in ["stepwise_ses", "noncmd_sensitivity", "landmark_sensitivity"]
]
auc = by_outcome("S3b")
concordance = by_outcome("S3b_cindex")
clusters = {row["cohort"]: row for row in load("diagnostics/S3a.csv")}
for c in cohorts:
    r = clusters[c]
    T["S4a"]["rows"].append(
        [
            c,
            n(r["n"]),
            n(r["high_n"]) + " (" + val(r["high_pct"], 1) + ")",
            val(r["silhouette"], 3),
            val(r["bootstrap_ari"], 3) + " (" + val(r["bootstrap_ari_sd"], 3) + ")",
            r["gbtm_k"],
            val(r["gbtm_ari"], 3),
            val(r["dip"], 4),
            p(r["dip_pvalue"]),
        ]
    )
    for outcome, label in [
        ("cvd", "CVD"),
        ("stroke", "Stroke"),
        ("diabetes", "Diabetes"),
    ]:
        k = c, outcome
        r, b, z = continuous[k], binary[k], observed[k]
        assert (
            r["n"] == b["n_risk"] == z["original_n"]
            and r["events"] == b["events"] == z["original_events"]
        )
        T["S2"]["rows"].append([c, label, n(r["n"]), n(r["events"]), ratio(r), ratio(b)])
        row = [c, label]
        for fit in sensitivity:
            row.extend([counts(fit[k]), ratio(fit[k])])
        T["S3a"]["rows"].append(row)
        T["S3b"]["rows"].append(
            [
                c,
                label,
                n(z["original_n"]),
                n(z["baseline_any_missing"]),
                n(z["n"]),
                n(z["events"]),
                ratio(z),
            ]
        )
        if outcome != "stroke":
            a, h = auc[k], concordance[k]
            assert (
                a["n"] == h["n"] == r["n"] and a["events"] == h["events"] == r["events"]
            )
            T["S4b"]["rows"].append(
                [
                    c,
                    label,
                    n(a["n"]),
                    n(a["events"]),
                    *[
                        val(t[f], 4)
                        for t, fields in [
                            (a, ["auc_continuous", "auc_median", "delta"]),
                            (h, ["c_continuous", "c_median", "delta"]),
                        ]
                        for f in fields
                    ],
                ]
            )
co = ["HRS", "ELSA", "CHARLS"]
flow = load("link/flow.csv")
gee = {
    r["cohort"]: r
    for r in load("trajectory/trajectory_gee_counts.csv")
    if r["sample"] == "all"
}
for k, r in enumerate(flow):
    c = r["cohort"]
    assert co[k] == c
    for i, value in enumerate(
        [
            n(r["broad"]),
            val(r["mean"]) + " (" + val(r["sd"]) + ")",
            n(r["early"])
            + " ("
            + val(100 * int(r["early"]) / int(r["broad"]), 1)
            + ")",
        ]
    ):
        T["1"]["rows"][17 + i][k + 1] = value
    row = T["S1"]["rows"][k]
    row[6:] = [n(r[z]) for z in ("linked", "prior", "missedu", "miss_smoke")] + [
        n(gee[c]["n_women"])
    ]
T["2"]["rows"] = []
for term, desc, scale in [
    ("meno_c", "FI difference at age 60", -10),
    ("age_x_meno", "Change in difference per decade of age", -100),
]:
    for r in load("trajectory/trajectory_gee_coefficients.csv"):
        if r["sample"] != "all" or r["term"] != term:
            continue
        b, l, h = [
            val(scale * float(r[k]), 4) for k in ("estimate", "ci_high", "ci_low")
        ]
        T["2"]["rows"].append(
            [r["cohort"], desc, n(r["n_women"]), f"{b} ({l} to {h})", p(r["p_value"])]
        )
for r in load("link/membership.csv"):
    T["2"]["rows"].append(
        [
            r["cohort"],
            "OR for mixture group " + r["group"] + " vs 1",
            n(r["cc_n"]),
            ci(r, "cc_OR", "cc_lo", "cc_hi"),
            p(r["cc_p"]),
        ]
    )
T["S8"]["rows"] = []
for r in sorted(load("rmst/joint_hr.csv"), key=order):
    ref = r["group"] == "Normal+LowFI"
    T["S8"]["rows"].append(
        [
            r["cohort"],
            out(r),
            *age(r),
            n(r["n"]),
            n(r["events"]),
            "1.00 (ref.)" if ref else jhr(r),
            "—" if ref else p(r["P_vs_reference"]),
        ]
    )
T["S9"]["rows"] = [
    [
        r["cohort"],
        out(r),
        n(r["n"]),
        n(r["events"]),
        reri(r),
        ci(r, "AP_RERI_over_HR11", "AP_CI_low", "AP_CI_high", 3),
        p(r["multiplicative_interaction_P"]),
    ]
    for r in sorted(load("rmst/interaction.csv"), key=order)
]
T["3"]["rows"] = []
for r in load("rmst/rmst.csv"):
    short = (
        "Reference"
        if r["group"] == "Normal+LowFI"
        else ci(r, "YLL_vs_NormalLowFI_years", "YLL_CI_low", "YLL_CI_high")
    )
    T["3"]["rows"].append(
        [
            r["cohort"],
            *age(r),
            n(r["n"]),
            n(r["deaths"]),
            ci(r, "RMST_years", "RMST_CI_low", "RMST_CI_high"),
            short,
        ]
    )


def adj(i, source, sens, term):
    d = {key(r): r for r in load("pattern/" + sens + ".csv")}
    rows = []
    for r in load("pattern/" + source + ".csv"):
        a = d[key(r)]
        assert (
            abs(float(r[term]) - float(a["adj_estimate"])) < 1e-10
            and r["n"] == a["cc_n"]
        )
        x = (
            [n(r["n"]), n(r["n_ref"])]
            if i == "S11"
            else [
                n(r["n"]) + "/" + n(r["deaths"]),
                n(r["n_ref"]) + "/" + n(r["deaths_ref"]),
            ]
        )
        rows.append(
            [
                *key(r),
                *x,
                ci(a, "cc_estimate", "cc_ci_low", "cc_ci_high"),
                ci(r, term),
                p(r["p_value"]),
            ]
        )
    T[i]["rows"] = rows


adj("S11", "table6a", "table6a_sensitivity", "OR")
T["S13"]["rows"] = []
for r in load("psurv/table6b.csv"):
    x = [
        r["cohort"],
        r["pattern"].replace("NoCMD", "No CMD"),
        n(r["n"]),
        n(r["deaths"]),
    ]
    for k in ["rmst85", "yll85", "rmst100", "yll100"]:
        x.append(
            "Reference"
            if k.startswith("yll") and r["pattern"] == "NoCMD"
            else ci(r, k, k + "_lo", k + "_hi")
        )
    T["S13"]["rows"].append(x)

# New Supplementary Table S6: continuous FI vs fixed binary and multi-tier cut-offs across six cohorts
def fmt_p_s4(x):
    v = float(x)
    if v < 1e-4:
        s = f"{v:.1e}"
        mant, exp = s.split("e")
        return f"{mant} × 10{int(exp)}"
    if v < 0.001:
        return "<0.001"
    return f"{v:.3f}"

p1_wide = {
    (r["cohort"], r["outcome"]): r
    for r in load("benchmark/part1_summary_wide.csv")
}
p1_boot = {
    (r["cohort"], r["outcome"], r["spec"]): r
    for r in load("benchmark/part1_cutoffs_bootstrap_ci.csv")
}
p1_wt = {
    (r["cohort"], r["outcome"], r["tier"]): r
    for r in load("benchmark/part1_within_tier_gradients.csv")
}
T["S5"]["rows"] = []
for outcome, olabel in [("cvd", "CVD"), ("diabetes", "Diabetes")]:
    for c in cohorts:
        w = p1_wide[(c, outcome)]
        bt3 = p1_boot[(c, outcome, "tier3")]
        wr = p1_wt[(c, outcome, "Robust (<=0.10)")]
        T["S5"]["rows"].append(
            [
                c,
                olabel,
                n(w["n"]),
                n(w["events"]),
                val(w["c_bin_025"], 4),
                val(w["c_bin_021"], 4),
                val(w["c_bin_med"], 4),
                val(w["c_tier3"], 4),
                val(w["c_tier4"], 4),
                val(w["c_cont"], 4),
                f"+{float(w['dC_cont_vs_tier3']):.4f} ({fmt_p_s4(bt3['dC_p'])})",
                f"{float(w['LR_cont_beyond_tier3']):.2f} ({fmt_p_s4(w['p_cont_beyond_tier3'])})",
                f"{float(wr['hr_per_0.10']):.2f} ({float(wr['ci_low']):.2f}–{float(wr['ci_high']):.2f})",
            ]
        )

# New Supplementary Table S6: incremental value beyond traditional CV risk factors
p2_rows = load("benchmark/part2_nested_models_complete.csv")
p2_idx = {
    (r["cohort"], r["outcome"], r["model"]): r
    for r in p2_rows
    if r["scale"] == "age" and r["fi_type"] == "total_FI"
}
p3_idx = {
    (r["cohort"], r["outcome"]): r
    for r in load("benchmark/part3_6cohorts_incremental_over_tradCV.csv")
    if r["fi_type"] == "nonCMD_FI"
}
T["S6"]["rows"] = []
for c, out_k, olabel in [
    ("HRS", "CVD", "CVD"),
    ("HRS", "MORT", "Mortality"),
    ("ELSA", "CVD", "CVD"),
    ("CHARLS", "CVD", "CVD"),
    ("CHARLS", "MORT", "Mortality"),
]:
    m1 = p2_idx[(c, out_k, "M1_tradCV")]
    m2 = p2_idx[(c, out_k, "M2_plusMeno")]
    m3b = p2_idx[(c, out_k, "M3b_bin025")]
    m3 = p2_idx[(c, out_k, "M3_binMed")]
    m4 = p2_idx[(c, out_k, "M4_tier3")]
    m5 = p2_idx[(c, out_k, "M5_contFI")]
    m6 = p2_idx[(c, out_k, "M6_rcsFI")]
    T["S6"]["rows"].append(
        [
            f"Linked: {c}",
            f"{olabel} ({n(m1['n'])} / {n(m1['events'])})",
            val(m1["c_index"], 4),
            val(m2["c_index"], 4),
            val(m3b["c_index"], 4),
            val(m3["c_index"], 4),
            val(m4["c_index"], 4),
            val(m5["c_index"], 4),
            val(m6["c_index"], 4),
            f"{float(m5['M5_HR_per_010']):.2f} ({float(m5['M5_HR_lo']):.2f}–{float(m5['M5_HR_hi']):.2f})",
            f"{float(m5['LR_vs_ref']):.2f} ({fmt_p_s4(m5['LR_p'])})",
            f"{float(m5['LR_cont_beyond_M4']):.2f} ({fmt_p_s4(m5['p_cont_beyond_M4'])})",
        ]
    )
for out_k, olabel in [("cvd", "CVD"), ("diabetes", "Diabetes")]:
    for c in cohorts:
        r = p3_idx[(c, out_k)]
        T["S6"]["rows"].append(
            [
                f"6-cohort: {c}",
                f"{olabel} ({n(r['n'])} / {n(r['events'])})",
                val(r["C_M1_tradCV"], 4),
                "—",
                val(r["C_M3b_bin025"], 4),
                val(r["C_M3_binMed"], 4),
                val(r["C_M4_tier3"], 4),
                val(r["C_M5_contFI"], 4),
                val(r["C_M6_rcsFI"], 4),
                f"{float(r['M5_HR_per_010']):.2f} ({float(r['M5_HR_lo']):.2f}–{float(r['M5_HR_hi']):.2f})",
                f"{float(r['LR_M5_vs_M1']):.2f} ({fmt_p_s4(r['p_M5_vs_M1'])})",
                f"{float(r['LR_cont_beyond_M4']):.2f} ({fmt_p_s4(r['p_cont_beyond_M4'])})",
            ]
        )

T["S7"]["rows"] = []
for r in load("diagnostics/S4.csv"):
    T["S7"]["rows"].append(
        [
            r["cohort"],
            {"cvd": "CVD", "stroke": "Stroke", "diabetes": "Diabetes"}[r["outcome"]],
            "Interview" if r["scheme"][0] == "A" else "Extended",
            counts(r) + "/" + n(r["competing_deaths"]),
            val(100 * float(r["cif_low_9y"]), 1),
            val(100 * float(r["cif_high_9y"]), 1),
            ci(r, "cox_hr", "cox_ci_low", "cox_ci_high"),
            ci(r, "fg_shr", "fg_ci_low", "fg_ci_high"),
        ]
    )
adj("S12", "pattern_hr", "tableS5_timing", "hr")
cat = load("cvd/categorical.csv")


def catrows(scenario, full=False):
    d = {}
    for r in cat:
        if r["scenario"] != scenario or (full and r["sample"] != "all"):
            continue
        k = (
            r["cohort"],
            {"cvd": "CVD", "stroke": "Stroke", "diabetes": "Diabetes"}[r["outcome"]],
            "Full sample" if r["sample"] == "all" else "Restricted",
        )
        d.setdefault(k, [*k, n(r["n_women"]), n(r["n_events"]), "", ""])[
            5 + int(r["contrast"] == "late_>=55")
        ] = ci(r, "hr")
    assert all(all(z) for z in d.values())
    return list(d.values())


T["S14"]["rows"] = catrows("first_report")
T["S15"]["rows"] = []
di = {jo(r): r for r in load("rmst/sensitivity_hr.csv") if r["group"] == "Early+HighFI"}
names = dict(
    wealth="Wealth rank",
    wealth_complete="Observed wealth",
    missing_smoking_as_0="Assume never",
    missing_smoking_as_1="Assume ever",
    complete_baseline_CVD="Complete CVD",
)
for r in sorted(load("rmst/sensitivity_interaction.csv"), key=order):
    if r["scenario"] not in names or (
        r["scenario"] == "complete_baseline_CVD" and r["cohort"] != "CHARLS"
    ):
        continue
    T["S15"]["rows"].append(
        [
            r["cohort"],
            out(r),
            names[r["scenario"]],
            counts(r),
            jhr(di[jo(r)]),
            reri(r, 2),
            p(r["multiplicative_interaction_P"]),
        ]
    )
    if r["scenario"] == "wealth":
        assert float(r["RERI_CI_low"]) < 0 < float(r["RERI_CI_high"])
for row, k, dig in zip(
    T["S16"]["rows"],
    [
        "a_FI_per_10y_earlier",
        "b_logHR_per_FI_unit",
        "ab_logHR",
        "HR_earlier_without_FI",
        "HR_earlier_with_FI",
        "HR_per_010_FI",
    ],
    [4, 3, 4, 2, 2, 2],
    strict=True,
):
    row[1:] = [
        ci(r, k, k + "_CI_low", k + "_CI_high", dig)
        for r in load("rmst/exploratory_path.csv")
    ]
rows = []
for c in ["HRS", "CHARLS"]:
    for name, src in [
        ("First, age-specific", "rmst/rmst"),
        ("First, fixed", "rmst/rmst_report_fixed"),
        ("First, no birth year", "rmst/rmst_report_reduced"),
        ("First, KM", "rmst/km_report"),
        ("Reconciled, age-specific", "reconciled/rmst/rmst"),
        ("Reconciled, fixed", "reconciled/rmst/rmst_report_fixed"),
        ("Reconciled, months", "reconciled/estimates"),
    ]:
        if c == "CHARLS" and "months" in name:
            continue
        rr = [
            r
            for r in load(src + ".csv")
            if r.get("cohort", "HRS") == c
            and r.get("scenario", "report_month") == "report_month"
            and r.get("birth_adjustment", "True") == "True"
        ]
        assert len(rr) == 4
        if "months" in name:
            x = [
                counts(rr[0]),
                val(rr[0]["RMST"]),
                *[val(r["difference"]) for r in rr[1:]],
            ]
        else:
            x = [
                n(sum(int(r["n"]) for r in rr))
                + "/"
                + n(sum(int(r["deaths"]) for r in rr))
            ]
            for j, r in enumerate(rr):
                k, stem = (
                    ("YLL_vs_NormalLowFI_years", "YLL") if j else ("RMST_years", "RMST")
                )
                x.append(
                    ci(r, k, stem + "_CI_low", stem + "_CI_high")
                    if r["RMST_CI_low"]
                    else val(r[k])
                )
        rows.append([c, name, *x])
T["S17"]["rows"] = rows
rows = []
for c in co:
    for model, src, sce in [
        ("First", "rmst/", None),
        ("Reconciled", "reconciled/cvd/", "post_report"),
        ("Age check", "rmst/sensitivity_", "age_check"),
        ("Report check", "rmst/sensitivity_", "report_age_check"),
    ]:
        if model == "Report check" and c != "HRS":
            continue

        def choose(file):
            return [
                r
                for r in load(
                    (src + file + ".csv").replace(
                        "sensitivity_joint_hr", "sensitivity_hr"
                    )
                )
                if r["cohort"] == c
                and r["outcome"] == "incident_CVD"
                and r.get("scenario") == sce
            ]

        h = choose("joint_hr")
        (x,) = choose("interaction")
        assert len(h) == 4
        rows.append(
            [
                c,
                model,
                counts(x),
                *[jhr(r) for r in h[1:]],
                p(x["multiplicative_interaction_P"]),
            ]
        )
T["S18"]["rows"] = rows
rows = []
for c in ["HRS", "CHARLS"]:
    for lab, folder in [("First", ""), ("Reconciled", "reconciled/")]:

        def find(src, pattern):
            return next(
                r for r in load(folder + src + ".csv") if key(r) == (c, pattern)
            )

        pattern = "CVD+HTN+DM"
        o = find("pattern/table6a", pattern)
        h = find("pattern/pattern_hr", pattern)
        ref = find("psurv/table6b", "NoCMD")
        z = find("psurv/table6b", pattern)
        for title, u, count, estimate in [
            ("Prevalence OR", o, n(o["n"]) + "/" + n(o["n_ref"]), ci(o, "OR")),
            ("Mortality HR", h, n(h["n"]) + "/" + n(h["n_ref"]), ci(h, "hr")),
            (
                "RMST, no CMD",
                ref,
                n(ref["n"]),
                ci(ref, "rmst85", "rmst85_lo", "rmst85_hi"),
            ),
            (
                "RMST, all three",
                z,
                n(z["n"]),
                ci(z, "rmst85", "rmst85_lo", "rmst85_hi"),
            ),
            (
                "Shortfall to 85",
                z,
                n(z["n"]) + "/" + n(ref["n"]),
                ci(z, "yll85", "yll85_lo", "yll85_hi"),
            ),
            (
                "Shortfall to 100",
                z,
                n(z["n"]) + "/" + n(ref["n"]),
                ci(z, "yll100", "yll100_lo", "yll100_hi"),
            ),
        ]:
            rows.append([c, lab, title, count, estimate])
rows = [
    left[:1] + left[2:] + right[3:]
    for i in [0, 12]
    for left, right in zip(rows[i : i + 6], rows[i + 6 : i + 12])
]
T["S19"]["rows"] = rows

# New Supplementary Table S10: continuous FI x age at menopause interaction analyses
sup_map_s19 = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
def fmt_p_s19(x):
    if x == "" or x is None:
        return "—"
    v = float(x)
    if v < 1e-4:
        s = f"{v:.1e}"
        mant, exp = s.split("e")
        return f"{mant}×10{str(int(exp)).translate(sup_map_s19)}"
    if v < 0.001:
        return f"{v:.4f}"
    return f"{v:.3f}"

model_lbl_s19 = {
    "cont_FI_x_cont_meno": "Continuous FI × continuous menopause age",
    "cont_FI_x_early_binary": "Continuous FI × early menopause (<45 vs 45–60 y)",
    "rcs3_FI_x_cont_meno": "Nonlinear RCS FI × continuous menopause age",
    "cont_FI_x_cont_meno_wealth": "Wealth-adjusted: cont. FI × cont. age",
}
term_lbl_s19 = {
    "FI_per_0.10_at_meno50": "FI per +0.10 (at menopause age 50 y)",
    "Meno_10y_earlier_at_FI0.15": "Menopause 10 y earlier (at FI = 0.15)",
    "Interaction_FI0.10_x_Meno10y_earlier": "Interaction (FI +0.10 × 10 y earlier)",
    "RERI_per_0.10_FI_and_10y_earlier": "RERI (+0.10 FI and 10 y earlier)",
    "FI_per_0.10_in_normal_meno": "FI per +0.10 in normal menopause (45–60 y)",
    "FI_per_0.10_in_early_meno": "FI per +0.10 in early menopause (35–44 y)",
    "Interaction_FI0.10_x_early": "Interaction (FI +0.10 × early <45 y)",
    "LRT_df2_nonlinear_interaction": "RCS(FI, 3 knots) × continuous age (2-df LRT)",
}
out_lbl_s19 = {"incident_CVD": "Incident CVD", "all_cause_mortality": "All-cause mortality"}

T["S10"]["rows"] = []
T["S10"]["rows"].append(["Part A. Interaction tests on exact Supplementary Table S8 analytic samples", "", "", "", "", "", "", ""])
for r in load("interaction/continuous_interaction.csv"):
    tkey = r["term"]
    if tkey == "LRT_df2_nonlinear_interaction":
        est = f"χ² = {float(r['beta']):.2f} (2 df)"
    elif tkey == "RERI_per_0.10_FI_and_10y_earlier":
        est = f"{float(r['HR']):+.3f} ({float(r['CI_low']):+.3f} to {float(r['CI_high']):+.3f})"
    else:
        est = f"{float(r['HR']):.3f} ({float(r['CI_low']):.3f}–{float(r['CI_high']):.3f})"
    T["S10"]["rows"].append([
        r["cohort"],
        out_lbl_s19.get(r["outcome"], r["outcome"]),
        model_lbl_s19.get(r["model"], r["model"]),
        term_lbl_s19.get(tkey, tkey),
        n(r["n"]),
        n(r["events"]),
        est,
        fmt_p_s19(r["P"]),
    ])

counts_s19 = {
    (r["cohort"], r["outcome"]): (r["n"], r["events"])
    for r in load("interaction/continuous_interaction.csv")
}
T["S10"]["rows"].append(["Part B. Model-predicted HR per +0.10 FI at representative menopause ages (from Part A continuous model)", "", "", "", "", "", "", ""])
for r in load("interaction/fi_hr_by_menopause_age.csv"):
    age_val = int(float(r["menopause_age"]))
    cn, cev = counts_s19[(r["cohort"], r["outcome"])]
    T["S10"]["rows"].append([
        r["cohort"],
        out_lbl_s19.get(r["outcome"], r["outcome"]),
        "Continuous FI × continuous menopause age",
        f"Evaluated at menopause age {age_val} y",
        n(cn),
        n(cev),
        f"{float(r['HR_per_010_FI']):.3f} ({float(r['CI_low']):.3f}–{float(r['CI_high']):.3f})",
        "—",
    ])

T["S10"]["rows"].append(["Part C. Menopause-stratum Cox models with separate baseline hazards (sensitivity check)", "", "", "", "", "", "", ""])
for r in load("interaction/stratified_fi_hr.csv"):
    lbl = "Early (35-44): FI per +0.10" if "Early" in r["stratum"] or "35" in r["stratum"] else "Normal (45-60): FI per +0.10"
    T["S10"]["rows"].append([
        r["cohort"],
        out_lbl_s19.get(r["outcome"], r["outcome"]),
        "Separate baseline hazard by stratum",
        lbl,
        n(r["n"]),
        n(r["events"]),
        f"{float(r['HR_per_0.10_FI']):.3f} ({float(r['CI_low']):.3f}–{float(r['CI_high']):.3f})",
        fmt_p_s19(r["P"]),
    ])

folder = OUTPUT / "tables"
folder.mkdir(parents=True, exist_ok=True)
for t in T.values():
    assert t["rows"] and all(len(x) == len(t["header"]) for x in t["rows"])
    with (folder / ("Table_" + t["id"] + ".csv")).open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        csv.writer(stream).writerows([t["header"]] + t["rows"])
(folder / "captions.md").write_text(
    "\n\n".join(
        "## Table " + t["id"] + ". " + t["title"] + "\n\n" + t["note"]
        for t in T.values()
    )
    + "\n",
    encoding="utf-8",
)

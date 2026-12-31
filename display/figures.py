"""Rebuild the quantitative figures with Python. Run with one or more figure stems, or none for all.
Figure 1 compares six cohorts' linear FI associations and CVD splines. Figure 3 contrasts
joint exposures. Figure 4 separates disease-pattern odds from subsequent mortality.
S1–S3 assess FI distributions and trajectory stability. S4 reports competing-risk incidence.
S7 shows observed cumulative mortality only while the risk sets remain informative.
Fixed 6.5-inch width, editable SVG and PDF, and 600 dpi PNG. Cropping is disabled.
"""

import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, NullFormatter
import pymupdf

from paths import ART as OUT, INPUT as V

FI = V / "fi"
R = V / "profiles"
W = 6.5
from style import COL, MARK, INK, NEUTRAL, GRID, DASH, DOT, shade

OLD = V
ORDER = list(COL)
PAT = ["CVD", "HTN", "DM", "CVD+HTN", "CVD+DM", "HTN+DM", "CVD+HTN+DM"]
LETTERS = "ABCDEFGHI"
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.3,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
        "legend.frameon": False,
        "legend.fontsize": 7,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.labelpad": 3,
        "figure.dpi": 144,
        "savefig.bbox": None,
        "svg.hashsalt": "FI-study",
    }
)


def save(fig, name):
    for fmt in ["svg", "pdf", "png"]:
        fig.savefig(OUT / f"{name}.{fmt}", dpi=600, facecolor="white")
    plt.close(fig)
    svg = ET.parse(OUT / f"{name}.svg")
    assert len(svg.findall(".//{*}text")) > 8 and not svg.findall(".//{*}image")
    with pymupdf.open(OUT / f"{name}.pdf") as pdf:
        page = pdf[0]
        words = page.get_text("words")
        assert len(pdf) == 1 and len(words) > 8 and not page.get_images()
        assert all(font[2] != "Type3" for font in page.get_fonts())
        print(
            name,
            "text words",
            len(words),
            "width/height",
            page.rect.width,
            page.rect.height,
        )
        assert abs(page.rect.width - 72 * W) < 0.01
        for w in words:
            assert (
                w[0] >= 0
                and w[1] >= 0
                and w[2] <= page.rect.width
                and w[3] <= page.rect.height
            ), (name, w)


def titled(ax, letter, title, offset=0.0, pad=7):
    ax.set_title(f"{letter}    {title}", loc="left", x=offset, pad=pad)


def cohort_key(cohorts, lines=False):
    return [
        Line2D(
            [],
            [],
            ls="-" if lines else "none",
            lw=1,
            color=COL[c],
            marker=MARK[c],
            ms=4,
            label=c,
        )
        for c in cohorts
    ]


def rule(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.45)
    (ax.axvline if axis == "x" else ax.axhline)(
        1, color=NEUTRAL, lw=0.8, ls=DASH, zorder=1
    )


def ratio(ax, axis, limits, ticks, decimals=None):
    dim = ax.xaxis if axis == "x" else ax.yaxis
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}lim")(*limits)
    keep = [val for val in ticks if limits[0] < val < limits[1]]
    labels = [f"{v:.{decimals}f}" if decimals is not None else f"{v:g}" for v in keep]
    getattr(ax, f"set_{axis}ticks")(keep, labels)
    dim.set_minor_locator(NullLocator())
    dim.set_minor_formatter(NullFormatter())
    rule(ax, axis)


def ci(v, lo, hi):
    assert np.isfinite([lo, v, hi]).all() and 0 < lo <= v <= hi
    return [[v - lo], [hi - v]]


def label_ci(v, lo, hi):
    return f"{v:.2f} ({lo:.2f} to {hi:.2f})"


def forest_point(ax, c, y, v, lo, hi):
    ax.errorbar(
        v,
        y,
        xerr=ci(v, lo, hi),
        fmt=MARK[c],
        ms=3.5,
        color=COL[c],
        lw=1.0,
        capsize=2,
        mew=0.8,
        zorder=4,
    )
    ax.text(
        1.035,
        y,
        label_ci(v, lo, hi),
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=7.0,
    )


def f1():
    cont = pd.read_csv(FI / "continuous_fi_attained_age.csv").set_index(
        ["cohort", "outcome"], verify_integrity=True
    )
    rcs = pd.read_csv(FI / "cvd_fi_rcs_curve.csv")
    assert (
        len(cont) == 18
        and rcs.linear_term_included.all()
        and rcs.reference_FI.eq(0.1).all()
    )
    assert 0.90 < cont.CI_low.min() and cont.CI_high.max() < 1.57
    fig = plt.figure(figsize=(W, 8.05))
    ax = fig.add_axes([0.248, 0.557, 0.518, 0.37])
    fig.text(
        0.016,
        0.976,
        "A    Baseline frailty and first recorded cardiometabolic outcomes",
        weight="bold",
        fontsize=9.5,
        va="top",
    )
    tr = ax.get_yaxis_transform()
    pos = []
    for i, c in enumerate(ORDER):
        top = (5 - i) * 3.48 + 2
        ax.text(-0.425, top - 1, c, transform=tr, weight="bold", va="center")
        for j, (out, label) in enumerate(
            [("cvd", "CVD"), ("stroke", "Stroke"), ("diabetes", "Diabetes")]
        ):
            y = top - j
            pos.append(y)
            r = cont.loc[c, out]
            ax.text(-0.218, y, label, transform=tr, va="center", fontsize=7)
            forest_point(ax, c, y, r.HR, r.CI_low, r.CI_high)
        if i != 5:
            ax.plot(
                [-0.425, 1.36],
                [top - 2.72] * 2,
                transform=tr,
                lw=0.48,
                color=GRID,
                clip_on=False,
            )
    for x, txt in [(-0.425, "Cohort"), (-0.218, "Outcome"), (1.035, "HR (95% CI)")]:
        ax.text(
            x,
            20.38,
            txt,
            transform=tr,
            ha="left",
            va="center",
            weight="bold",
            fontsize=7.2,
        )
    ax.set(
        ylim=(-0.72, 20.05),
        yticks=[],
        xlabel="Hazard ratio per 0.10 higher baseline FI",
    )
    ax.spines["left"].set_visible(False)
    ratio(ax, "x", (0.885, 1.57), [0.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5], 1)
    fig.text(
        0.016,
        0.48,
        "B    Baseline frailty and first recorded cardiovascular disease",
        weight="bold",
        fontsize=9.5,
        va="top",
    )
    gs = fig.add_gridspec(
        2,
        3,
        left=0.083,
        right=0.976,
        top=0.409,
        bottom=0.073,
        wspace=0.305,
        hspace=0.62,
    )
    for k, c in enumerate(ORDER):
        a = fig.add_subplot(gs[k // 3, k % 3])
        d = rcs[rcs.cohort == c].sort_values("FI")
        r = cont.loc[c, "cvd"]
        assert d.n.eq(r.n).all() and d.events.eq(r.events).all()
        assert (
            d.FI.between(0, 1).all()
            and d.CI_low.min() > 0.345
            and d.CI_high.max() < 6.5
        )
        a.fill_between(d.FI, d.CI_low, d.CI_high, color=COL[c], alpha=0.18, lw=0)
        a.plot(d.FI, d.HR_vs_ref, color=COL[c], lw=1.25)
        a.axvline(0.1, color=NEUTRAL, lw=0.7, ls=":")
        ratio(a, "y", (0.345, 6.5), [0.4, 0.6, 1, 2, 4, 6])
        a.set_xlim(0, 1)
        a.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
        a.text(
            0,
            1.20,
            c,
            transform=a.transAxes,
            fontweight="bold",
            color=COL[c],
            fontsize=8.1,
            va="bottom",
        )
        a.text(
            0,
            1.045,
            f"n = {int(r.n):,}    Events = {int(r.events):,}",
            transform=a.transAxes,
            fontsize=6.5,
            va="bottom",
        )
        if k % 3 == 0:
            a.set_ylabel("HR vs FI = 0.10")
        if k >= 3:
            a.set_xlabel("Baseline FI")
    save(fig, "Fig1")


def f3():
    d = pd.read_csv(V / "rmst/joint_hr.csv")
    groups = ["Early+LowFI", "Normal+HighFI", "Early+HighFI"]
    labels = [
        "35–44 years + lower FI",
        "45–60 years + higher FI",
        "35–44 years + higher FI",
    ]
    q = d[d.group.isin(groups)]
    limit = (min(0.78, q.CI_low.min() / 1.10), max(2.1, q.CI_high.max() * 1.10))
    assert len(q) == 15 and not q.duplicated(["outcome", "group", "cohort"]).any()
    fig = plt.figure(figsize=(W, 5.2))
    fig.text(
        0.022,
        0.985,
        "Reference group   Menopause at 45–60 years and lower FI",
        fontsize=7.8,
        va="top",
    )
    for i, (out, ttl, cc, rect) in enumerate(
        [
            (
                "all_cause_mortality",
                "All-cause mortality",
                ["HRS", "CHARLS"],
                [0.368, 0.621, 0.397, 0.275],
            ),
            (
                "incident_CVD",
                "First recorded cardiovascular disease",
                ORDER[:3],
                [0.368, 0.101, 0.397, 0.372],
            ),
        ]
    ):
        ax = fig.add_axes(rect)
        tr = ax.get_yaxis_transform()
        z = q[q.outcome == out].set_index(["group", "cohort"], verify_integrity=True)
        fig.text(
            0.022,
            rect[1] + rect[3] + 0.029,
            f"{LETTERS[i]}    {ttl}",
            fontsize=9.1,
            weight="bold",
        )
        ax.text(
            1.035,
            1.075,
            "HR (95% CI)",
            transform=ax.transAxes,
            weight="bold",
            fontsize=7.2,
        )
        n = len(cc)
        for j, (g, label) in enumerate(zip(groups, labels)):
            y0 = (2 - j) * (n + 0.65) + n - 1
            ax.text(
                -0.819, y0 - 0.5 * (n - 1), label, transform=tr, va="center", fontsize=7
            )
            for k, c in enumerate(cc):
                r = z.loc[g, c]
                ax.text(-0.27, y0 - k, c, transform=tr, va="center", fontsize=6.8)
                forest_point(ax, c, y0 - k, r.HR, r.CI_low, r.CI_high)
            if j != 2:
                ax.plot(
                    [-0.819, 1.44],
                    [y0 - n + 0.18] * 2,
                    lw=0.5,
                    color=GRID,
                    transform=tr,
                    clip_on=False,
                )
        ax.set(yticks=[], ylim=(-0.72, 3 * n + 1.02), xlabel="Hazard ratio")
        ax.spines["left"].set_visible(False)
        ratio(
            ax,
            "x",
            limit,
            [
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.8,
                1,
                1.5,
                2,
                2.5,
                3,
                4,
                6,
                8,
                10,
                15,
                20,
                30,
                40,
            ],
            1,
        )
    print("Figure 3 plotted intervals", len(q), "bounds", limit)
    save(fig, "Fig5")


def f4():
    odds = pd.read_csv(V / "pattern/table6a.csv")
    hrs = pd.read_csv(V / "pattern/pattern_hr.csv")
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(W, 3.46),
        gridspec_kw={
            "left": 0.094,
            "right": 0.986,
            "wspace": 0.305,
            "top": 0.885,
            "bottom": 0.345,
        },
    )
    for i, (ax, d, stat, cc, ttl, ylab) in enumerate(
        zip(
            axs,
            [odds, hrs],
            ["OR", "hr"],
            [ORDER[:3], ["HRS", "CHARLS"]],
            ["Disease pattern at first interview", "All-cause mortality"],
            ["OR per 10 years earlier menopause (95% CI)", "Hazard ratio (95% CI)"],
        )
    ):
        assert d.cohort.isin(cc).all() and d.pattern.isin(PAT).all()
        assert not d.duplicated(["cohort", "pattern"]).any()
        for _, r in d.iterrows():
            c = r.cohort
            x = PAT.index(r.pattern) + (cc.index(c) - (len(cc) - 1) / 2) * (
                0.225 if i == 0 else 0.295
            )
            ax.errorbar(
                x,
                r[stat],
                yerr=ci(r[stat], r.ci_low, r.ci_high),
                fmt=MARK[c],
                ms=3.5,
                lw=0.92,
                capsize=1.65,
                color=COL[c],
                mew=0.75,
                zorder=3,
            )
        lower = min([0.46, 0.88][i], d.ci_low.min() * 0.87)
        upper = max([2.2, 6.2][i], d.ci_high.max() * 1.14)
        ticks = (
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 2.5, 3, 4, 6]
            if i == 0
            else [1, 1.5, 2, 3, 4, 6, 8, 10]
        )
        ratio(ax, "y", (lower, upper), ticks, 1 if i == 0 else None)
        ax.set_xticks(range(7), PAT, rotation=42, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.52, 6.52)
        ax.set_ylabel(ylab, fontsize=6.95)
        titled(ax, LETTERS[i], ttl, -0.13, pad=9)
        print(
            "Figure 4",
            stat,
            len(d),
            "interval span",
            d.ci_low.min(),
            d.ci_high.max(),
            "bounds",
            lower,
            upper,
        )
    assert set(zip(odds.cohort, odds.pattern)) == {
        (c, p) for c in ORDER[:3] for p in PAT
    } - {("HRS", "CVD+DM"), ("ELSA", "CVD+DM"), ("ELSA", "CVD+HTN+DM")}
    assert set(zip(hrs.cohort, hrs.pattern)) == {
        (c, p) for c in ["HRS", "CHARLS"] for p in PAT
    }
    fig.legend(
        handles=cohort_key(ORDER[:3]),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.092),
        handletextpad=0.25,
    )
    fig.text(
        0.5,
        0.058,
        "A omits CVD+DM in HRS and ELSA and all three conditions in ELSA (fewer than 40 cases).",
        ha="center",
        fontsize=6.6,
    )
    fig.text(
        0.5,
        0.019,
        "B includes all seven patterns with at least 30 women per cohort.",
        ha="center",
        fontsize=6.6,
    )
    save(fig, "Fig6")


def kdata(key):
    return pd.read_csv(R / f"cluster_kmeans_v9_{key}.csv")


def s1():
    dens = kdata("density")
    overlaps = pd.read_csv(R / "overlap.csv", float_precision="round_trip").set_index(
        "cohort"
    )
    summ = kdata("summary").query("cluster_rank==2").set_index("cohort")
    dips = pd.read_csv(OLD / "diagnostics/S3a.csv").set_index(
        "cohort", verify_integrity=True
    )
    fig, axs = plt.subplots(
        2,
        3,
        figsize=(W, 4.16),
        gridspec_kw={
            "left": 0.083,
            "right": 0.983,
            "top": 0.823,
            "bottom": 0.14,
            "wspace": 0.285,
            "hspace": 0.81,
        },
    )
    for i, c in enumerate(ORDER):
        ax = axs.flat[i]
        d = dens[dens.cohort == c].sort_values("z")
        z = d.z.to_numpy()
        y = d.density.to_numpy()
        edge_low, edge_high = overlaps.loc[c, "lower"], overlaps.loc[c, "upper"]
        assert edge_low < edge_high
        high = 100 * summ.loc[c, "cluster_share"]
        dip = dips.loc[c]
        assert int(dip.n) == int(summ.loc[c, "cohort_n"])
        ax.fill_between(z, 0, y, color=COL[c], alpha=0.16, lw=0)
        ax.axvspan(edge_low, edge_high, color=NEUTRAL, alpha=0.3, lw=0)
        ax.plot(z, y, lw=1.2, color=COL[c])
        ax.set(
            xlim=(-2.18, 8.18),
            ylim=(0, 0.71),
            xticks=[-2, 0, 2, 4, 6, 8],
            yticks=[0, 0.2, 0.4, 0.6],
        )
        ax.text(
            0,
            1.39,
            f"{LETTERS[i]}    {c}",
            color=COL[c],
            weight="bold",
            transform=ax.transAxes,
            fontsize=8.5,
            va="bottom",
        )
        ax.text(
            0,
            1.21,
            f"n = {int(dip.n):,}    Higher tier {high:.1f}%",
            transform=ax.transAxes,
            fontsize=6.8,
            va="bottom",
        )
        p = "< 0.001" if dip.dip_pvalue < 0.001 else f"= {dip.dip_pvalue:.3f}"
        ax.text(
            0,
            1.04,
            f"Dip = {dip.dip:.4f}    P {p}",
            transform=ax.transAxes,
            fontsize=6.8,
            va="bottom",
        )
        if i >= 3:
            ax.set_xlabel("Mean FI z-score")
        if i % 3 == 0:
            ax.set_ylabel("Density")
    fig.legend(
        handles=[
            Patch(
                facecolor=NEUTRAL,
                alpha=0.3,
                lw=0,
                label="Overlap of the observed FI z-score ranges of the two tiers",
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.001),
    )
    save(fig, "FigS1")


def s2():
    fit = pd.read_csv(OLD / "diagnostics/kmeans_selection.csv")
    assert len(fit) == 24 and fit.silhouette.between(0.25, 0.61).all()
    summ = kdata("summary")
    prof = kdata("profiles")
    cm = kdata("cohort_means")
    fig, axs = plt.subplots(
        3,
        3,
        figsize=(W, 6.45),
        gridspec_kw={
            "left": 0.088,
            "right": 0.978,
            "top": 0.955,
            "bottom": 0.145,
            "wspace": 0.413,
            "hspace": 0.735,
        },
    )
    a, b, cax = axs[0]
    x = np.arange(6)
    for i, c in enumerate(ORDER):
        d = fit[fit.cohort == c].sort_values("k")
        a.plot(d.k, d.silhouette, color=COL[c], marker=MARK[c], ms=3.2, lw=0.9)
        r = summ[(summ.cohort == c) & (summ.cluster_rank == 2)].iloc[0]
        b.errorbar(
            i,
            r.bootstrap_ARI_mean,
            yerr=r.bootstrap_ARI_sd,
            color=COL[c],
            fmt=MARK[c],
            capsize=2,
            ms=3.2,
            lw=0.8,
        )
    a.set(
        xticks=[2, 3, 4, 5],
        xlim=(1.8, 5.2),
        yticks=[0.3, 0.4, 0.5, 0.6],
        ylim=(0.25, 0.61),
        xlabel="Number of clusters",
        ylabel="Mean silhouette",
    )
    b.set(ylim=(0.81, 1.045), yticks=[0.85, 0.90, 0.95, 1], ylabel="Bootstrap ARI")
    cax.set(ylim=(0, 0.34), yticks=[0, 0.1, 0.2, 0.3], ylabel="FI at age 60")
    for j in (0, 1):
        q = summ[summ.cluster_rank == j + 1].set_index("cohort").reindex(ORDER)
        for k, c in enumerate(ORDER):
            cax.errorbar(
                k + (j - 0.5) * 0.285,
                q.mean_fi60.iloc[k],
                yerr=1.96 * q.se_fi60.iloc[k],
                fmt=["o", "s"][j],
                ms=3.0,
                color=COL[c],
                mfc=COL[c] if j else "white",
                capsize=1.8,
                lw=0.9,
                mew=0.8,
            )
    for ax, txt, letter in zip(
        [a, b, cax], ["Model selection", "Partition stability", "FI by tier"], "ABC"
    ):
        titled(ax, letter, txt, -0.12)
        ax.grid(axis="y", lw=0.44, color=GRID)
        if ax != a:
            ax.set_xlim(-0.55, 5.55)
            ax.set_xticks(
                x, ORDER, rotation=43, ha="right", rotation_mode="anchor", fontsize=6.15
            )
    for i, c in enumerate(ORDER):
        ax = axs.flat[i + 3]
        q = cm[cm.cohort == c].sort_values("age_bin")
        ax.plot(q.age_bin, q["mean"], ls=DASH, color=NEUTRAL, lw=1)
        for rank, g in prof[prof.cohort == c].groupby("cluster_rank"):
            g = g.sort_values("age_bin")
            j = int(rank) - 1
            assert (g["mean"] + 1.96 * g.se).max() < 0.61 and (
                g["mean"] - 1.96 * g.se
            ).min() > 0
            ax.fill_between(
                g.age_bin,
                g["mean"] - 1.96 * g.se,
                g["mean"] + 1.96 * g.se,
                color=COL[c],
                alpha=0.18,
                lw=0,
            )
            ax.plot(
                g.age_bin,
                g["mean"],
                color=COL[c],
                marker=["o", "s"][j],
                mfc=COL[c] if j else "white",
                ls="-" if j else DOT,
                ms=2.7,
                lw=1.05,
            )
        high = (
            100
            * summ[(summ.cohort == c) & (summ.cluster_rank == 2)].cluster_share.iloc[0]
        )
        ax.set(
            xlim=(48.8, 81.2),
            ylim=(0, 0.615),
            xticks=[50, 60, 70, 80],
            yticks=[0, 0.2, 0.4, 0.6],
        )
        titled(ax, LETTERS[i + 3], c, -0.085, pad=14)
        ax.text(
            0,
            1.015,
            f"Higher tier {high:.1f}%",
            fontsize=6.7,
            transform=ax.transAxes,
            va="bottom",
        )
        ax.grid(axis="y", lw=0.4, color=GRID)
        if i >= 3:
            ax.set_xlabel("Age (years)")
        if i % 3 == 0:
            ax.set_ylabel("Frailty index")
    fig.legend(
        handles=cohort_key(ORDER, True),
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.52, 0.048),
        columnspacing=1.7,
        handletextpad=0.55,
    )
    tier_key = [
        Line2D(
            [],
            [],
            lw=1,
            marker=mk,
            ms=3.2,
            color=INK,
            mfc=INK if j else "white",
            ls="-" if j else DOT,
            label=txt,
        )
        for j, (mk, txt) in enumerate(
            zip(["o", "s"], ["Lower FI tier", "Higher FI tier"])
        )
    ]
    tier_key.append(Line2D([], [], color=NEUTRAL, ls=DASH, lw=1, label="Cohort mean"))
    fig.legend(
        handles=tier_key,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.52, 0.012),
        columnspacing=2.1,
        handletextpad=0.55,
    )
    save(fig, "FigS2")


def s3():
    cv = pd.read_csv(R / "fi_gbtm_curves.csv")
    fit = pd.read_csv(R / "fi_gbtm_fit.csv")
    obs = pd.read_csv(R / "observed.csv", float_precision="round_trip")
    support = pd.read_csv(R / "support.csv").set_index("cohort")
    styles = [DOT, (0, (4, 1.5, 1, 1.5)), DASH, "-"]
    marks = ["o", "^", "s", "D"]
    names = ["Very low", "Low", "Moderate", "High"]
    fig, axs = plt.subplots(
        2,
        3,
        figsize=(W, 4.28),
        gridspec_kw={
            "left": 0.082,
            "right": 0.982,
            "top": 0.935,
            "bottom": 0.220,
            "hspace": 0.475,
            "wspace": 0.29,
        },
    )
    for i, c in enumerate(ORDER):
        ax = axs.flat[i]
        end = int(support.loc[c, "last_wave"])
        k = int(fit[(fit.cohort == c) & fit.selected.eq(True)].k.item())
        assert support.loc[c, "n_people"] == int(fit[fit.cohort == c].n_people.max())
        for idx in range(k):
            g = cv[(cv.cohort == c) & (cv.group == idx + 1)].sort_values("t")
            t = np.unique(np.r_[g.t[g.t <= end], end])
            o = obs[(obs.cohort == c) & (obs.group == idx + 1)]
            y = np.interp(t, g.t, g.fitted)
            assert max(o["mean"].max(), y.max()) < 0.62 and y.min() >= 0
            clr = shade(c, [0.24, -0.26, 0.08, 0][idx])
            ax.plot(t, y, color=clr, ls=styles[idx], lw=1.15)
            ax.plot(
                o.t,
                o["mean"],
                marks[idx],
                color=clr,
                ms=3.35,
                ls="none",
                mfc="white" if idx % 2 == 0 else clr,
                mec=clr,
                mew=0.65,
            )
        ax.set(
            xlim=(-0.038 * end, 1.038 * end),
            ylim=(0, 0.62),
            xticks=range(end + 1),
            yticks=[0, 0.2, 0.4, 0.6],
        )
        ax.grid(axis="y", lw=0.44, color=GRID)
        titled(ax, LETTERS[i], f"{c}   (k = {k})", -0.087)
        if i >= 3:
            ax.set_xlabel("Waves since baseline")
        if i % 3 == 0:
            ax.set_ylabel("Frailty index")
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                lw=1.1,
                marker=mk,
                color=INK,
                ls=styles[j],
                mfc="white" if j % 2 == 0 else INK,
                ms=3.25,
                label=txt,
            )
            for j, (mk, txt) in enumerate(zip(marks, names))
        ],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.52, 0.018),
        title="Wave-level mixture component",
        title_fontsize=7.4,
    )
    save(fig, "FigS3")


def s6():
    d = pd.read_csv(V / "diagnostics/S4_cif.csv")
    d = d[d.scheme.eq("B_death_extended") & d.year.eq(9)].copy()
    assert len(d) == 18 and d.n_risk.gt(0).all() and d.cif.between(0, 1).all()
    d = d.set_index(["outcome", "cohort", "tier"], verify_integrity=True)
    fig, axs = plt.subplots(
        1,
        3,
        figsize=(W, 2.75),
        gridspec_kw={
            "left": 0.086,
            "right": 0.987,
            "top": 0.895,
            "bottom": 0.235,
            "wspace": 0.245,
        },
    )
    top = np.ceil((d.cif.max() * 100 + 4) / 5) * 5
    for i, (out, ttl) in enumerate(
        [("cvd", "CVD"), ("stroke", "Stroke"), ("diabetes", "Diabetes")]
    ):
        ax = axs[i]
        for k, c in enumerate(ORDER[:3]):
            for j, tier in enumerate(["low", "high"]):
                val = 100 * d.loc[(out, c, tier), "cif"]
                bars = ax.bar(
                    k + (j - 0.5) * 0.4,
                    val,
                    width=0.345,
                    edgecolor=COL[c],
                    color=COL[c] if j else "white",
                    linewidth=1,
                )
                ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=6.15)
        ax.set_xticks([0, 1, 2], ORDER[:3], fontsize=6.6)
        ax.set(xlim=(-0.55, 2.55), ylim=(0, top), yticks=np.arange(0, top + 1, 10))
        ax.grid(axis="y", color=GRID, lw=0.45)
        if i == 0:
            ax.set_ylabel("9-year cumulative incidence (%)")
        titled(ax, LETTERS[i], ttl, -0.08)
    fig.legend(
        handles=[
            Patch(facecolor=face, edgecolor=INK, label=txt)
            for face, txt in [("white", "Lower FI tier"), (INK, "Higher FI tier")]
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.52, 0.025),
    )
    for ax in axs:
        for tick, c in zip(ax.get_xticklabels(), ORDER[:3]):
            tick.set_color(COL[c])
    save(fig, "FigS4")


def s9():
    curves = pd.read_csv(V / "psurv/km_curves.csv")
    risk = pd.read_csv(V / "psurv/km_risk.csv").set_index(
        ["cohort", "menopause_age", "year"], verify_integrity=True
    )
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(W, 3.38),
        gridspec_kw={
            "wspace": 0.365,
            "left": 0.115,
            "right": 0.972,
            "top": 0.787,
            "bottom": 0.337,
        },
    )
    for i, (c, ticks) in enumerate(
        [("HRS", [0, 3, 6, 9, 12]), ("CHARLS", [0, 3, 6, 9])]
    ):
        ax = axs[i]
        d = curves[curves.cohort == c]
        nn = int(d.loc[d.year == 0, "n_risk"].sum())
        for j, (label, clr, style) in enumerate(
            [("35–44", COL[c], "-"), ("45–60", shade(c, -0.37), DASH)]
        ):
            line = d[d.menopause_age == label].sort_values("year")
            assert (
                line.mortality.max() < 0.5
                and line.n_risk.min() >= 100
                and line.year.max() == ticks[-1]
            )
            ax.step(
                line.year,
                line.mortality,
                where="post",
                color=clr,
                lw=1.4,
                ls=style,
                clip_on=False,
            )
            y = -0.48 - j * 0.145
            ax.text(
                -0.091,
                y,
                label,
                color=clr,
                weight="bold",
                ha="right",
                va="center",
                transform=ax.transAxes,
                fontsize=6.7,
            )
            for tick in ticks:
                n = int(risk.loc[(c, label, tick), "n_risk"])
                ax.text(
                    tick,
                    y,
                    f"{n:,}",
                    ha="center",
                    va="center",
                    transform=ax.get_xaxis_transform(),
                    fontsize=6.65,
                )
        ax.set(
            xlim=(0, ticks[-1]),
            xticks=ticks,
            ylim=(0, 0.50),
            yticks=np.arange(0, 0.51, 0.1),
            xlabel="Years since risk entry",
        )
        ax.text(
            -0.195,
            -0.34,
            "Number at risk",
            weight="bold",
            ha="left",
            va="center",
            transform=ax.transAxes,
            fontsize=7,
        )
        ax.grid(axis="y", color=GRID, lw=0.45)
        titled(ax, LETTERS[i], f"{c}   (n = {nn:,})", -0.14, pad=8)
        if i == 0:
            ax.set_ylabel("Cumulative mortality")
    fig.legend(
        handles=[
            Line2D([], [], color=INK, ls=st, lw=1.4, label=f"Menopause at {tx} years")
            for st, tx in [("-", "35–44"), (DASH, "45–60")]
        ],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.989),
        columnspacing=2.5,
        handlelength=3,
    )
    save(fig, "FigS7")


if __name__ == "__main__":
    tasks = dict(
        Fig1=f1, Fig5=f3, Fig6=f4, FigS1=s1, FigS2=s2, FigS3=s3, FigS4=s6, FigS7=s9
    )
    for stem in sys.argv[1:] or tasks:
        tasks[stem]()

"""Generate main Figures 2 and 3 (promoted from v1.1.0 S4 and S5) from benchmark aggregates.

- Fig2: Systematic comparison of continuous FI against binary and multi-tier cut-offs
         (legend placed below Panels A and B, above Panel C).
- Fig3: Incremental predictive discrimination across nested Models M1-M6 and
         Model 6 multivariable-adjusted restricted cubic spline curves.
"""

import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import pymupdf

from paths import ART as OUT, INPUT as V
from style import COL, MARK, INK, NEUTRAL, GRID, DASH, DOT

W = 6.5
ORDER = list(COL)
BENCH = V / "benchmark"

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
        "legend.fontsize": 7.0,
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


def _export(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for obj in fig.findobj(mpl.text.Text):
        if not obj.get_visible() or not obj.get_text():
            continue
        box = obj.get_window_extent(renderer)
        if box.width <= 1:
            continue
        assert (
            box.x0 >= 0 and box.y0 >= 0 and box.x1 <= bounds.x1 and box.y1 <= bounds.y1
        ), (stem, obj.get_text(), box, bounds)
    for fmt in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"{stem}.{fmt}", dpi=600, facecolor="white")
    plt.close(fig)
    svg = ET.parse(OUT / f"{stem}.svg")
    assert len(svg.findall(".//{*}text")) > 8 and not svg.findall(".//{*}image")
    with pymupdf.open(OUT / f"{stem}.pdf") as pdf:
        page = pdf[0]
        words = page.get_text("words")
        assert len(pdf) == 1 and len(words) > 8 and not page.get_images()
        assert abs(page.rect.width - 72 * W) < 0.05
    print(f"{stem} exported (PNG/PDF/SVG)")


def make_s4():
    p1_ci = pd.read_csv(BENCH / "part1_cutoffs_bootstrap_ci.csv")
    p1_wt = pd.read_csv(BENCH / "part1_within_tier_gradients.csv")

    fig = plt.figure(figsize=(W, 7.15))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.05, 1.15],
        left=0.095,
        right=0.98,
        top=0.955,
        bottom=0.075,
        wspace=0.22,
        hspace=0.52,
    )
    specs = ["bin_025", "bin_021", "bin_med", "tier3", "tier4", "cont_fi"]
    spec_labels = [
        "Binary ≥0.25",
        "Binary ≥0.21",
        "Binary >median",
        "3-tier (≤0.10, <0.25, ≥0.25)",
        "4-tier (≤0.10, ≤0.21, ≤0.30, >0.30)",
        "Continuous FI",
    ]
    spec_cols = ["#9AA5B1", "#7B8794", "#52606D", "#3E4C59", "#2D6A4F", "#C84B31"]

    for idx_o, (out_key, panel_lbl, title_txt) in enumerate(
        [
            ("cvd", "A", "Incident cardiovascular disease (6 cohorts)"),
            ("diabetes", "B", "Incident diabetes (6 cohorts)"),
        ]
    ):
        ax = fig.add_subplot(gs[0, idx_o])
        sub = p1_ci[p1_ci["outcome"] == out_key].copy()
        x_base = np.arange(len(ORDER))
        width = 0.125
        offsets = (np.arange(len(specs)) - (len(specs) - 1) / 2.0) * width
        for j, (sp, lbl, clr) in enumerate(zip(specs, spec_labels, spec_cols)):
            vals, los, his = [], [], []
            for c in ORDER:
                r = sub[(sub["cohort"] == c) & (sub["spec"] == sp)].iloc[0]
                vals.append(r["c_index"])
                los.append(r["c_index"] - r["c_lo"])
                his.append(r["c_hi"] - r["c_index"])
            ax.bar(
                x_base + offsets[j],
                vals,
                width=width * 0.88,
                color=clr,
                edgecolor="white",
                linewidth=0.3,
                label=lbl if idx_o == 0 else None,
                zorder=3,
            )
            ax.errorbar(
                x_base + offsets[j],
                vals,
                yerr=[los, his],
                fmt="none",
                ecolor=INK,
                elinewidth=0.5,
                capsize=1.0,
                zorder=4,
            )
        ax.axhline(0.50, color=NEUTRAL, ls=DASH, lw=0.7, zorder=1)
        ax.set_xticks(x_base, ORDER, fontsize=6.7)
        ax.set_ylim(0.47, 0.675)
        ax.set_yticks([0.48, 0.52, 0.56, 0.60, 0.64])
        ax.grid(axis="y", color=GRID, lw=0.45)
        ax.set_ylabel("5-fold CV Harrell's C" if idx_o == 0 else "")
        ax.set_title(f"{panel_lbl}    {title_txt}", loc="left", pad=8)

    handles_ab, labels_ab = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles_ab,
        labels_ab,
        loc="center",
        ncol=3,
        bbox_to_anchor=(0.535, 0.515),
        fontsize=6.4,
        columnspacing=1.1,
        handletextpad=0.4,
    )

    ax_c = fig.add_subplot(gs[1, :])
    tiers = ["Robust (<=0.10)", "Pre-frail (0.10-0.25)", "Frail (>=0.25)"]
    tier_titles = [
        "Robust\n(FI ≤ 0.10)",
        "Pre-frail\n(0.10 < FI < 0.25)",
        "Frail\n(FI ≥ 0.25)",
    ]
    wt_cvd = p1_wt[p1_wt["outcome"] == "cvd"].copy()

    y_positions, y_labels, tier_y_centers = [], [], []
    y_cur = 0
    for t_idx, (t_key, t_title) in enumerate(zip(tiers[::-1], tier_titles[::-1])):
        y_start = y_cur
        for c in ORDER[::-1]:
            row = wt_cvd[(wt_cvd["cohort"] == c) & (wt_cvd["tier"] == t_key)].iloc[0]
            hr, lo, hi = row["hr_per_0.10"], row["ci_low"], row["ci_high"]
            ax_c.errorbar(
                hr,
                y_cur,
                xerr=[[hr - lo], [hi - hr]],
                fmt=MARK[c],
                ms=3.7,
                color=COL[c],
                lw=1.0,
                capsize=2.0,
                zorder=4,
            )
            ax_c.text(
                1.03,
                y_cur,
                f"{hr:.2f} ({lo:.2f}–{hi:.2f})",
                transform=ax_c.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=6.3,
            )
            y_positions.append(y_cur)
            y_labels.append(c)
            y_cur += 1
        tier_y_centers.append((y_start + y_cur - 1) / 2.0)
        if t_idx < 2:
            ax_c.axhline(y_cur - 0.3, color=GRID, lw=0.75)
            y_cur += 0.45

    pos_c = ax_c.get_position()
    ax_c.set_position([0.33, pos_c.y0 - 0.015, 0.50, pos_c.height * 0.96])
    tr_c = ax_c.get_yaxis_transform()
    for yc, t_title in zip(tier_y_centers, tier_titles[::-1]):
        ax_c.text(
            -0.56,
            yc,
            t_title,
            transform=tr_c,
            va="center",
            ha="left",
            weight="bold",
            fontsize=6.8,
            color=INK,
        )

    ax_c.axvline(1.0, color=NEUTRAL, ls=DASH, lw=0.8, zorder=1)
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.24, 3.45)
    ax_c.set_xticks(
        [0.3, 0.5, 1.0, 1.5, 2.0, 3.0], ["0.3", "0.5", "1.0", "1.5", "2.0", "3.0"]
    )
    ax_c.xaxis.set_minor_locator(NullLocator())
    ax_c.set_yticks(y_positions, y_labels, fontsize=6.3)
    ax_c.set_ylim(-0.7, y_cur - 0.25)
    ax_c.grid(axis="x", color=GRID, lw=0.45)
    ax_c.set_xlabel("Hazard ratio per 0.10 higher continuous FI within tier (log scale)")
    ax_c.set_title(
        "C    Residual within-tier CVD risk gradient per 0.10 continuous FI increment",
        loc="left",
        x=-0.56,
        pad=10,
    )
    ax_c.text(
        1.03,
        y_cur - 0.1,
        "HR (95% CI)",
        transform=tr_c,
        va="bottom",
        ha="left",
        weight="bold",
        fontsize=6.6,
    )
    ax_c.spines["left"].set_position(("outward", 2))

    _export(fig, "Fig2")


def make_s5():
    p2 = pd.read_csv(BENCH / "part2_nested_models_complete.csv")
    p2_rcs = pd.read_csv(BENCH / "part2_m6_rcs_dose_response.csv")

    fig = plt.figure(figsize=(W, 6.25))
    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.08, 1.0],
        left=0.10,
        right=0.985,
        top=0.92,
        bottom=0.09,
        hspace=0.44,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    p2_age = p2[(p2["scale"] == "age") & (p2["fi_type"] == "total_FI")].copy()
    m_order = [
        "M1_tradCV",
        "M2_plusMeno",
        "M3b_bin025",
        "M3_binMed",
        "M4_tier3",
        "M5_contFI",
        "M6_rcsFI",
    ]
    m_labels = [
        "M1\nTrad. CV",
        "M2\n+Menopause",
        "M3b\n+FI ≥0.25",
        "M3\n+FI >med",
        "M4\n+3-tier FI",
        "M5\n+Cont. FI",
        "M6\n+RCS FI",
    ]
    sets_5 = [
        ("HRS", "CVD", "HRS CVD", COL["HRS"], "-", "o"),
        ("HRS", "MORT", "HRS Mortality", COL["HRS"], DASH, "s"),
        ("ELSA", "CVD", "ELSA CVD", COL["ELSA"], "-", "^"),
        ("CHARLS", "CVD", "CHARLS CVD", COL["CHARLS"], "-", "D"),
        ("CHARLS", "MORT", "CHARLS Mortality", COL["CHARLS"], DASH, "v"),
    ]
    x_m = np.arange(len(m_order))
    for c, out_k, lbl, clr, ls, mk in sets_5:
        sub = p2_age[
            (p2_age["cohort"] == c) & (p2_age["outcome"] == out_k)
        ].set_index("model")
        ys = [sub.loc[m, "c_index"] for m in m_order]
        ax_a.plot(x_m, ys, color=clr, ls=ls, marker=mk, ms=4.2, lw=1.35, label=lbl, zorder=3)

    # Right-margin M5 vs M2 likelihood-ratio test annotations
    lr_annots = [
        ("CHARLS", "CVD", "CHARLS CVD", COL["CHARLS"], 0.6820),
        ("HRS", "MORT", "HRS Mort.", COL["HRS"], 0.6585),
        ("HRS", "CVD", "HRS CVD", COL["HRS"], 0.6295),
        ("ELSA", "CVD", "ELSA CVD", COL["ELSA"], 0.6150),
        ("CHARLS", "MORT", "CHARLS Mort.", COL["CHARLS"], 0.6020),
    ]
    for c, out_k, short_lbl, clr, y_lbl in lr_annots:
        r_m5 = p2_age[
            (p2_age["cohort"] == c) & (p2_age["outcome"] == out_k) & (p2_age["model"] == "M5_contFI")
        ].iloc[0]
        pv = float(r_m5["LR_p"])
        if pv < 1e-3:
            mant, exp = f"{pv:.1e}".split("e")
            p_str = f"$P$ = {mant} × 10$^{{{int(exp)}}}$"
        else:
            p_str = f"$P = {pv:.3f}$"
        ax_a.text(6.28, y_lbl, f"{short_lbl}: {p_str}", fontsize=5.8, color=clr, va="center", ha="left")
    ax_a.text(6.28, 0.695, "M5 vs M2 (LR test)", fontsize=5.9, fontweight="bold", color=INK, va="bottom", ha="left")
    ax_a.set_xlim(-0.3, 8.25)

    ax_a.set_xticks(x_m, m_labels, fontsize=6.6)
    ax_a.set_ylim(0.58, 0.715)
    ax_a.set_yticks([0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70])
    ax_a.grid(axis="y", color=GRID, lw=0.45)
    ax_a.set_ylabel("5-fold CV Harrell's C (attained-age scale)")
    ax_a.set_title(
        "A    Incremental discrimination across nested models (M1–M6) in linked cohorts",
        loc="left",
        pad=8,
    )
    ax_a.legend(loc="upper left", ncol=3, fontsize=6.5, columnspacing=1.3, handletextpad=0.5)

    gs_b = gs[1, 0].subgridspec(1, 2, wspace=0.25)
    for idx_p, (out_k, pnl_lbl, pnl_ttl, coh_list) in enumerate(
        [
            ("CVD", "B", "Model 6 RCS: incident CVD", ["HRS", "ELSA", "CHARLS"]),
            ("MORT", "C", "Model 6 RCS: all-cause mortality", ["HRS", "CHARLS"]),
        ]
    ):
        ax_r = fig.add_subplot(gs_b[0, idx_p])
        for c in coh_list:
            sub = p2_rcs[
                (p2_rcs["cohort"] == c) & (p2_rcs["outcome"] == out_k)
            ].sort_values("fi")
            ax_r.fill_between(sub["fi"], sub["lo"], sub["hi"], color=COL[c], alpha=0.14, lw=0)
            ax_r.plot(sub["fi"], sub["HR"], color=COL[c], marker=MARK[c], ms=3.0, lw=1.3, label=c)
        ax_r.axhline(1.0, color=NEUTRAL, ls=DASH, lw=0.8, zorder=1)
        ax_r.axvline(0.10, color=NEUTRAL, ls=DOT, lw=0.8, zorder=1)
        ax_r.axvline(0.25, color=NEUTRAL, ls=DOT, lw=0.8, zorder=1)
        ax_r.text(0.105, 2.65, "0.10", fontsize=6.0, color=NEUTRAL)
        ax_r.text(0.255, 2.65, "0.25", fontsize=6.0, color=NEUTRAL)
        ax_r.set_yscale("log")
        ax_r.set_ylim(0.45, 3.0)
        ax_r.set_yticks([0.5, 0.7, 1.0, 1.5, 2.0, 2.5], ["0.5", "0.7", "1.0", "1.5", "2.0", "2.5"])
        ax_r.yaxis.set_minor_locator(NullLocator())
        ax_r.set_xlim(-0.01, 0.52)
        ax_r.set_xticks([0.0, 0.10, 0.20, 0.30, 0.40, 0.50])
        ax_r.grid(axis="y", color=GRID, lw=0.45)
        ax_r.set_xlabel("Baseline frailty index (FI)")
        if idx_p == 0:
            ax_r.set_ylabel("Adjusted HR vs FI = 0.05 (log scale)")
        ax_r.set_title(f"{pnl_lbl}    {pnl_ttl}", loc="left", pad=8)
        ax_r.legend(loc="lower right", fontsize=6.7)

    _export(fig, "Fig3")


if __name__ == "__main__":
    make_s4()
    make_s5()

"""Reproduce the three quantitative figures from public aggregate inputs.

All axes limits are explicitly checked against source 95% intervals before export.
"""

from string import ascii_uppercase
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from paths import ART as OUT, INPUT
from style import COL, INK, NEUTRAL, GRID, DASH, DOT, shade

COHORT = {k: COL[k] for k in ("HRS", "ELSA", "CHARLS")}
SRC = INPUT / "trajectory"
OUTCOMES = {"cvd": "CVD", "stroke": "Stroke", "diabetes": "Diabetes"}
STYLES = [(0, "-", "o"), (-0.35, DASH, "s"), (0.20, DOT, "^")]
WIDTH = 183 / 25.4
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#687783",
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "axes.labelsize": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)
PRED = "trajectory_gee_predictions.csv"
CAT = "menopause_outcome_categorical_sensitivity.csv"
RCS = "menopause_outcome_rcs_recalculated.csv"
pred = pd.read_csv(SRC / PRED)
cat = pd.read_csv(SRC / CAT)
rcs = pd.read_csv(SRC / RCS)
manifest = []


def check(ax, data, val="hr"):
    lo, hi = ax.get_ylim()
    assert len(data) > 0 and (lo < data.ci_low).all() and (data.ci_high < hi).all()
    assert (data.ci_low <= data[val]).all() and (data[val] <= data.ci_high).all()
    if val == "hr":
        assert ax.get_yscale() == "log"


def export(fig, stem, source):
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
        ), (obj.get_text(), box, bounds)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{stem}.{ext}", dpi=600, facecolor="white")
    svg = ET.parse(OUT / f"{stem}.svg")
    assert len(svg.findall(".//{http://www.w3.org/2000/svg}text")) > 10
    manifest.append(
        dict(
            figure=stem,
            width_mm=183,
            height_mm=round(fig.get_figheight() * 25.4, 1),
            png_dpi=600,
            formats="PNG SVG PDF",
            source=source,
        )
    )
    plt.close(fig)


def label(ax, i, c, description="", xoff=-0.12):
    ax.text(
        xoff,
        1.07,
        ascii_uppercase[i],
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        weight="bold",
        fontsize=10,
    )
    ax.text(
        0.005,
        1.07,
        c,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=COHORT[c],
        fontsize=9.3,
        weight="bold",
    )
    if description:
        ax.text(
            0.995,
            1.07,
            description,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.3,
        )


def log_axis(ax, limits, ticks):
    ax.set_yscale("log")
    ax.set_ylim(*limits)
    ax.set_yticks(ticks, labels=[f"{t:.1f}" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color=GRID, lw=0.45)
    ax.axhline(1, color=NEUTRAL, ls=DASH, lw=0.8, zorder=1)


def trajectories():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.77))
    fig.subplots_adjust(left=0.095, right=0.976, bottom=0.21, top=0.76, wspace=0.18)
    ages = [40, 45, 50]
    styles = [(-0.32, "-", "o"), (0, DASH, "s"), (0.22, DOT, "^")]
    for i, (ax, c) in enumerate(zip(axes, COHORT)):
        z = pred[(pred.cohort == c) & (pred["sample"] == "all")]
        label(ax, i, c, f"n = {z.n_women.iloc[0]:,}", xoff=-0.13)
        for ma, (shift, ls, mk) in zip(ages, styles):
            color = shade(c, shift)
            q = z[z.menopause_age.eq(ma)].sort_values("age")
            ax.fill_between(q.age, q.ci_low, q.ci_high, color=color, alpha=0.105, lw=0)
            ax.plot(
                q.age,
                q.predicted_fi,
                color=color,
                ls=ls,
                lw=1.15,
                marker=mk,
                ms=3,
                markevery=(ages.index(ma), 5),
                mfc="white" if ma == 50 else color,
                mew=0.7,
            )
        ax.set_xlim(54.5, 80.5)
        ax.set_xticks(np.arange(55, 81, 5))
        ax.set_ylim(0.065, 0.33)
        ax.set_yticks(np.arange(0.10, 0.31, 0.05))
        ax.grid(axis="y", lw=0.45, color=GRID)
        if i:
            ax.tick_params(labelleft=False)
        check(ax, z, "predicted_fi")
    axes[0].set_ylabel("Predicted frailty index")
    fig.text(0.535, 0.045, "Attained age (years)", ha="center")
    h = [
        Line2D(
            [],
            [],
            color=INK,
            ls=ls,
            lw=1.3,
            marker=mk,
            ms=3.4,
            mfc="white" if ma == 50 else INK,
            label=f"Menopause at {ma} years",
        )
        for ma, (_, ls, mk) in zip(ages, styles)
    ]
    fig.legend(
        handles=h,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.998),
        ncol=3,
        handlelength=2.6,
        columnspacing=2.2,
    )
    export(fig, "Fig4", PRED)


def menopause_outcomes():
    fig, axes = plt.subplots(
        3, 2, figsize=(WIDTH, 6.83), gridspec_kw={"width_ratios": [1.08, 1]}
    )
    fig.subplots_adjust(
        left=0.091, right=0.979, bottom=0.09, top=0.889, wspace=0.27, hspace=0.53
    )
    for i, c in enumerate(COHORT):
        a, b = axes[i]
        label(a, 2 * i, c, "Spline (reference 50 years)", xoff=-0.135)
        label(b, 2 * i + 1, c, "Categories (reference 45–54)", xoff=-0.135)
        log_axis(a, (0.39, 3.22), [0.5, 1.0, 1.5, 2.0, 3.0])
        log_axis(b, (0.55, 2.6), [0.6, 0.8, 1.0, 1.5, 2.0, 2.5])
        a.set_xlim(39.8, 58.2)
        a.set_xticks([40, 43, 46, 50, 54, 58])
        a.axvline(50, ls=":", lw=0.6, color="#6F7B86")
        a.set_ylabel("Hazard ratio")
        b.set_xlim(-0.51, 1.51)
        b.set_xticks([0, 1], labels=["Early (<45)", "Late (≥55)"])
        dr = rcs[(rcs.cohort == c) & (rcs["sample"] == "all")]
        dc = cat[(cat.cohort == c) & (cat["sample"] == "all")]
        for j, (outcome, (shift, ls, marker)) in enumerate(zip(OUTCOMES, STYLES)):
            color = shade(c, shift)
            q = dr[dr.outcome == outcome].sort_values("menopause_age")
            a.fill_between(
                q.menopause_age, q.ci_low, q.ci_high, color=color, alpha=0.105, lw=0
            )
            a.plot(q.menopause_age, q.hr, color=color, lw=1.25, ls=ls)
            z = (
                dc[dc.outcome == outcome]
                .set_index("contrast")
                .loc[["early_<45", "late_>=55"]]
            )
            b.errorbar(
                np.arange(2) + 0.196 * (j - 1),
                z.hr,
                yerr=[z.hr - z.ci_low, z.ci_high - z.hr],
                color=color,
                fmt=marker,
                ms=4.1,
                lw=1,
                capsize=2.75,
                capthick=0.9,
            )
        check(a, dr)
        check(b, dc)
    axes[-1, 0].set_xlabel("Age at menopause (years)")
    axes[-1, 1].set_xlabel("Age at menopause (years)")
    handles = [
        Line2D([], [], color=INK, lw=1.25, marker=mk, ms=4, ls=ls, label=outcome)
        for outcome, (_, ls, mk) in zip(OUTCOMES.values(), STYLES)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.992),
        ncol=3,
        handlelength=3.0,
        columnspacing=3.4,
    )
    export(fig, "FigS5", RCS + " | " + CAT)


def hysterectomy():
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.08))
    fig.subplots_adjust(
        left=0.094, right=0.977, bottom=0.13, top=0.908, wspace=0.31, hspace=0.58
    )
    for i, c in enumerate(["HRS", "ELSA"]):
        for j, (outcome, name) in enumerate(OUTCOMES.items()):
            ax = axes[i, j]
            label(ax, i * 3 + j, c, name, xoff=-0.184)
            z = (
                cat[
                    (cat.cohort == c)
                    & (cat.outcome == outcome)
                    & (cat.contrast == "early_<45")
                ]
                .set_index("sample")
                .loc[["all", "known_no_hysterectomy"]]
            )
            log_axis(ax, (0.6, 2.6), [0.7, 1.0, 1.5, 2.0])
            ax.set_xlim(-0.51, 1.51)
            for k, (_, r) in enumerate(z.iterrows()):
                ax.errorbar(
                    [k],
                    [r.hr],
                    yerr=[[r.hr - r.ci_low], [r.ci_high - r.hr]],
                    color=COHORT[c],
                    fmt=STYLES[j][2],
                    mfc=COHORT[c] if not k else "white",
                    ms=4.8,
                    lw=1.1,
                    capsize=3.3,
                    capthick=1.0,
                )
            # Numeric estimates occupy a separate line under the axis, outside all whiskers.
            ax.set_xticks([0, 1], labels=["All", "Excl. hyst."])
            for x, hr in enumerate(z.hr):
                ax.text(
                    x,
                    -0.208,
                    f"{hr:.2f}",
                    transform=ax.get_xaxis_transform(),
                    fontsize=8.25,
                    fontweight="bold",
                    ha="center",
                    va="top",
                )
            if j == 0:
                ax.set_ylabel("Hazard ratio")
            check(ax, z)
    export(fig, "FigS6", CAT)


if __name__ == "__main__":
    trajectories()
    menopause_outcomes()
    hysterectomy()
    pd.DataFrame(manifest).to_csv(OUT / "trajectory_figures.csv", index=False)

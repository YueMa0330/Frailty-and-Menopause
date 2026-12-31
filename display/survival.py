"""Print-ready Figure 5 from aggregate estimates and pointwise bands.

The top row displays modeled survival, conditional on being alive at 60, for
each baseline pattern. The lower row displays the corresponding contrasts in
restricted mean survival with the no-condition reference for both horizons.
The aggregate tables and figure use the same 1,000 participant bootstrap
refits within each cohort. Intervals are pointwise and unadjusted for multiple
comparisons. Export at 182.9 mm width with editable PDF and SVG text.
"""

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from paths import ART as HERE, INPUT
from style import COL as PALETTE, MARK, INK, NEUTRAL as GREY, GRID, shade

COL = {k: PALETTE[k] for k in ["HRS", "CHARLS"]}
SRC = INPUT / "psurv"
NAMES = ["NoCMD", "CVD", "HTN", "DM", "CVD+HTN", "CVD+DM", "HTN+DM", "CVD+HTN+DM"]
LABELS = ["No CMD", "CVD", "HTN", "DM", "CVD+HTN", "CVD+DM", "HTN+DM", "CVD+HTN+DM"]
LINE = [
    "-",
    (0, (1, 1.55)),
    (0, (5, 2.4)),
    (0, (2.5, 1.6)),
    (0, (4, 1.8, 1, 1.8)),
    (0, (7, 2)),
    (0, (3.5, 1.3, 1.2, 1.3, 1.2, 1.3)),
    "-",
]
MARKS = [None, None, None, "o", "s", "D", "^", "s"]
TRIO = {3: "#195291", 4: "#80528C", 6: "#087A76"}
OFFSETS = {3: 2, 4: 4, 6: 6}
LINE[3] = (0, (1.5, 1.5))
LINE[4] = (0, (5, 2))
LINE[6] = (0, (4, 1.6, 1, 1.6))
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.3,
        "axes.labelsize": 7.6,
        "axes.titlesize": 8.7,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "legend.fontsize": 7.0,
        "svg.hashsalt": "disease-pattern",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def draw():
    data = pd.read_csv(SRC / "table6b.csv")
    surv = pd.read_csv(SRC / "pattern_survival.csv")
    checks = pd.read_csv(SRC / "pattern_rmst_checks.csv").set_index("cohort")
    assert set(checks.refits) == {1000}
    assert not data.duplicated(["cohort", "pattern"]).any()
    assert len(surv) == 41 * len(data)
    fig = plt.figure(figsize=(7.20, 6.15))
    axs = [
        fig.add_axes(box)
        for box in [
            (0.116, 0.620, 0.380, 0.318),
            (0.589, 0.620, 0.380, 0.318),
            (0.131, 0.108, 0.365, 0.311),
            (0.589, 0.108, 0.380, 0.311),
        ]
    ]
    for i, ax in enumerate(axs):
        x, y = ax.get_position().x0, ax.get_position().y1
        fig.text(
            x - 0.087,
            y + 0.024,
            "ABCD"[i],
            fontsize=10.5,
            fontweight="bold",
            va="center",
        )
        ax.set_axisbelow(True)
    for ax, c in zip(axs, COL):
        sv = surv[surv.cohort == c]
        stats = checks.loc[c]
        ax.set_title(f"{c}  (n = {int(stats.n):,})", color=COL[c], loc="left", pad=6)
        ax.set_xlim(60, 100)
        ax.set_xticks(np.arange(60, 101, 10))
        ax.set_ylim(0, 1.018)
        ax.set_yticks(np.linspace(0, 1, 5), ["0", "0.25", "0.50", "0.75", "1.00"])
        ax.grid(axis="y", color=GRID, lw=0.47)
        ax.set_xlabel("Attained age (years)", labelpad=3)
        if c == "HRS":
            ax.set_ylabel("Survival conditional on age 60", labelpad=4)
        if stats.max_exit < 100:
            ax.axvspan(stats.max_exit, 100, color="#EFF1F4", lw=0, zorder=-3)
            ax.axvline(stats.max_exit, c="#A8B2BD", lw=0.65, ls=(0, (2, 2)), zorder=0)
            ax.text(
                (stats.max_exit + 100) / 2,
                0.73,
                "Extrapolated",
                rotation=90,
                ha="center",
                va="center",
                fontsize=6.8,
                color=GREY,
            )
        for j, p in enumerate(NAMES):
            q = sv[sv.pattern == p].sort_values("age")
            if q.empty:
                assert c == "HRS" and p == "CVD+DM"
                continue
            assert len(q) == 41 and q.survival.iloc[0] == 1
            color = (
                INK
                if j == 0
                else COL[c]
                if j == 7
                else shade(c, [-0.1, 0.02, -0.28, 0.12, -0.4, 0.18, -0.14][j])
            )
            color = TRIO.get(j, color)
            edge = j in (0, 7)
            if edge:
                ax.fill_between(
                    q.age,
                    q.lo,
                    q.hi,
                    color=color,
                    lw=0,
                    alpha=0.13 if j == 0 else 0.19,
                    zorder=1,
                )
            ax.plot(
                q.age,
                q.survival,
                color=color,
                ls=LINE[j],
                lw=1.35 if edge else 0.83,
                marker=None if j in TRIO else MARKS[j],
                ms=2.8,
                markerfacecolor=COL[c] if j == 7 else "white",
                markeredgewidth=0.65,
                markevery=(j - 1, 6) if j > 3 else None,
                zorder=4 if edge else 2,
            )
            if j in TRIO:
                pts = q.iloc[OFFSETS[j] : 39 : 6]
                ax.plot(
                    pts.age,
                    pts.survival,
                    linestyle="none",
                    marker=MARKS[j],
                    ms=3.65 if j == 6 else 3.2,
                    markerfacecolor="white",
                    markeredgecolor=color,
                    markeredgewidth=0.94,
                    zorder=6,
                )
    handles = [
        Line2D(
            [],
            [],
            label=label,
            color=TRIO.get(j, INK if j in (0, 7) else GREY),
            ls=LINE[j],
            lw=1.35 if j in (0, 7) else 0.85,
            marker=MARKS[j],
            ms=3.55,
            markerfacecolor=INK if j == 7 else "white",
            markeredgewidth=0.86,
        )
        for j, label in enumerate(LABELS)
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.518, 0.515),
        ncol=8,
        columnspacing=0.98,
        handlelength=2.30,
        handletextpad=0.42,
        borderaxespad=0,
        fontsize=6.9,
    )
    for ax, h, limit in zip(axs[2:], ["85", "100"], [(-1.0, 11), (-1.5, 16)]):
        ax.set_title(f"RMST shortfall from age 60 to {h}", loc="left", pad=6)
        ax.set_xlim(*limit)
        ax.set_xticks([0, 2, 4, 6, 8, 10] if h == "85" else [0, 3, 6, 9, 12, 15])
        ax.set_ylim(6.55, -0.55)
        ax.set_yticks(range(7), LABELS[1:] if h == "85" else [""] * 7)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.48)
        ax.axvline(0, color=GREY, lw=0.75, ls=(0, (3, 2)))
        ax.set_xlabel("Shortfall vs no CMD, years (95% CI)", labelpad=3)
        for j in range(1, 7, 2):
            ax.axhspan(j - 0.5, j + 0.5, fc="#F4F6F8", ec="none", zorder=-4)
        for k, c in enumerate(COL):
            s = data[data.cohort.eq(c)].set_index("pattern").reindex(NAMES[1:])
            y = np.arange(7) + (k - 0.5) * 0.345
            col = "yll" + h
            est, lo, hi = [s[col + suffix].to_numpy() for suffix in ["", "_lo", "_hi"]]
            assert np.nanmin(lo) > limit[0] and np.nanmax(hi) < limit[1]
            ax.errorbar(
                est,
                y,
                xerr=[est - lo, hi - est],
                color=COL[c],
                fmt=MARK[c],
                ms=3.3,
                elinewidth=1.0,
                capthick=0.8,
                capsize=1.75,
                mew=0.7,
                lw=0,
                zorder=3,
            )
    fig.legend(
        handles=[
            Line2D([], [], label=c, color=COL[c], lw=1.05, marker=MARK[c], ms=3.5)
            for c in COL
        ],
        loc="center",
        bbox_to_anchor=(0.505, 0.021),
        ncol=2,
        columnspacing=2,
        handlelength=2,
        handletextpad=0.55,
        fontsize=7.5,
    )
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(HERE / f"Fig7.{ext}", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    draw()

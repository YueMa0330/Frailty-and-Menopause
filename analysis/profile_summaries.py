"""Reduce the fixed cluster and mixture assignments to the plotted summaries."""

from settings import ROOT, RES, OUT
import pandas as pd

folder = OUT / "profiles"
for key, fields in {
    "cluster_kmeans_v9_summary": "cohort cluster_rank cluster_share cohort_n bootstrap_ARI_mean bootstrap_ARI_sd mean_fi60 se_fi60",
    "cluster_kmeans_v9_density": "cohort z density",
    "cluster_kmeans_v9_profiles": "cohort cluster_rank age_bin mean se",
    "cluster_kmeans_v9_cohort_means": "cohort age_bin mean",
    "fi_gbtm_curves": "cohort group t fitted",
    "fi_gbtm_fit": "cohort k n_people selected",
}.items():
    file = key + ".csv"
    frame = pd.read_csv(RES / file, usecols=fields.split(), dtype=str)
    frame.to_csv(folder / file, index=False)
features = pd.read_csv(
    RES / "cluster_kmeans_v9_features.csv", usecols=["cohort", "cluster_rank", "zmean"]
)
by_tier = features.groupby(["cohort", "cluster_rank"]).zmean
limits = pd.concat(
    [
        by_tier.min().xs(2, level=1).rename("lower"),
        by_tier.max().xs(1, level=1).rename("upper"),
    ],
    axis=1,
)
assert len(limits) == 6 and (limits.lower < limits.upper).all()
limits.to_csv(folder / "overlap.csv")
assign = pd.read_csv(
    RES / "fi_gbtm_assignments.csv",
    usecols=["cohort", "pid", "group"],
    dtype={"pid": str},
)
src = pd.read_csv(
    ROOT / "derived/multicohort_fi_panel_v4.csv",
    usecols=["cohort", "pid", "agey_std", "wave_std", "fi"],
    dtype={"pid": str},
)
src = src[src.agey_std.between(50, 84) & src.fi.notna()].merge(
    assign, on=["cohort", "pid"], how="inner", validate="many_to_one"
)
src["t"] = src.wave_std - src.groupby(["cohort", "pid"]).wave_std.transform("min")
obs = src.groupby(["cohort", "group", "t"]).fi.agg(["mean", "size"]).reset_index()
obs.loc[obs["size"] >= 40].to_csv(folder / "observed.csv", index=False)
src.groupby("cohort").agg(last_wave=("t", "max"), n_people=("pid", "nunique")).to_csv(
    folder / "support.csv"
)

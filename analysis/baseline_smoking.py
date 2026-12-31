"""Link smoking at the first eligible FI interview. No response is borrowed from other waves."""

from functools import lru_cache
from pathlib import Path

import pandas as pd
from settings import RAW

KEY = {"HRS": "hhidpn", "ELSA": "idauniqc", "CHARLS": "ID"}


@lru_cache(None)
def _raw(cohort, root):
    fields = [KEY[cohort], "wave", "smokev", "smoken", "ragender"]
    path = Path(root) / (cohort.lower() + ".csv")
    d = pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=lambda c: c.split(" (")[0].strip() in fields,
        low_memory=False,
    )
    d.columns = [c.split(" (")[0].strip() for c in d.columns]
    d = d.rename(columns={KEY[cohort]: "pid", "wave": "wave_std"})
    for v in ["pid", "wave_std"]:
        d[v] = pd.to_numeric(d[v], errors="raise").astype("int64")
    for v in ["smokev", "smoken"]:
        d[v] = pd.to_numeric(d[v], errors="coerce").where(lambda x: x.isin([0, 1]))
    return d.set_index(["pid", "wave_std"], verify_integrity=True)


def add_smoking(df, raw_root=RAW, id_col="pid", wave_col="wave_std"):
    """Supply one row per woman (or repeated identical baseline waves). Returns a copy.

    Binary indicators for ever and missing are smoking and smoke_missing, with
    never smokers as the reference. For summaries use baseline_ever, current_smoking
    (missing retained) and smoke_matched. Always include both variable indicators.
    """
    out = df.copy()
    if id_col == "pid" and "pid" not in out:
        id_col = "id"
    keys = out[["cohort", id_col, wave_col]].copy().reset_index(drop=True)
    keys.columns = ["cohort", "pid", "wave_std"]
    for k in ["pid", "wave_std"]:
        keys[k] = pd.to_numeric(keys[k], errors="raise")
        if keys[k].isna().any() or (keys[k] % 1 != 0).any():
            raise ValueError("Missing or nonintegral baseline key")
        keys[k] = keys[k].astype("int64")
    if keys.drop_duplicates().duplicated(["cohort", "pid"]).any():
        raise ValueError("Supply only the first eligible wave per person")
    parts = []
    for cohort, g in keys.groupby("cohort", sort=False):
        source = _raw(cohort, raw_root)
        idx = pd.MultiIndex.from_frame(g[["pid", "wave_std"]])
        raw = source.reindex(idx).copy()
        raw.index = g.index
        raw["smoke_matched"] = idx.isin(source.index)
        parts.append(raw)
    link = pd.concat(parts).reindex(keys.index)
    out["smoke_matched"] = link.smoke_matched.to_numpy()
    out["baseline_ever"] = link.smokev.to_numpy()
    out["smoking"] = link.smokev.eq(1).astype(int).to_numpy()
    out["smoke_missing"] = link.smokev.isna().astype(int).to_numpy()
    out["current_smoking"] = link.smoken.to_numpy()
    return out

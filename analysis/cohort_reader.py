"""Read-only cohort panel loader. Extracted from the study's incident_complications_analysis_v1.py. RAW is set by inputs.py."""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(".")
WAVE_YEAR = {
    "ELSA": {
        1: 2002,
        2: 2004,
        3: 2006,
        4: 2008,
        5: 2010,
        6: 2012,
        7: 2014,
        8: 2016,
        9: 2018,
    },
    "CHARLS": {1: 2011, 2: 2013, 3: 2015, 4: 2018, 5: 2020},
    "HRS": {
        5: 2000,
        6: 2002,
        7: 2004,
        8: 2006,
        9: 2008,
        10: 2010,
        11: 2012,
        12: 2014,
        13: 2016,
        14: 2018,
        15: 2020,
    },
}
COHORT_SPECS = {
    "ELSA": {
        "file": "elsa.csv",
        "id": "idauniqc",
        "age": "agey",
        "repro": "elsa",
        "id_width": None,
    },
    "CHARLS": {
        "file": "charls.csv",
        "id": "ID",
        "age": "age",
        "repro": "charls",
        "id_width": 12,
    },
    "HRS": {
        "file": "hrs.csv",
        "id": "hhidpn",
        "age": "ragey_m",
        "repro": "hrs",
        "id_width": 9,
    },
}
OUTCOMES = {
    "incident_diabetes": ("diabetes", "diabetes"),
    "incident_cvd": ("cvd", "cardiovascular disease composite"),
    "incident_stroke": ("stroke", "stroke"),
}


def base_name(column: str) -> str:
    return column.split(" (")[0].strip().lower()


def find_col(columns: list[str], base: str, required: bool = False) -> str | None:
    hits = [c for c in columns if base_name(c) == base.lower()]
    if hits:
        return hits[0]
    if required:
        raise KeyError(f"Required field {base!r} not found")
    return None


def clean_id(series: pd.Series, width: int | None = None) -> pd.Series:
    out = series.astype("string").str.replace(r"\.0+$", "", regex=True).str.strip()
    out = out.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    if width:
        out = out.str.zfill(width)
    return out


def num(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(np.nan, index=index, dtype=float)
    return pd.to_numeric(series, errors="coerce")


def binary(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    return x.where(x.isin([0, 1]))


def load_panel(cohort: str) -> tuple[pd.DataFrame, dict]:
    spec = COHORT_SPECS[cohort]
    path = RAW / spec["file"]
    header = pd.read_csv(path, nrows=0).columns.tolist()
    wanted_bases = [
        spec["id"],
        "wave",
        spec["age"],
        "rabyear",
        "radyear",
        "diabe",
        "hearte",
        "stroke",
        "hibpe",
        "ragender",
        "raedyrs_e",
        "raedyrs",
        "raeduc_c",
        "raeducl",
        "mbmi",
        "bmi",
        "smokev",
        "smoken",
        "hystere",
        "iwstat",
        "mstath",
    ]
    cols = {b: find_col(header, b) for b in wanted_bases}
    usecols = [v for v in cols.values() if v is not None]
    raw = pd.read_csv(
        path, usecols=usecols, dtype={cols[spec["id"]]: "string"}, low_memory=False
    )
    panel = pd.DataFrame(index=raw.index)
    panel["id"] = clean_id(raw[cols[spec["id"]]], spec["id_width"])
    panel["wave"] = num(raw[cols["wave"]], raw.index)
    panel["age"] = num(raw[cols[spec["age"]]], raw.index)
    panel["birth_year"] = num(
        raw[cols["rabyear"]] if cols["rabyear"] else None, raw.index
    )
    panel["death_year"] = num(
        raw[cols["radyear"]] if cols["radyear"] else None, raw.index
    )
    panel["year"] = panel["wave"].map(WAVE_YEAR[cohort])
    panel["diabetes"] = binary(raw[cols["diabe"]])
    panel["heart"] = binary(raw[cols["hearte"]])
    panel["stroke"] = binary(raw[cols["stroke"]])
    panel["cvd"] = np.where(
        panel[["heart", "stroke"]].eq(1).any(axis=1),
        1.0,
        np.where(panel[["heart", "stroke"]].eq(0).all(axis=1), 0.0, np.nan),
    )
    panel["hypertension"] = binary(raw[cols["hibpe"]]) if cols["hibpe"] else np.nan
    edu_col = (
        cols["raedyrs_e"] or cols["raedyrs"] or cols["raeduc_c"] or cols["raeducl"]
    )
    panel["education"] = num(raw[edu_col] if edu_col else None, raw.index)
    panel["education_source"] = base_name(edu_col) if edu_col else "unavailable"
    panel["smoking"] = binary(raw[cols["smoken"]]) if cols["smoken"] else np.nan
    panel["hysterectomy"] = binary(raw[cols["hystere"]]) if cols["hystere"] else np.nan
    panel["cohort"] = cohort
    panel = panel.loc[panel["id"].notna() & panel["age"].between(35, 110)].copy()
    panel = panel.sort_values(["id", "year", "wave"], kind="mergesort")
    panel = panel.drop_duplicates(["id", "wave"], keep="last")
    death_by_id = panel.groupby("id", sort=False)["death_year"].transform("max")
    panel["death_year"] = death_by_id
    panel["age_death"] = panel["death_year"] - panel["birth_year"]
    panel["age_death"] = panel["age_death"].where(panel["age_death"].between(35, 120))
    info = {
        "source_file": str(path),
        "rows": int(len(panel)),
        "people": int(panel["id"].nunique()),
        "death_year_rows": int(panel["death_year"].notna().sum()),
        "death_ids": int(panel.loc[panel["death_year"].notna(), "id"].nunique()),
        "education_source": panel["education_source"].dropna().mode().iat[0]
        if len(panel)
        else "",
        "columns": cols,
    }
    return panel, info

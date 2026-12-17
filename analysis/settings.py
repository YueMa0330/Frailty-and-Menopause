"""Resolve input directories only for the licensed workflow."""

import os
from pathlib import Path

ROOT = Path(os.environ["MENOPAUSE_ROOT"])
RAW = Path(os.environ["SMOKING_RAW_ROOT"])
RES = ROOT / "submission/release_v9/results"
OUT = Path(os.environ["STUDY_OUTPUT"])
ARCHIVE = Path(__file__).resolve().parents[1] / "aggregates"
for path in [
    "fi",
    "link",
    "trajectory",
    "cvd",
    "pattern",
    "psurv",
    "rmst",
    "diagnostics",
    "profiles",
]:
    (OUT / path).mkdir(parents=True, exist_ok=True)

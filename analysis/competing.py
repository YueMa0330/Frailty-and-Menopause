"""Construct the interview panel in temporary storage for R."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from inputs import C, pd, source

rfile = Path(__file__).with_name("competing_risks.R")
runner = os.environ.get("RSCRIPT") or shutil.which("Rscript")
if not runner:
    raise SystemExit("Set RSCRIPT to your Rscript executable.")
with tempfile.TemporaryDirectory() as td:
    t = Path(td) / "input.csv"
    z = pd.concat([source(c)[0] for c in C])
    assert z.year.notna().all()
    z.rename(columns={"pid": "id"})[
        ["cohort", "id", "wave", "year", "death_year", "heart", "stroke", "diabetes"]
    ].to_csv(t, index=False)
    subprocess.run([runner, "--vanilla", str(rfile), str(t)], check=True)

"""Rebuild the manuscript displays, check private inputs or rerun the analyses."""

from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "aggregates"
STEPS = [
    "baseline_fi",
    "observed",
    "auc",
    "concordance",
    "cluster_diagnostics",
    "deficits",
    "profile_summaries",
    "audit_sources",
    "models",
    "survival_models",
    "patterns",
    "competing",
    "cutoff_benchmarks",
    "nested_models",
]


def preflight(env):
    missing = [
        var for var in ("MENOPAUSE_ROOT", "SMOKING_RAW_ROOT") if not env.get(var)
    ]
    if missing:
        raise SystemExit(
            "Set " + ", ".join(missing) + " as described in docs/DATA_ACCESS.md."
        )
    spec = json.loads((ROOT / "docs/input_columns.json").read_text(encoding="utf-8"))
    errors = []
    for filename, fields in spec.items():
        f = Path(filename)
        path = (
            Path(env["SMOKING_RAW_ROOT"]) / f.name
            if f.parts[0] == "waves"
            else Path(env["MENOPAUSE_ROOT"]) / f
        )
        if not path.is_file():
            errors.append("Missing file " + filename)
            continue
        with (gzip.open if f.suffix == ".gz" else open)(
            path, "rt", encoding="utf-8-sig", newline=""
        ) as handle:
            cols = next(csv.reader(handle), [])
        if f.parts[0] == "waves":
            cols = [c.split(" (")[0].strip() for c in cols]
        absent = set(fields) - set(cols)
        if absent:
            errors.append(filename + " missing " + ", ".join(sorted(absent)))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked names and column headers for {len(spec)} input files.")
    runner = env.get("RSCRIPT") or shutil.which("Rscript")
    if not runner:
        raise SystemExit("Add Rscript to PATH or set RSCRIPT to its executable.")
    subprocess.run(
        [runner, "--vanilla", str(ROOT / "checks/check_R.R")], check=True, env=env
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import scipy, statsmodels.api, patsy, lifelines, sklearn, diptest, threadpoolctl, matplotlib, pymupdf, PIL",
        ],
        env=env,
        check=True,
    )


def launch(folder, name, env):
    print(f"Running {folder}/{name}.py", flush=True)
    subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(ROOT / folder / (name + ".py"))],
        env=env,
        check=True,
        cwd=ROOT,
    )


def check_outputs(out, tables_only):
    reference = json.loads((ROOT / "checks/tables.json").read_text("utf-8"))
    cells = 0
    changed = []
    for key, expected in reference.items():
        with (out / "tables" / f"Table_{key}.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            rows = list(csv.reader(f))
        cells += sum(map(len, rows))
        digest = hashlib.sha256(
            json.dumps(rows, ensure_ascii=False).encode()
        ).hexdigest()
        if digest != expected:
            changed.append(key)
    if changed:
        raise SystemExit("Review differences in tables " + ", ".join(changed))
    print(f"All {len(reference)} tables matched the reference ({cells:,} cells).")
    if tables_only:
        return
    import xml.etree.ElementTree as ET
    import pymupdf
    from PIL import Image

    stems = ["Fig" + str(i) for i in range(1, 8)] + [
        "FigS" + str(i) for i in range(1, 8)
    ]
    for name in stems:
        base = out / "figures" / name
        with Image.open(base.with_suffix(".png")) as im:
            assert min(im.info["dpi"]) > 599 and min(im.size) > 1000, name
            im.verify()
        with pymupdf.open(base.with_suffix(".pdf")) as doc:
            assert len(doc) == 1 and len(doc[0].get_text()) > 60, name
        assert ET.parse(base.with_suffix(".svg")).findall(".//{*}text"), name
    print("Checked 14 figures in PNG, PDF and SVG formats.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O so all analysis checks remain enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["public", "check-inputs", "refit", "report"],
        nargs="?",
        default="public",
        help="report renders results from a completed refit",
    )
    parser.add_argument("--tables-only", action="store_true", help="skip figures")
    parser.add_argument(
        "--start-at",
        choices=STEPS,
        help="resume refit from this script after fixing a failed run",
    )
    args = parser.parse_args()
    if args.command != "refit" and args.start_at:
        parser.error("--start-at is only for refit")
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    start = time.monotonic()
    out = ROOT / "outputs" / ("public" if args.command == "public" else "refit")
    refit = ROOT / "outputs/refit/estimates"
    env.update(
        STUDY_OUTPUT=str(refit),
        DISPLAY_INPUT=str(ARCHIVE if args.command == "public" else refit),
        DISPLAY_OUTPUT=str(out),
    )
    if args.command in ("check-inputs", "refit"):
        for k in ["MENOPAUSE_ROOT", "SMOKING_RAW_ROOT", "RSCRIPT"]:
            if env.get(k):
                env[k] = str(Path(env[k]).expanduser().resolve())
        preflight(env)
        if args.command == "check-inputs":
            return
        for name in STEPS[STEPS.index(args.start_at) if args.start_at else 0 :]:
            launch("analysis", name, env)
    if args.command != "public":
        launch("checks", "compare", env)
    launch("display", "tables", env)
    if not args.tables_only:
        for name in ["figures", "plots", "survival", "benchmarks"]:
            launch("display", name, env)
    check_outputs(out, args.tables_only)
    print(f"Finished in {time.monotonic() - start:.1f} s. See {out.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()

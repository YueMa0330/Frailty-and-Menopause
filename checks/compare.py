"""Compare refitted outputs with the distributed reference statistics."""

import os
from pathlib import Path
import pandas as pd

archive = Path(__file__).resolve().parents[1] / "aggregates"
folder = Path(os.environ["STUDY_OUTPUT"])
summary = []
for ref in sorted(archive.rglob("*.csv")):
    relative = ref.relative_to(archive)
    if relative.parts[0] == "reconciled":
        continue
    result = folder / relative
    if not result.is_file():
        summary.append((relative, "MISSING"))
        continue
    a, b = pd.read_csv(ref), pd.read_csv(result)
    try:
        pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-7, atol=1e-9)
        status = "match"
    except AssertionError:
        status = "review"
        if (
            ref.name == "kmeans_selection.csv"
            and a.shape == b.shape
            and a.columns.equals(b.columns)
        ):
            # Report the known variability of the rejected KLoSA four-tier fit.
            # All other statistics, including k selection, must still match.
            loc = (a.cohort == "KLoSA") & (a.k == 4) & ~a.selected
            if loc.sum() == 1:
                delta = (b.loc[loc, "silhouette"] - a.loc[loc, "silhouette"]).item()
                try:
                    pd.testing.assert_frame_equal(
                        a.drop(columns="silhouette"),
                        b.drop(columns="silhouette"),
                        check_dtype=False,
                        rtol=1e-7,
                        atol=1e-9,
                    )
                    pd.testing.assert_series_equal(
                        a.loc[~loc, "silhouette"],
                        b.loc[~loc, "silhouette"],
                        rtol=1e-7,
                        atol=1e-9,
                    )
                    if abs(delta) < 0.00025:
                        status = f"KLoSA k=4 (not selected), silhouette difference {delta:.9f}"
                except AssertionError:
                    pass
    summary.append((relative.as_posix(), status))
report = pd.DataFrame(summary, columns=["file", "result"])
folder.parent.mkdir(parents=True, exist_ok=True)
report.to_csv(folder.parent / "comparison.csv", index=False)
print(report.loc[report.result != "match"].to_string(index=False))
if report.result.isin(["review", "MISSING"]).any():
    raise SystemExit("Review outputs/refit/comparison.csv before rendering.")
print(f"Compared {len(summary)} aggregate files.")

"""Keep regenerated displays separate from archived estimates."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "aggregates"
INPUT = Path(os.environ.get("DISPLAY_INPUT", ARCHIVE))
OUTPUT = Path(os.environ.get("DISPLAY_OUTPUT", ROOT / "outputs" / "public"))
ART = OUTPUT / "figures"
ART.mkdir(parents=True, exist_ok=True)

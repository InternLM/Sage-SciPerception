"""Configure import paths for real-XTuner integration tests under trainkit/tests_xtuner/."""

from pathlib import Path
import sys

TRAINKIT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINKIT_DIR.parent
for entry in (str(TRAINKIT_DIR / "tests"), str(REPO_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

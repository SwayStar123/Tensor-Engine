"""The pre-registered propagation snapshot and its frontier / other key split, shared by the prereg test files."""
import json
from pathlib import Path

from tests import propagation_cases as P

PATH = Path(__file__).parent / "golden" / "propagation_preregistered.json"
DATA = json.loads(PATH.read_text())
OLD, DERIVED = DATA["old"], DATA["derived"]
FRONTIER_KEYS = [key for key in sorted(DERIVED) if key.rsplit("/", 1)[0] in P.FRONTIER]
CASE_KEYS = [key for key in sorted(DERIVED) if key not in FRONTIER_KEYS]

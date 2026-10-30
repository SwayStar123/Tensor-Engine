"""The pre-registered propagation snapshot and the frozen-prediction check, shared by the prereg test files.

The frontier keys derive for minutes each, so their frozen-prediction test runs in the frontier replica files, on the
derivation they cache (`tests/frontier_replicas_shared.py`); `test_propagation_prereg.py` checks the other keys."""
import json
from pathlib import Path

from tensor_engine import Assumptions
from tests import propagation_cases as P

PATH = Path(__file__).parent / "golden" / "propagation_preregistered.json"
DATA = json.loads(PATH.read_text())
OLD, DERIVED = DATA["old"], DATA["derived"]
FRONTIER_KEYS = [key for key in sorted(DERIVED) if key.rsplit("/", 1)[0] in P.FRONTIER]
CASE_KEYS = [key for key in sorted(DERIVED) if key not in FRONTIER_KEYS]


def check_derived_frozen(key):
    name, opt = key.rsplit("/", 1)
    case = {c.name: c for c in P.CASES}[name]
    got = P.snapshot(case.build(), P.OPTIMIZERS[opt], Assumptions(**case.assumptions))
    assert got == DERIVED[key]["engine"]

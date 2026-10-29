"""The pre-registered propagation snapshot and the frozen-prediction check, shared by `tests/test_propagation_prereg*.py`
(the frontier keys, whose derivations take minutes each, run in their own files)."""
import json
from pathlib import Path

from tensor_engine import Assumptions
from tests import propagation_cases as P

PATH = Path(__file__).parent / "golden" / "propagation_preregistered.json"
DATA = json.loads(PATH.read_text())
OLD, DERIVED = DATA["old"], DATA["derived"]
FRONTIER_FROZEN = {f"{model}/{opt}" for model in P.FRONTIER for opt in ("adam", "muon")}


def check_derived_frozen(key):
    name, opt = key.rsplit("/", 1)
    cases = {c.name: c for c in P.CASES}
    if name in cases:
        case = cases[name]
        graph, optimizer = case.build(), P.OPTIMIZERS[opt]
        got = P.snapshot(graph, optimizer, Assumptions(**case.assumptions))
    else:
        got = P.snapshot(P.frontier_graph(name), P.OPTIMIZERS[opt], None, ())
    assert got == DERIVED[key]["engine"]

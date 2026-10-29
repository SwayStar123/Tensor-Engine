"""The pre-registered propagation snapshot and the frozen-prediction check, shared by `tests/test_propagation_prereg*.py`.

The frontier keys derive for minutes each and `--dist loadfile` runs a file on one worker, so they are split over files:
`shard` assigns a key to its file (`SHARDS` by model; anything unlisted runs in `test_propagation_prereg.py`) and
`define_frozen_test` defines each file's frozen-prediction test over the keys assigned to it."""
import json
from pathlib import Path

import pytest

from tensor_engine import Assumptions
from tests import propagation_cases as P

PATH = Path(__file__).parent / "golden" / "propagation_preregistered.json"
DATA = json.loads(PATH.read_text())
OLD, DERIVED = DATA["old"], DATA["derived"]
SHARDS = {"deepseek_v4": "deepseek_v4", "deepseek_v41": "deepseek_v41", "kimi_k3": "kimi_k3",
          "kimi_k3_residual": "kimi_k3"}


def shard(key):
    return SHARDS.get(key.rsplit("/", 1)[0], "main")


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


def define_frozen_test(namespace, name):
    """Define in the test module ``namespace`` the frozen-prediction test over the keys `shard` assigns to ``name``."""
    keys = [key for key in sorted(DERIVED) if shard(key) == name]

    def test_derived_predictions_are_frozen(key):
        check_derived_frozen(key)

    namespace[test_derived_predictions_are_frozen.__name__] = pytest.mark.slow(
        pytest.mark.parametrize("key", keys)(test_derived_predictions_are_frozen))

"""The shared default grid cases (`tests.derivation_grid.default_case`) are what their readers would derive: in another
interpreter, on a graph already derived for the other optimizers, and unchanged by another reader."""
import copy
import os
import pickle
import subprocess
import sys

import pytest

from tests import disk_cache
from tests.child_process import REPO, child_env
from tests.derivation_grid import GRAPHS, OPTIMIZERS, DefaultCase, derived_case
from tests.prebuild import default_derivation_case

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_a_shared_case_equals_a_fresh_derivation_in_another_process",
    "test_deriving_the_optimizers_in_turn_on_one_graph_equals_fresh_graphs",
})


def _differing(case: DefaultCase, other: DefaultCase) -> list[str]:
    return [field for field in DefaultCase._fields if getattr(case, field) != getattr(other, field)]


@pytest.mark.parametrize("name, optimizer", [(name, optimizer) for name in GRAPHS for optimizer in OPTIMIZERS])
def test_a_shared_case_equals_a_fresh_derivation_in_another_process(name, optimizer, default_derivation_case,
                                                                    tmp_path):
    # the build runs at this process' seed (randomised when unset); this one at another
    seed = "1" if os.environ.get("PYTHONHASHSEED") == "0" else "0"
    out = tmp_path / "case.pickle"
    done = subprocess.run([sys.executable, "-c", "import sys\nfrom pathlib import Path\n"
                           "from tests.derivation_grid import build_default_case\n"
                           "Path(sys.argv[3]).write_bytes(build_default_case(sys.argv[1], sys.argv[2]))\n",
                           name, optimizer, str(out)], cwd=REPO, capture_output=True, text=True,
                          env=child_env(PYTHONHASHSEED=seed))
    assert done.returncode == 0, done.stderr
    assert not _differing(pickle.loads(out.read_bytes()), default_derivation_case(name, optimizer))


def test_a_readers_copy_is_its_own(default_derivation_case):
    first = default_derivation_case("mlp2_relu", "sgd")
    kept = copy.deepcopy(first)
    next(iter(first.rules.values())).param = "mutated"     # in place: a copy sharing the rules fails too
    first.rules.clear()
    assert default_derivation_case("mlp2_relu", "sgd") == kept


def test_a_readers_patch_does_not_reach_the_build(monkeypatch, tmp_path, default_derivation_case):
    """The first-order patch changes this case's rules (`test_rule_findings_grid.CHANGES`), not its shared build's."""
    from tests.test_rule_findings import _first_order

    clean = default_derivation_case("deep_normalized_logit", "adam")
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)       # the entry is built now, under the patch
    _first_order(monkeypatch)
    assert not _differing(default_derivation_case("deep_normalized_logit", "adam"), clean)


@pytest.mark.parametrize("name", list(GRAPHS))
def test_deriving_the_optimizers_in_turn_on_one_graph_equals_fresh_graphs(name, default_derivation_case):
    """`test_rule_findings_grid._grid` derives them on one graph, the shared cases each on a fresh one."""
    graph = GRAPHS[name]()
    for optimizer in OPTIMIZERS:
        assert not _differing(derived_case(graph, name, optimizer), default_derivation_case(name, optimizer)), optimizer

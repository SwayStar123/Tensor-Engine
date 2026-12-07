"""The per-change selection's keying (`tools/code_units.py`, `tools/dep_map_derive.py`, `tests/derive_cache.py`): a
change reaches the units that hold it and no others, an outcome digest moves exactly when what a test can read moves,
and a derivation made after a monkeypatch is neither replayed nor shared."""
import contextlib
import functools
import os
import pickle
import subprocess
import sys
import warnings
from fractions import Fraction

import pytest

from tensor_engine import ADAM, derive_for, solve
from tensor_engine.model_zoo.models import mlp
from tests import derive_cache, disk_cache
from tests.child_process import REPO
from tools import code_units, dep_map_derive

MODULE = '''"""doc"""
import os
LIMIT = 3


def helper(x):
    return x + LIMIT


@register
def rule(x):
    """a rule"""
    return helper(x)


class Box:
    size = 1

    def area(self):
        return self.size ** 2
'''


def edited(old, new, source=MODULE):
    assert source.count(old) == 1
    return source.replace(old, new)


def changed(new, old=MODULE, star=False):
    """(whether the skeleton moved, the units whose digest moved)."""
    (s0, u0), (s1, u1) = code_units.units(old, star), code_units.units(new, star)
    return s0 != s1, {unit for unit in u0.keys() | u1.keys() if u0.get(unit) != u1.get(unit)}


def test_a_body_edit_moves_only_its_unit():
    assert changed(edited("return x + LIMIT", "return LIMIT + x")) == (False, {"helper"})
    assert changed(edited("return self.size ** 2", "return self.size * self.size")) == (False, {"Box.area"})


def test_what_an_import_runs_moves_the_skeleton():
    assert changed(edited("LIMIT = 3", "LIMIT = 4")) == (True, set())
    assert changed(edited("    size = 1", "    size = 2")) == (True, set())
    assert changed(edited("def rule(x):", "def rule(x, y=0):"))[0]     # a decorated function's signature
    assert changed(edited('"""a rule"""', '"""the rule"""'))[0]        # and docstring


def test_a_new_undecorated_function_moves_no_unit_read_before():
    assert changed(MODULE + "\n\ndef added():\n    return 1\n") == (False, {"added"})


def test_a_new_function_moves_the_skeleton_where_the_namespace_is_read():
    assert changed(MODULE + "\n\ndef added():\n    return 1\n", star=True)[0]
    reads = MODULE + "\n__all__ = sorted(globals())\n"
    assert changed(reads + "\n\ndef added():\n    return 1\n", reads)[0]
    shadowing = MODULE + "\nhelper = None\n"
    assert changed(edited("return x + LIMIT", "return x", shadowing), shadowing)[0] is False
    assert code_units.units(shadowing)[0] != code_units.units(edited("def helper(x):", "def helper(x, y=1):",
                                                                      shadowing))[0]


def test_a_function_under_a_block_is_a_unit_and_one_read_on_import_stays_in_the_skeleton():
    nested = MODULE + "\nfor _ in ():\n    def looped():\n        return 1\n" + \
        "\n\nclass Gated:\n    if LIMIT:\n        def gated(self):\n            return 2\n"
    assert changed(edited("return 1", "return 3", nested), nested) == (False, {"looped"})
    assert changed(edited("return 2", "return 4", nested), nested) == (False, {"Gated.gated"})
    read = MODULE + "\nHELP = helper.__name__\n"
    assert changed(edited("def helper(x):", "def helper(y):", read), read)[0]


def test_a_code_object_belongs_to_its_enclosing_definition():
    assert code_units.unit_of("Box.area.<locals>.<lambda>") == "Box.area"
    assert code_units.unit_of("<lambda>") is None and code_units.unit_of("Box.<listcomp>") is None


def test_a_binding_digest_moves_with_its_statement_only():
    assert code_units.binding(MODULE, "helper") != code_units.binding(edited("x + LIMIT", "x - LIMIT"), "helper")
    assert code_units.binding(MODULE, "LIMIT") == code_units.binding(edited("x + LIMIT", "x - LIMIT"), "LIMIT")


class Cached:
    def __init__(self, items):
        self.items = items

    @functools.cached_property
    def total(self):
        return sum(self.items)


class Identity:
    """Hashed by identity: a set of these iterates by address."""

    def __init__(self, name, peer=None):
        self.name, self.peer = name, peer


def digest(value):
    return dep_map_derive.outcome_digest(False, value, (), {})


def test_the_digest_is_blind_to_sharing_and_lazy_caches():
    shared = [Fraction(1, 3)]
    assert digest((shared, shared)) == digest(([Fraction(1, 3)], [Fraction(1, 3)]))
    warm = Cached([1, 2])
    assert warm.total == 3
    assert digest(warm) == digest(Cached([1, 2])) != digest(Cached([1, 3]))


def test_a_recorded_call_drops_its_lazy_caches_so_a_later_read_recomputes_them():
    warm, memo = Cached([1, 2]), solve.IdMemo({1: "kept by id"})
    assert warm.total == 3
    dep_map_derive.outcome_digest(False, (warm, memo), (), {}, drop=True)
    assert "total" not in vars(warm) and not memo


def test_the_digest_reads_what_a_function_closes_over():
    def closing(value):
        return lambda: value
    assert digest(closing(1)) == digest(closing(1)) != digest(closing(2))
    restored = pickle.loads(dep_map_derive.encode(closing(2)))
    assert digest(restored) == digest(closing(2)) != digest(closing(1))


def test_the_digest_reads_a_set_in_no_particular_order_but_reads_its_items():
    a, b = Identity("a"), Identity("b")
    a.peer, b.peer = b, a       # a cycle through the set's items
    other_a, other_b = Identity("a"), Identity("b")
    other_a.peer, other_b.peer = other_b, other_a
    assert digest({a, b}) == digest({other_b, other_a})
    other_b.name = "c"
    assert digest({a, b}) != digest({other_a, other_b})


def test_a_placeholder_digests_as_the_function_it_stands_for():
    local = lambda x: x     # noqa: E731
    restored = pickle.loads(dep_map_derive.encode(local))
    assert isinstance(restored, dep_map_derive.Placeholder)
    assert digest(local) == digest(restored)
    with pytest.raises(dep_map_derive.PlaceholderCalled):
        restored(1)


def test_a_replay_in_a_fresh_process_reproduces_the_derivation_outcome():
    graph = mlp()
    blob = dep_map_derive.encode(("tensor_engine.solve", "derive_for", (graph, ADAM), {}))
    recorded = dep_map_derive.outcome_digest(False, derive_for(graph, ADAM), (graph, ADAM), {})
    code = "import sys; from tools import dep_map_derive as d; print(d.call(bytes.fromhex(sys.stdin.read())))"
    done = subprocess.run([sys.executable, "-c", code], input=blob.hex(), capture_output=True, text=True, check=True,
                          cwd=REPO, env={**os.environ, "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "0")})
    assert done.stdout.strip() == recorded


def test_a_monkeypatch_leaves_the_engine_not_pristine_but_a_library_rewrap_does_not(monkeypatch):
    pristine = dep_map_derive.Pristine()
    pristine.note()
    assert pristine.intact()
    monkeypatch.setattr(solve.Derivation, "settled", property(lambda self: True))
    assert not pristine.intact()
    monkeypatch.undo()
    assert pristine.intact()
    monkeypatch.setattr(solve, "derive_for", contextlib.contextmanager(solve.derive_for))    # a stdlib wrapper
    assert pristine.intact()
    monkeypatch.setattr(solve, "derive_for", functools.wraps(solve.derive_for)(lambda *args, **kwargs: None))
    assert not pristine.intact()     # a wrapper defined in the repository is a test's spy


def test_an_engine_container_patched_in_place_or_a_name_added_leaves_the_engine_not_pristine(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    pristine = derive_cache.pristine      # the run's, watching the run's patchers
    assert pristine.intact()
    with monkeypatch.context() as patched:
        patched.setitem(ACTIVATIONS, "silu", ACTIVATIONS["relu"])
        assert not pristine.intact()
    assert pristine.intact()
    with monkeypatch.context() as patched:
        patched.setattr(solve, "hook_read_by_getattr", object(), raising=False)
        assert not pristine.intact()
    assert pristine.intact()


def test_the_run_shares_a_derivation_and_binds_what_it_shares_to_the_callers_arguments(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    graph = mlp()
    shared = derive_cache.wrap(getattr(solve.derive_for, "__wrapped__", solve.derive_for))
    computed = shared(graph, ADAM)
    assert len(list((tmp_path / "derive_cache").glob("*.pkl"))) == 1
    again = shared(graph, ADAM)
    assert again is not computed
    assert dep_map_derive.outcome_digest(False, again, (graph, ADAM), {}) == dep_map_derive.outcome_digest(
        False, computed, (graph, ADAM), {})
    assert (again.graph is graph) == (computed.graph is graph)


def test_a_derivation_made_after_a_monkeypatch_is_not_shared(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    shared = derive_cache.wrap(getattr(solve.derive_for, "__wrapped__", solve.derive_for))
    monkeypatch.setattr(solve.Derivation, "settled", property(lambda self: True))
    shared(mlp(), ADAM)
    assert not list((tmp_path / "derive_cache").glob("*.pkl"))


def warning_original(graph, optimizer):
    warnings.warn("a derivation's warning", UserWarning)
    return derive_for(graph, optimizer)


def test_a_derivation_that_warns_is_not_shared_and_its_warning_still_reaches_the_caller(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    with pytest.warns(UserWarning, match="a derivation's warning"):
        derive_cache.wrap(warning_original)(mlp(), ADAM)
    assert not list((tmp_path / "derive_cache").glob("*.pkl"))

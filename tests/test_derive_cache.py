"""`tests/derive_cache.py`: a derivation made after a monkeypatch, under an observer or one that warns is not shared,
and a shared one is bound to the caller's arguments."""
import contextlib
import dataclasses
import functools
import importlib.util
import io
import sys
import warnings

import pytest

import tensor_engine
from tensor_engine import ADAM, SGD, derive_for, solve
from tensor_engine.defn import memo
from tensor_engine.exponents import _counter, search_budget
from tensor_engine.rulelang.semantics import record_branches
from tensor_engine.model_zoo.models import mlp
from tests import derive_cache, disk_cache


def test_a_monkeypatch_leaves_the_engine_not_pristine_but_a_library_rewrap_does_not(monkeypatch):
    pristine = derive_cache.Pristine()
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


def test_a_mock_patch_adding_an_inherited_method_to_an_engine_class_leaves_the_engine_not_pristine():
    from unittest import mock
    from tensor_engine.primitives.feature_reduce import FeatureReduce
    pristine = derive_cache.pristine
    assert pristine.intact() and "init_parity" not in vars(FeatureReduce)
    with mock.patch.object(FeatureReduce, "init_parity", lambda self, op, xs, sweep: xs[0]):
        assert not pristine.intact()
    assert pristine.intact()


def test_an_engine_instance_patched_by_attribute_or_through_its_dict_leaves_the_engine_not_pristine(monkeypatch):
    from tensor_engine.primitives import of
    primitive = of(mlp().ops[0])      # a registered rule object: its methods are engine state
    pristine = derive_cache.pristine
    assert pristine.intact()
    with monkeypatch.context() as patched:
        patched.setitem(vars(primitive), "gradient_support", lambda op: None)
        assert not pristine.intact()
    assert pristine.intact()
    with monkeypatch.context() as patched:
        patched.setattr(primitive, "gradient_support", lambda op: None)
        assert not pristine.intact()
    assert pristine.intact()


@contextlib.contextmanager
def _late_module(folder, name: str):
    """A module ``tensor_engine.<name>`` importable from ``folder`` (``VALUE = 1``), gone again on exit."""
    (folder / f"{name}.py").write_text("VALUE = 1\n")
    full = f"{tensor_engine.__name__}.{name}"
    tensor_engine.__path__.append(str(folder))
    try:
        yield full
    finally:
        tensor_engine.__path__.remove(str(folder))
        sys.modules.pop(full, None)
        derive_cache.pristine.seen.pop(full, None)
        vars(tensor_engine).pop(name, None)


def test_an_engine_module_imported_late_is_snapshotted_as_its_code_ran_and_one_loaded_around_the_finder_is_not_pristine(
        tmp_path):
    pristine = derive_cache.pristine
    assert pristine.intact()
    with _late_module(tmp_path, "late_probe") as name:
        module = importlib.import_module(name)
        assert pristine.seen[name]["VALUE"] == 1
        assert pristine.intact()
        module.VALUE = 2
        assert not pristine.intact()
    with _late_module(tmp_path, "bypass_probe") as name:
        spec = importlib.util.spec_from_file_location(name, tmp_path / "bypass_probe.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
        assert not pristine.intact()
    assert pristine.intact()


def test_a_memo_the_engine_rebuilds_after_an_undone_patch_leaves_the_engine_pristine(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.primitives import act
    pristine = derive_cache.pristine
    with monkeypatch.context() as patched:
        patched.setitem(ACTIVATIONS, "silu", ACTIVATIONS["relu"])
        act._registered()
    act._registered()       # the registry's memo, rebuilt to equal but new objects
    assert pristine.intact()


def test_an_observer_or_an_open_budget_leaves_the_engine_not_pristine_but_an_open_fact_memo_does_not():
    pristine = derive_cache.pristine
    _counter()        # the step meter a derive sets and keeps
    assert pristine.intact()
    with memo.scope():      # the memo of pure facts `validate.conformance` opens
        assert pristine.intact()
    with solve.solve_log():
        assert not pristine.intact()
    with search_budget(10):
        assert not pristine.intact()
    with record_branches():
        assert not pristine.intact()
    sys.setprofile(lambda *args: None)
    try:
        assert not pristine.intact()
    finally:
        sys.setprofile(None)
    assert pristine.intact()


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="sys.monitoring is Python 3.12+")
def test_a_monitoring_tool_leaves_the_engine_not_pristine():
    pristine = derive_cache.pristine
    tool = next(t for t in range(6) if sys.monitoring.get_tool(t) is None)
    sys.monitoring.use_tool_id(tool, "watch")
    try:
        assert not pristine.intact()
    finally:
        sys.monitoring.free_tool_id(tool)
    assert pristine.intact()


def exponents(derivation):
    """Its results, each parameter by name."""
    params = {name: dataclasses.replace(r, param=r.param.name) for name, r in derivation.params.items()}
    return params, derivation.forward, derivation.delta, derivation.own, derivation.grad


def test_the_run_shares_a_derivation_and_binds_what_it_shares_to_the_callers_arguments(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    graph = mlp()
    key = derive_cache.encode_plain(graph)
    shared = derive_cache.wrap(getattr(solve.derive_for, "__wrapped__", solve.derive_for))
    computed = shared(graph, ADAM)
    assert len(list((tmp_path / "derive_cache" / derive_cache.run[0]).glob("*.pkl"))) == 1
    again = shared(graph, ADAM)
    assert again is not computed
    assert exponents(again) == exponents(computed)
    assert derive_cache.encode_plain(graph) == key and again.graph is not graph


STATED = ("assumed", "stated", "param_stated", "op_stated", "issues", "unsound", "violations", "certification")


def test_a_derivation_made_in_an_open_fact_memo_is_shared_and_equals_a_fresh_one(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    original = getattr(solve.derive_for, "__wrapped__", solve.derive_for)
    shared = derive_cache.wrap(original)
    fresh, graph = original(mlp(), ADAM), mlp()
    with memo.scope():
        original(graph, SGD)       # the memo holds the graph's facts
        made = shared(graph, ADAM)
    assert len(list((tmp_path / "derive_cache" / derive_cache.run[0]).glob("*.pkl"))) == 1
    for found in (made, shared(mlp(), ADAM)):
        assert exponents(found) == exponents(fresh)
        assert [repr(getattr(found, part)) for part in STATED] == [repr(getattr(fresh, part)) for part in STATED]


def test_a_derivation_made_after_a_monkeypatch_is_not_shared(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    shared = derive_cache.wrap(getattr(solve.derive_for, "__wrapped__", solve.derive_for))
    monkeypatch.setattr(solve.Derivation, "settled", property(lambda self: True))
    shared(mlp(), ADAM)
    assert not list((tmp_path / "derive_cache" / derive_cache.run[0]).glob("*.pkl"))


def warning_original(graph, optimizer):
    warnings.warn("a derivation's warning", UserWarning)
    return derive_for(graph, optimizer)


def test_a_derivation_that_warns_is_not_shared_and_its_warning_still_reaches_the_caller(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    with pytest.warns(UserWarning, match="a derivation's warning"):
        derive_cache.wrap(warning_original)(mlp(), ADAM)
    assert not list((tmp_path / "derive_cache" / derive_cache.run[0]).glob("*.pkl"))


class _Memoed:
    def __init__(self, value):
        self.value = value

    @functools.cached_property
    def doubled(self):
        return 2 * self.value

    @functools.cached_property
    def pair(self):
        return [self.value, self.value]


def memo_of(held):
    return held.pair


def test_a_filled_memo_is_no_edit_of_its_object_but_a_changed_field_is():
    """The first Adam derivation of a process fills its transforms' memos: the call must still be shared."""
    plain = derive_cache.encode_plain(_Memoed(1))
    read = _Memoed(1)
    assert read.doubled == 2
    assert derive_cache.encode_plain(read) == plain
    read.value = 3
    assert derive_cache.encode_plain(read) != plain


def test_a_result_held_by_a_filled_memo_loads_for_a_caller_whose_memo_is_unfilled(tmp_path, monkeypatch):
    """A shared result is never bound to the caller through a memo: an equal key need not have it filled."""
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    shared = derive_cache.wrap(memo_of)
    assert shared(_Memoed(1)) == [1, 1]
    assert len(list((tmp_path / "derive_cache" / derive_cache.run[0]).glob("*.pkl"))) == 1
    fresh = _Memoed(1)
    assert shared(fresh) == [1, 1]
    assert "pair" not in vars(fresh)


class _Held:
    """Its pickle drops ``held`` (a memo of a reading, as `Graph.geometry_memo`)."""

    def __init__(self, value):
        self.value, self.held = value, None

    def __getstate__(self):
        return {**vars(self), "held": None}


def held_of(argument):
    argument.held = argument.held or [argument.value]
    return argument.held


def test_a_result_held_by_a_field_the_key_drops_loads_for_a_caller_without_it(tmp_path, monkeypatch):
    """A shared result is never bound to the caller through a field its pickle drops: an equal key need not hold it."""
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    shared = derive_cache.wrap(held_of)
    assert shared(_Held(1)) == [1]
    assert len(list((tmp_path / "derive_cache" / derive_cache.run[0]).glob("*.pkl"))) == 1
    fresh = _Held(1)
    assert shared(fresh) == [1]
    assert fresh.held is None


def test_a_result_naming_a_global_of_an_engine_module_the_reader_has_not_imported_loads(tmp_path, monkeypatch):
    """A worker that loads a shared result runs none of the lazy imports that made it (`torch_ops`)."""
    from tensor_engine import torch_ops
    path = tmp_path / "shared.pkl"
    derive_cache.store(path, False, [torch_ops.ACTIVATIONS], ())
    assert path.exists()
    monkeypatch.setattr(tensor_engine, "torch_ops", torch_ops)
    monkeypatch.delitem(sys.modules, "tensor_engine.torch_ops")
    _, loaded = derive_cache._Bound(io.BytesIO(path.read_bytes()), ()).load()
    assert loaded[0] is sys.modules["tensor_engine.torch_ops"].ACTIVATIONS

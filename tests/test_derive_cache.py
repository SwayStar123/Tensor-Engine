"""`tests/derive_cache.py`: a derivation made under an observer, a patch it reads or one that warns is not shared, one
made under a patch it does not read is, and a shared one is bound to the caller's arguments."""
import contextlib
import dataclasses
import functools
import io
import pickle
import sys
import warnings

import pytest

import tensor_engine
from tensor_engine import ADAM, derive_for, solve
from tensor_engine.defn import memo
from tensor_engine.exponents import _counter, search_budget
from tensor_engine.rulelang.semantics import record_branches
from tensor_engine.model_zoo.models import mlp
from tests import derive_cache, disk_cache


def test_a_monkeypatch_leaves_the_engine_not_pristine_but_a_library_rewrap_does_not(monkeypatch):
    pristine = derive_cache.Pristine()
    pristine.note()
    assert pristine.patches() == ()
    monkeypatch.setattr(solve.Derivation, "settled", property(lambda self: True))
    assert pristine.patches() != ()
    (patch,) = derive_cache.pristine.patches()       # the run's, watching the run's patchers
    assert (patch.module, patch.owner, patch.name) == ("tensor_engine.solve", "Derivation", "settled")
    monkeypatch.undo()
    assert pristine.patches() == ()
    monkeypatch.setattr(solve, "derive_for", contextlib.contextmanager(solve.derive_for))    # a stdlib wrapper
    assert pristine.patches() == ()
    monkeypatch.setattr(solve, "derive_for", functools.wraps(solve.derive_for)(lambda *args, **kwargs: None))
    assert pristine.patches() != ()     # a wrapper defined in the repository is a test's spy


def test_an_engine_container_patched_in_place_or_a_name_added_leaves_the_engine_not_pristine(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    pristine = derive_cache.pristine      # the run's, watching the run's patchers
    assert pristine.patches() == ()
    with monkeypatch.context() as patched:
        patched.setitem(ACTIVATIONS, "silu", ACTIVATIONS["relu"])
        assert pristine.patches() != ()
    assert pristine.patches() == ()
    with monkeypatch.context() as patched:
        patched.setattr(solve, "hook_read_by_getattr", object(), raising=False)
        assert pristine.patches() != ()
    assert pristine.patches() == ()


def test_an_engine_instance_patched_by_attribute_or_through_its_dict_leaves_the_engine_not_pristine(monkeypatch):
    from tensor_engine.primitives import of
    primitive = of(mlp().ops[0])      # a registered rule object: its methods are engine state
    pristine = derive_cache.pristine
    assert pristine.patches() == ()
    with monkeypatch.context() as patched:
        patched.setitem(vars(primitive), "gradient_support", lambda op: None)
        assert pristine.patches() != ()
    assert pristine.patches() == ()
    with monkeypatch.context() as patched:
        patched.setattr(primitive, "gradient_support", lambda op: None)
        assert pristine.patches() != ()
    assert pristine.patches() == ()


def test_a_memo_the_engine_rebuilds_after_an_undone_patch_leaves_the_engine_pristine(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.primitives import act
    pristine = derive_cache.pristine
    with monkeypatch.context() as patched:
        patched.setitem(ACTIVATIONS, "silu", ACTIVATIONS["relu"])
        act._registered()
    act._registered()       # the registry's memo, rebuilt to equal but new objects
    assert pristine.patches() == ()


def test_an_observer_or_an_open_budget_leaves_the_engine_not_pristine_but_an_open_fact_memo_does_not():
    pristine = derive_cache.pristine
    _counter()        # the step meter a derive sets and keeps
    assert pristine.patches() == ()
    with memo.scope():      # the memo of pure facts `validate.conformance` opens
        assert pristine.patches() == ()
    with solve.solve_log():
        assert pristine.patches() != ()
    with search_budget(10):
        assert pristine.patches() != ()
    with record_branches():
        assert pristine.patches() != ()
    sys.setprofile(lambda *args: None)
    try:
        assert pristine.patches() != ()
    finally:
        sys.setprofile(None)
    assert pristine.patches() == ()


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="sys.monitoring is Python 3.12+")
def test_a_monitoring_tool_leaves_the_engine_not_pristine():
    pristine = derive_cache.pristine
    tool = next(t for t in range(6) if sys.monitoring.get_tool(t) is None)
    sys.monitoring.use_tool_id(tool, "watch")
    try:
        assert pristine.patches() != ()
    finally:
        sys.monitoring.free_tool_id(tool)
    assert pristine.patches() == ()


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


def refused(*args, **kwargs):
    raise RuntimeError("the patched rule ran")


def test_a_derivation_under_a_patch_it_reads_runs_it_and_is_neither_marked_nor_answered_by_the_cold_call(
        tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    shared = derive_cache.wrap(getattr(solve.derive_for, "__wrapped__", solve.derive_for))
    folder = tmp_path / "derive_cache" / derive_cache.run[0]
    with monkeypatch.context() as patched:
        patched.setattr(solve, "derive_propagation", refused)
        with pytest.raises(RuntimeError, match="the patched rule ran"):
            shared(mlp(), ADAM)
    assert {path.suffix for path in folder.glob("*")} == {".lock"}     # its reads show the patch: no mark
    with monkeypatch.context() as patched:
        unread(patched)
        shared(mlp(), ADAM)
    assert {path.suffix for path in folder.glob("*")} == {".asked", ".lock"}     # marked, no cold call yet
    with monkeypatch.context() as patched:
        patched.setattr(solve, "derive_propagation", refused)
        with pytest.raises(RuntimeError, match="the patched rule ran"):
            shared(mlp(), ADAM)     # the cold call's reads show the patch read
        (reads,) = folder.glob("*.reads")
        assert pickle.loads(reads.read_bytes()).touch(derive_cache.pristine.patches())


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


def test_a_result_naming_a_global_of_an_engine_module_the_reader_has_not_imported_loads(tmp_path, monkeypatch):
    """A worker that loads a shared result runs none of the lazy imports that made it (`torch_ops`)."""
    from tensor_engine import torch_ops
    path = tmp_path / "shared.pkl"
    derive_cache.write(path, derive_cache.encode(False, [torch_ops.ACTIVATIONS], (), derive_cache.pristine.seen))
    assert path.exists()
    monkeypatch.setattr(tensor_engine, "torch_ops", torch_ops)
    monkeypatch.delitem(sys.modules, "tensor_engine.torch_ops")
    _, loaded = derive_cache._Bound(io.BytesIO(path.read_bytes()), ()).load()
    assert loaded[0] is sys.modules["tensor_engine.torch_ops"].ACTIVATIONS


STATED = ("assumed", "stated", "param_stated", "op_stated", "issues", "unsound", "violations", "certification")


def unread(patched):
    """Patch a function no derivation reads."""
    from tensor_engine import validate
    patched.setattr(validate, "derive_for", lambda *args, **kwargs: None)


def shared_mlp(tmp_path, monkeypatch):
    """A run-shared `derive_for` (every call stored), its entry for `mlp` under Adam made, then its cold reads by
    patched calls."""
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0.0)
    shared = derive_cache.wrap(getattr(solve.derive_for, "__wrapped__", solve.derive_for))
    shared(mlp(), ADAM)
    with monkeypatch.context() as patched:
        unread(patched)
        shared(mlp(), ADAM)     # marked
        shared(mlp(), ADAM)     # asked again: the cold call
    (reads,) = (tmp_path / "derive_cache" / derive_cache.run[0]).glob("*.reads")
    assert pickle.loads(reads.read_bytes()) is not None
    return shared


def test_a_patch_of_a_function_the_derivation_calls_is_not_served_the_shared_derivation(tmp_path, monkeypatch):
    shared = shared_mlp(tmp_path, monkeypatch)
    with monkeypatch.context() as patched:
        patched.setattr(solve, "derive_propagation", refused)
        assert derive_cache.pristine.patches()
        with pytest.raises(RuntimeError, match="the patched rule ran"):
            shared(mlp(), ADAM)


def test_a_derivation_under_a_patch_it_does_not_read_is_served_and_equals_a_fresh_one(tmp_path, monkeypatch):
    from tensor_engine.model_zoo.models import transformer
    shared = shared_mlp(tmp_path, monkeypatch)
    folder = tmp_path / "derive_cache" / derive_cache.run[0]
    for build in (mlp, transformer):      # the differential sample
        fresh = solve.derive_for.__wrapped__(build(), ADAM)
        with monkeypatch.context() as patched:
            unread(patched)
            shared(build(), ADAM)       # transformer: derived here, marked asked under a patch
            if build is transformer:
                assert len(list(folder.glob("*.asked"))) == 2 and len(list(folder.glob("*.reads"))) == 1
            cold = shared(build(), ADAM)    # transformer: asked again, the cold call's; its reads written beside
            entries = {path: path.stat().st_mtime_ns for path in folder.glob("*")}
            served = shared(build(), ADAM)
            assert {path: path.stat().st_mtime_ns for path in folder.glob("*")} == entries     # read, not made
        for found in (cold, served):
            assert exponents(found) == exponents(fresh)
            assert [repr(getattr(found, part)) for part in STATED] == [repr(getattr(fresh, part)) for part in STATED]
    assert all(pickle.loads(path.read_bytes()) is not None for path in folder.glob("*.reads"))
    assert len(list(folder.glob("*.reads"))) == 2


def test_a_cold_call_outlasting_its_time_is_a_refusal_and_the_call_is_made_here(tmp_path, monkeypatch):
    shared = shared_mlp(tmp_path, monkeypatch)
    monkeypatch.setattr(derive_cache, "COLD_SECONDS", 0)
    folder = tmp_path / "derive_cache" / derive_cache.run[0]
    with monkeypatch.context() as patched:
        unread(patched)
        for _ in range(2):
            made = shared(mlp(depth=3), ADAM)
    assert sorted(pickle.loads(path.read_bytes()) is None for path in folder.glob("*.reads")) == [False, True]
    assert exponents(made) == exponents(solve.derive_for.__wrapped__(mlp(depth=3), ADAM))


def test_a_patched_constant_leaves_the_engine_not_pristine(monkeypatch):
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    assert derive_cache.pristine.patches() is None


def test_the_cold_call_sees_a_read_a_filled_memo_hides():
    """`activations.at_zero` is memoised: once filled, its body (which reads `activations.resolve`) does not run."""
    from tensor_engine import activations
    activations.at_zero("relu")
    patches = (derive_cache.Patch("tensor_engine.activations", None, "resolve",
                                  derive_cache.code_keys(activations.resolve)),)
    *_, warm = derive_cache.recorded(activations.at_zero, ("relu",), {})
    assert not warm.touch(patches)
    reads, _ = derive_cache.cold(derive_cache.encode_plain(("tensor_engine.activations", "at_zero", ("relu",), {})))
    assert reads.touch(patches)


def numpy_functions_by_a_built_name():
    from tensor_engine import activations
    return getattr(activations, "_".join(("numpy", "functions")))()


def test_a_patched_function_reached_by_a_name_built_at_run_time_is_seen_by_its_code_but_an_alias_is_not():
    from tensor_engine import activations
    *_, reads = derive_cache.recorded(numpy_functions_by_a_built_name, (), {})
    defined = derive_cache.Patch("tensor_engine.activations", None, "numpy_functions",
                                 derive_cache.code_keys(activations.numpy_functions))
    assert "numpy_functions" not in reads.attributes and reads.touch((defined,))
    with pytest.MonkeyPatch.context() as patched:
        unread(patched)
        (alias,) = derive_cache.pristine.patches()      # `solve.derive_for`, whose code any derivation runs
    assert not alias.code & derive_cache.code_keys(solve.derive_for)


def local_function():
    """A test's function: bound to this process's engine, never to a fresh import's."""


def shared_reads(tmp_path, asked):
    """The `Reads` `share_cold` writes for ``asked`` (None: a refusal)."""
    tmp_path.mkdir()
    path = tmp_path / "entry.pkl"
    derive_cache.share_cold(path, derive_cache.cold_blob(asked))
    return pickle.loads(path.with_suffix(".reads").read_bytes())


def test_a_cold_call_refuses_a_tests_object_in_its_arguments_or_in_an_engine_registry_it_reads(tmp_path):
    from tensor_engine.activations import ACTIVATIONS
    resolved, checked = (("tensor_engine.activations", function, (argument,), {})
                         for function, argument in (("resolve", "math.cos"), ("at_zero", "relu")))
    assert shared_reads(tmp_path / "a", resolved) is not None
    assert derive_cache.cold(derive_cache.cold_blob(("tensor_engine.activations", "resolve", (local_function,), {}))) \
        is None
    ACTIVATIONS["a test's"] = local_function        # a registration made in place, which `at_zero` reads
    try:
        assert shared_reads(tmp_path / "b", checked) is None
        assert shared_reads(tmp_path / "c", resolved) is not None
    finally:
        del ACTIVATIONS["a test's"]
    assert shared_reads(tmp_path / "d", checked) is not None

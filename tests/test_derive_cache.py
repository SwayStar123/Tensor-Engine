"""`tests/derive_cache.py`: a derivation made after a monkeypatch, under an observer or one that warns is not shared,
and a shared one is bound to the caller's arguments."""
import contextlib
import dataclasses
import functools
import io
import os
import sys
import warnings

import pytest

import tensor_engine
from tensor_engine import ADAM, derive_for, solve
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


def test_a_patched_variable_is_no_engine_instance_dict_without_a_heap_scan(monkeypatch):
    """`setenv` patches ``os.environ``, which no instance holds as its ``__dict__`` (only a dict can be one): no
    `gc.get_referrers` scan of the heap, whose cost grows with what the worker ran before."""
    def scan(*objects):
        raise AssertionError("heap scanned")
    with monkeypatch.context() as patched:
        patched.setattr(derive_cache.gc, "get_referrers", scan)
        patched.setenv("TENSOR_ENGINE_UNREAD", "1")
        patched.delenv("TENSOR_ENGINE_UNREAD")
        assert not derive_cache.pristine.engine_instance_dict(os.environ)


def test_a_memo_the_engine_rebuilds_after_an_undone_patch_leaves_the_engine_pristine(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.primitives import act
    pristine = derive_cache.pristine
    with monkeypatch.context() as patched:
        patched.setitem(ACTIVATIONS, "silu", ACTIVATIONS["relu"])
        act._registered()
    act._registered()       # the registry's memo, rebuilt to equal but new objects
    assert pristine.intact()


def test_an_observer_or_an_open_budget_leaves_the_engine_not_pristine():
    pristine = derive_cache.pristine
    _counter()        # the step meter a derive sets and keeps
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


def test_a_nested_integral_is_asked_of_the_core_once_per_run_but_not_while_its_askers_are_patched(tmp_path,
                                                                                                     monkeypatch):
    """Shared while `core` and `quad_table` are as imported (a reply is a function of its text and the core), whatever
    else of the engine is patched."""
    from tensor_engine import quad_table
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    asked = []
    shared = derive_cache.shared_request(lambda text: asked.append(text) or f"ok {len(asked)}")
    nest, quad = "nest-shift\n0 1\n2 3", "quad 0 1"
    assert [shared(nest), shared(nest), shared(quad), shared(quad)] == ["ok 1", "ok 1", "ok 2", "ok 3"]
    with monkeypatch.context() as patch:
        patch.setattr(solve, "derive_for", lambda *args, **kwargs: None)
        assert not derive_cache.pristine.intact() and shared(nest) == "ok 1"
    monkeypatch.setattr(quad_table, "BATCH", 2)
    assert shared(nest) == "ok 4"


def test_a_nested_integral_error_reply_is_not_shared(tmp_path, monkeypatch):
    """An ``error`` reply (a transient resource failure) reaches only its asker; the next asker asks the core again."""
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    replies = iter(["error out of memory", "ok 1"])
    shared = derive_cache.shared_request(lambda text: next(replies))
    nest = "nest-shift\n0 1\n2 3"
    assert [shared(nest), shared(nest), shared(nest)] == ["error out of memory", "ok 1", "ok 1"]


def test_the_process_core_replies_serve_and_keep_only_while_the_core_is_intact(monkeypatch):
    """`quad_table._replies` (`IntactReplies`): a reply kept while the core is intact is not read once the core is
    patched, and one asked under the patch is not kept."""
    from tensor_engine import core, quad_table
    replies = quad_table._replies
    assert isinstance(replies, derive_cache.IntactReplies)
    key, other = quad_table._digest("quad kept"), quad_table._digest("quad patched")
    replies[key] = "ok 1"
    try:
        assert replies.get(key) == "ok 1"
        with monkeypatch.context() as patch:
            patch.setattr(core, "request", lambda text: "ok 2")
            assert replies.get(key) is None
            replies[other] = "ok 2"
            replies.update({other: "ok 2"})
        assert other not in replies and replies.get(key) == "ok 1"
    finally:
        dict.pop(replies, key, None)

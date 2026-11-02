"""The test stores are sound: `tests.canonical` keys on everything an input holds, `tests.pristine` sees every kind of
patch, a `tests.derived` hit is the fresh derivation (by its whole canonical form) and every keyed change misses, and a
`tests.null_samples` hit is the executed draw bit for bit."""
import ast
import copy
import dataclasses
import enum
import functools
import os
import platform
import subprocess
import sys
import threading
import types
import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, Assumptions, Mono, sampled_map, solve
from tensor_engine.assumptions import Stated
from tensor_engine.model_zoo.models import mlp, transformer
from tensor_engine.sampled_map import SampledMap
from tensor_engine.torch_precond import transform_named

from tests import derived, disk_cache, null_samples, pristine
from tests.canonical import Unkeyable, canonical, written

SCALE = 3.0             # read by `_reads_scale`: a global a test's function reads is keyed


def _reads_scale(x):
    return SCALE * x


@pytest.fixture(autouse=True, scope="module")
def _baseline():
    """The engine as it is when this file starts is the reference (an earlier file may have left state the stores
    rightly refuse, such as a registered activation); the run's reference is restored after it."""
    with pytest.MonkeyPatch.context() as patch:
        for name in ("_watched", "_contexts", "engine_names"):
            patch.setattr(pristine, name, getattr(pristine, name))
        pristine.snapshot()
        yield


def _key(*roots):
    return canonical(*roots, names=pristine.engine_names)[0]


# ----- canonical -----------------------------------------------------------------------------------------------------

GRAPH_CHANGES = {           # one per field of a graph, and two more
    "seq": lambda g: setattr(g, "seq", Mono.of(seq=1)),
    "positions": lambda g: setattr(g, "positions", Mono.of(width=1)),
    "uses": lambda g: setattr(g, "uses", Mono.of(width=1)),
    "dims": lambda g: g.dims.update(hidden=replace(g.dims["hidden"], base_size=64)),
    "params": lambda g: setattr(g.params["W_in"], "trainable", False),
    "tensors": lambda g: setattr(g.tensors["x"], "encoding", "dense"),
    "ops": lambda g: g.ops[0].attrs.update(extra=1),
    "loss_inputs": lambda g: g.loss_inputs.clear(),
    "return_inputs": lambda g: g.return_inputs.append(g.tensors["x"]),
    "unit_tensors": lambda g: g.unit_tensors.append(g.tensors["x"]),
    "depth_tied": lambda g: g.depth_tied.add("W_in"),
    "stated": lambda g: g.stated.append(Stated("s", "a statement")),
    "position_extents": lambda g: g.position_extents.update({("x", 0): (4, None)}),
    "op order": lambda g: g.ops.reverse(),
    "new field": lambda g: setattr(g, "note", 1),
}


def test_a_rebuilt_graph_has_the_same_key_and_every_field_change_misses():
    assert _key(mlp()) == _key(mlp())
    assert set(vars(mlp())) < set(GRAPH_CHANGES)
    keys = {"original": _key(mlp())}
    for name, change in GRAPH_CHANGES.items():
        graph = mlp()
        change(graph)
        keys[name] = _key(graph)
    assert len(set(keys.values())) == len(keys)


def test_sharing_is_keyed_but_an_immutable_value_is_written_by_value_and_a_set_by_its_members():
    a, b = [1], [1]
    assert _key([a, a]) != _key([a, b])
    c, d = (1, Mono.of(width=1)), (1, Mono.of(width=1))
    assert _key([c, c]) == _key([c, d]) != _key([c, (1, Mono.of(width=2))])
    assert _key({"x", "y", "z"}) == _key(set(sorted({"z", "y", "x"}, reverse=True)))
    assert _key(frozenset({(1,), (2,)})) == _key(frozenset({(2,), (1,)}))


def test_code_is_keyed_by_its_code_closure_defaults_and_the_globals_it_reads(monkeypatch):
    def scaled(k):
        return lambda x: k * x

    assert _key(scaled(2)) == _key(scaled(2)) != _key(scaled(3))
    assert _key(lambda x, y=1: x) != _key(lambda x, y=2: x) != _key(lambda x, y=2: -x)
    before = _key(_reads_scale)
    monkeypatch.setattr(sys.modules[__name__], "SCALE", 4.0)
    assert _key(_reads_scale) != before
    assert _key(torch.sign) == _key(torch.sign) != _key(torch.abs)
    assert _key(ADAM) != _key(copy.deepcopy(ADAM))          # the engine's own object is written by its name


def test_tensors_and_arrays_are_keyed_by_their_bytes_and_layout():
    x = torch.zeros(4)
    assert _key(x) == _key(torch.zeros(4)) != _key(torch.zeros(4, dtype=torch.float64))
    y = torch.zeros(4)
    y[2] = -0.0
    assert _key(x) != _key(y)
    assert _key(np.arange(4)) != _key(np.arange(4).reshape(2, 2))


@dataclasses.dataclass(frozen=True)
class _Frozen:
    x: int = 1


class _Colour(enum.Enum):
    RED = 1


def _local_class(scale):
    @dataclasses.dataclass(frozen=True)
    class Local:
        x: int = 1

        def scaled(self):
            return scale * self.x
    return Local


@pytest.mark.parametrize("cls", [_Frozen, _Colour], ids=["frozen dataclass", "enum"])
def test_a_class_outside_the_engine_is_keyed_with_its_namespace(monkeypatch, cls):
    value = next(iter(cls)) if issubclass(cls, enum.Enum) else cls()
    before = _key(value)
    monkeypatch.setattr(cls, "own_assumptions", ("an assumption",), raising=False)
    assert _key(value) != before
    assert _key(_local_class(1)()) != _key(_local_class(2)())        # same qualname, other closure


def test_what_cannot_be_read_completely_is_refused():
    with pytest.raises(Unkeyable):
        canonical(threading.Lock())
    with pytest.raises(Unkeyable):
        canonical({_Equal(), _Equal()})
    nested = ()
    for _ in range(100_000):
        nested = (nested,)
    with pytest.raises(Unkeyable):
        canonical(nested)


class _Equal:
    pass


# ----- pristine ------------------------------------------------------------------------------------------------------

def test_every_kind_of_patch_breaks_the_fingerprint_until_it_is_undone(monkeypatch):
    assert pristine.holds()
    patches = [
        lambda: monkeypatch.setattr(solve, "_derive", lambda *a: None),
        lambda: monkeypatch.setattr(solve.Derivation, "trained", lambda self, name: None),
        lambda: monkeypatch.setattr(sampled_map, "RANDN_SLICE", 64),
        lambda: monkeypatch.setitem(vars(ADAM), next(iter(vars(ADAM))), None),
        lambda: monkeypatch.setattr(torch, "randn", lambda *a, **k: None),
        lambda: monkeypatch.setattr(torch.Tensor, "sign", lambda self: self),
    ]
    from tensor_engine.activations import ACTIVATIONS
    patches.append(lambda: monkeypatch.setitem(ACTIVATIONS, "relu", ACTIVATIONS["gelu"]))
    patches.append(lambda: monkeypatch.delitem(ACTIVATIONS, "relu"))
    for patch in patches:
        patch()
        assert not pristine.holds()
        monkeypatch.undo()
        assert pristine.holds()


def test_what_ordinary_use_changes_keeps_the_fingerprint(monkeypatch):
    """An interner's new key, a lazily cached hash, a library wrapping its own function (as torch wraps
    `manual_seed` when it imports dynamo), a warnings registry, an optimizer's hooked step, a submodule bound to its
    package; any other new engine attribute, or an
    engine function wrapped the same way, is a patch."""
    from tensor_engine import provenance
    provenance._SOURCES.bit("a key no test uses")
    hash(Mono.of(width=7, depth=3))
    monkeypatch.setattr(torch, "manual_seed", functools.wraps(torch.manual_seed)(lambda seed: None))
    monkeypatch.setitem(vars(torch.overrides), "__warningregistry__", {})        # a warning issued there
    for optimizer in (torch.optim.SGD, torch.optim.Adagrad):                    # torch hooks its step: first use
        optimizer([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    monkeypatch.setattr(provenance, "submodule", types.ModuleType("submodule"), raising=False)
    assert pristine.holds()
    monkeypatch.setattr(provenance, "constant", 1, raising=False)
    assert not pristine.holds()
    monkeypatch.setattr(solve, "_derive", functools.wraps(solve._derive)(lambda *a: None))
    assert not pristine.holds()


def test_a_set_engine_context_variable_breaks_the_fingerprint():
    variables = [v for v, _ in pristine._contexts]
    assert {v.name for v in variables} == {
        "_solve_memo", "_solve_certificates", "_branch_requests", "_gradient_evaluators", "rule_memo",
        "rule_memo_pool", "rule_memo_once", "_feasibility_cache", "_work_budget", "choose_topk", "claims_used",
        "claim_terms_used", "regimes_read", "gradient_of"}
    for variable in variables:
        token = variable.set(object())
        try:
            assert not pristine.holds(), variable.name
        finally:
            variable.reset(token)
    assert pristine.holds()


def test_an_instance_override_of_an_engine_method_breaks_the_fingerprint(monkeypatch):
    from tensor_engine.primitives import PRIMITIVES
    monkeypatch.setattr(PRIMITIVES["linear"], "forward", lambda *a: None)       # as test_uniqueness spies
    assert not pristine.holds()


def test_only_torchs_own_manual_seed_wrapper_is_not_a_patch(monkeypatch):
    monkeypatch.setattr(torch.linalg, "svd", functools.wraps(torch.linalg.svd)(lambda *a, **k: None))
    assert not pristine.holds()


@pytest.mark.parametrize("patch", ["module", "method", "math", "lazy"])
def test_a_patched_library_the_engine_reads_breaks_the_fingerprint(monkeypatch, patch):
    import math

    import highspy
    import scipy.sparse
    if patch == "module":
        monkeypatch.setattr(highspy, "Highs", type("Broken", (highspy.Highs,), {}))
    elif patch == "method":
        monkeypatch.setattr(highspy.Highs, "run", lambda self: None)
    elif patch == "math":
        monkeypatch.setattr(math, "sqrt", lambda x: 0.0)
    else:                                   # imported by the engine only inside a function
        monkeypatch.setattr(scipy.sparse, "csr_matrix", lambda *a, **k: None)
    assert not pristine.holds()


@pytest.mark.parametrize("observer", ["profile", "trace", "monitoring"])
def test_an_observer_of_the_running_code_breaks_the_fingerprint(observer):
    if observer == "profile":
        sys.setprofile(lambda *a: None)
    elif observer == "trace":
        sys.settrace(lambda *a: None)
    else:
        sys.monitoring.use_tool_id(4, "a coverage tool")
    try:
        assert not pristine.holds()
    finally:
        if observer == "monitoring":
            sys.monitoring.free_tool_id(4)
        sys.setprofile(None)
        sys.settrace(None)
    assert pristine.holds()


def test_a_broken_fingerprint_is_reported_once(monkeypatch):
    monkeypatch.setattr(pristine, "_reported", False)
    monkeypatch.setattr(sampled_map, "RANDN_SLICE", 64)
    with pytest.warns(UserWarning, match="stores are off"):
        pristine.report_broken("tests/a_file.py")
    with warnings.catch_warnings(record=True) as later:
        warnings.simplefilter("always")
        pristine.report_broken("tests/another_file.py")
    assert later == []


def test_the_disk_key_reads_the_machine():
    assert pristine.source_key().endswith(f":{platform.machine()}:{torch.backends.cpu.get_cpu_capability()}")


def test_every_test_that_clears_the_null_maps_executes_its_draws():
    """A cold-cache test opts out of the sample store (`fresh_samples`), or its cold run would be served."""
    unmarked = []
    for path in sorted(disk_cache.REPO.glob("tests/test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.FunctionDef) and node.name.startswith("test_") and any(
                    isinstance(call, ast.Call) and ast.unparse(call.func).endswith("_NULL_MAPS.clear")
                    for call in ast.walk(node)) and "fresh_samples" not in ast.unparse(node.decorator_list)):
                unmarked.append(f"{path.name}::{node.name}")
    assert unmarked == []


# ----- derived -------------------------------------------------------------------------------------------------------

FRESH = derived._DERIVE_FOR


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """An empty disk store; the derivations it computes, recorded."""
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    made = []
    monkeypatch.setattr(derived, "_DERIVE_FOR", lambda *a: made.append(a) or FRESH(*a))
    return made


def _whole(graph, derivation):
    return written(graph, derivation, names=pristine.engine_names)[0]


@pytest.mark.parametrize("build", [mlp, transformer])
@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_a_hit_is_the_fresh_derivation_on_the_callers_graph(calls, build, optimizer):
    derived.derive_for(build(), optimizer)
    graph = build()
    hit = derived.derive_for(graph, optimizer)
    assert len(calls) == 1 and hit.graph is graph
    assert _whole(graph, hit) == _whole(graph, FRESH(graph, optimizer))


def test_served_copies_are_independent(calls):
    graph = mlp()
    first, second = derived.derive_for(graph, ADAM), derived.derive_for(graph, ADAM)
    assert len(calls) == 1 and first is not second and first.params is not second.params
    expected = _whole(graph, second)
    first.params.clear()
    first.issues.append("changed")
    assert _whole(graph, derived.derive_for(graph, ADAM)) == expected


def test_every_keyed_argument_misses(calls):
    graph = mlp()
    variants = [((graph, ADAM), {}), ((graph, MUON), {}), ((graph, ADAM), {"assumptions": replace(Assumptions(),
                gradient_scale="init")}), ((graph, ADAM), {"init_independent_of": ("depth",)}),
                ((graph, ADAM), {"init": {"b_in": "zero"}})]
    for args, kwargs in variants:
        derived.derive_for(*args, **kwargs)
    changed = mlp()
    GRAPH_CHANGES["params"](changed)
    derived.derive_for(changed, ADAM)
    assert len(calls) == len(variants) + 1
    for args, kwargs in variants:          # and each is served now
        derived.derive_for(*args, **kwargs)
    assert len(calls) == len(variants) + 1


def test_without_a_disk_the_process_keeps_the_entries(monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", None)
    monkeypatch.setattr(derived, "_MEMORY", {})
    graph = mlp()
    fresh = derived.derive_for(graph, ADAM)
    assert len(derived._MEMORY) == 1 and fresh.graph is graph
    assert _whole(graph, derived.derive_for(graph, ADAM)) == _whole(graph, fresh)


def test_the_key_reads_every_engine_file(calls, monkeypatch):
    files = sorted(p for p in (disk_cache.REPO / "tensor_engine").rglob("*") if p.is_file()
                   and "__pycache__" not in p.parts)
    assert pristine.source_key().startswith(disk_cache.build_key(files) + ":")
    derived.derive_for(mlp(), ADAM)
    monkeypatch.setattr(pristine, "source_key", lambda: "an edited engine")
    derived.derive_for(mlp(), ADAM)
    assert len(calls) == 2


def test_a_patched_engine_is_neither_served_nor_stored(calls, monkeypatch):
    graph = mlp()
    derived.derive_for(graph, ADAM)
    seen = []
    derive = solve._derive
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(solve, "_derive", lambda *a, **k: seen.append(1) or derive(*a, **k))
        derived.derive_for(graph, ADAM)
        derived.derive_for(graph, MUON)
    assert seen and len(calls) == 3
    derived.derive_for(graph, MUON)
    assert len(calls) == 4


def test_a_call_with_a_side_effect_is_not_stored(calls):
    graph = mlp()
    key, _ = derived._key((graph, ADAM, Assumptions(), (), None))
    derivation = FRESH(graph, ADAM)
    graph.stated.append(Stated("s", "changed during the call"))
    assert derived._stored(key, (graph, ADAM, Assumptions(), (), None), derivation) is None


def test_a_corrupted_entry_is_rebuilt(calls, tmp_path):
    graph = mlp()
    derived.derive_for(graph, ADAM)
    (entry,) = (tmp_path / "derivations").glob("*.pkl")
    entry.write_bytes(entry.read_bytes()[:-1] + b"x")
    assert _whole(graph, derived.derive_for(graph, ADAM)) == _whole(graph, FRESH(graph, ADAM))
    assert len(calls) == 2 and derived._read(entry) is not None


SECOND_PROCESS = """
import sys
from tests import derived, pristine, disk_cache
from tests.canonical import written
from tensor_engine import MUON
from tensor_engine.model_zoo.models import transformer
pristine.snapshot()
made = []
fresh = derived._DERIVE_FOR
derived._DERIVE_FOR = lambda *a: made.append(a) or fresh(*a)
graph = transformer()
hit = derived.derive_for(graph, MUON)
assert not made and hit.graph is graph, made
names = pristine.engine_names
assert written(graph, hit, names=names)[0] == written(graph, fresh(graph, MUON), names=names)[0]
"""


def test_another_process_is_served_the_stored_derivation(calls, tmp_path):
    derived.derive_for(transformer(), MUON)
    result = subprocess.run([sys.executable, "-c", SECOND_PROCESS], cwd=disk_cache.REPO, capture_output=True,
                            text=True, env={**os.environ, "DISK_CACHE_ROOT": str(tmp_path)})
    assert result.returncode == 0, result.stderr


# ----- null samples --------------------------------------------------------------------------------------------------

def _source(seed=0, rows=6, cols=10, direction=None):
    muon = transform_named("muon")
    return SampledMap(direction or muon.null_map_sampler(), rows, cols, muon.correlation_map(rows, cols), seed=seed)


@pytest.fixture
def draws(monkeypatch, tmp_path):
    """An empty run store; the draws it executes, recorded."""
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    made = []
    draw = null_samples._DRAW
    monkeypatch.setattr(null_samples, "_DRAW", lambda source, chunks: made.append(chunks) or draw(source, chunks))
    return made


def test_a_served_draw_is_the_executed_one_bit_for_bit(draws):
    stored = _source(seed=4)
    stored._ensure(3 * stored.chunk_size)
    served = _source(seed=4)
    served._ensure(3 * served.chunk_size)
    with null_samples.bypassed():
        executed = _source(seed=4)
        executed._ensure(3 * executed.chunk_size)
    assert len(draws) == 4          # stored: chunk 0, then 1 and 2; served: none; executed: the same two again
    assert np.array_equal(served.values, executed.values) and np.array_equal(stored.values, executed.values)
    served._chunks[0][:] = 0
    assert np.array_equal(_source(seed=4).values, executed.values[:executed.chunk_size])


def test_every_keyed_input_of_a_draw_misses(draws):
    source = _source()
    keys = {"original": null_samples.key(source, [0])}
    keys["chunks"] = null_samples.key(source, [1])
    keys["seed"] = null_samples.key(_source(seed=1), [0])
    keys["shape"] = null_samples.key(_source(rows=10, cols=6), [0])
    keys["direction"] = null_samples.key(_source(direction=lambda g: -g), [0])
    keys["closure"] = null_samples.key(_source(direction=(lambda k: lambda g: k * g)(2.0)), [0])
    for name, value in [("batch_size", 3), ("chunk_size", 64), ("grid", source.grid[:5]), ("device", "meta")]:
        changed = _source()
        setattr(changed, name, value)
        keys[name] = null_samples.key(changed, [0])
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64 if dtype != torch.float64 else torch.float32)
    try:
        keys["default dtype"] = null_samples.key(source, [0])
    finally:
        torch.set_default_dtype(dtype)
    threads = torch.get_num_threads()
    torch.set_num_threads(1 if threads > 1 else 2)
    try:
        keys["threads"] = null_samples.key(source, [0])
    finally:
        torch.set_num_threads(threads)
    assert len(set(keys.values())) == len(keys)


def test_a_patched_draw_is_neither_served_nor_stored(draws, tmp_path):
    _source(seed=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sampled_map, "RANDN_SLICE", 64)
        _source(seed=2)
        _source(seed=3)
    assert len(draws) == 3
    _source(seed=3)
    assert len(draws) == 4 and len(list((tmp_path / "null_samples").glob("*.npz"))) == 2


def test_a_corrupted_draw_is_executed_again(draws, tmp_path):
    expected = _source(seed=5).values
    (entry,) = (tmp_path / "null_samples").glob("*.npz")
    entry.write_bytes(entry.read_bytes()[:40])
    assert np.array_equal(_source(seed=5).values, expected) and len(draws) == 2

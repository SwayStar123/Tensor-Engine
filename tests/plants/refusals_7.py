"""Planted faults of the engine's refusals: the measurement layer's gates and recorders, the primitive base and reshape
/ mix / scale rules, crossovers, parameter geometry, the fx rewrites, series, score clipping, the rule language, grades,
the strict feasibility LP, depth push, formats and the top-k regions."""
from __future__ import annotations

import contextlib
import math
from fractions import Fraction
from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, Mono, core, derive_for
from tensor_engine.assumptions import DENSE_GRADIENT_SUPPORT
from tensor_engine import _parametric_affine as PA, crossover, fx_rewrites, grades, param_geometry as PG, rulelang
from tensor_engine import validate as V
from tensor_engine.crossover import Crossover, Reach
from tensor_engine.claims import ATTENTION_AVERAGE_ENERGY, ATTENTION_VALUE_WEIGHT_GRADIENT, CLAIMS
from tensor_engine.claims.core import PROBABILITY_WEIGHTS
from tensor_engine.errors import (DerivationError, FirstStepRefused, FrontendError, LimitRefusal,
                                  UnsupportedMeasurementError)
from tensor_engine.defn import pointwise, term
from tensor_engine.exponents import ONE
from tensor_engine.primitives import PRIMITIVES, base, of
from tensor_engine.primitives import reshape as reshape_module
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.depth_push import DepthPush
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.mix import Mix, mix, mixed_stream
from tensor_engine.primitives.reshape import Reshape
from tensor_engine.formats import E4M3
from tensor_engine.frontend import _symbolic_trace, trace
from tensor_engine.intervals import I
from tensor_engine.model_zoo import models as M
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import parameterize
from tensor_engine.rulelang import X
from tensor_engine.score_clip import clip_plan
from tensor_engine.along import Along
from tensor_engine.step_constants import Stat, StepContext, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.tp import series
from tensor_engine.tp.series import Series
from tensor_engine.validate import UPPER, Check, Deviation, GradientPass, Use, UserModule, _ModuleRecorder
from tests.first_step_mhc_cases import BASE as MHC_BASE
from tests.plants.refusals_3 import context
from tests.plants import Plant, calls, guards
from tests.plants.refusals_6 import mlp_derivation, projection_model
from tests.plants.validate import AT
from tests.plants.refusals_2 import stack_ops
from tests.step_constants_cases import (TWO_HEADS_BASE, predict, test_first_step_runs_through_attention_layer_norm_and_an_activation,
                                        two_heads)
from tests.test_bounds_rank import AUTO_MUON, FEEDS, _fed, _measured
from tests.test_crossovers import _coverage as coverage_crossover
from tests.test_frontend_moe import TOKENS as MOE_TOKENS, _Selection as Selection, _trace as moe_trace
from tests.test_update_norms import _concatenated_score as concatenated_score

U = UnsupportedMeasurementError

NOT_CHECKS = {
    "tensor_engine.primitives.base:Primitive.limit": "unplantable: the default refuses unconditionally (a primitive "
                                                     "without a limit rule), so no clean case returns",
    "tensor_engine.primitives.base:undeclared": "unplantable: refuses unconditionally (an undeclared accumulation), "
                                                "so no clean case returns"}


# ----- validate -------------------------------------------------------------------------------------------------------
def _deviation(**fields):
    return Deviation(**{"quantity": "forward", "name": "h", "side": UPPER, "why": "w"} | fields)


def _capped(cap: float) -> Check:
    return replace(AT, expected=_deviation(cap=cap))


class _Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x):
        return x + self.lin(x)


class _Blocks(nn.Module):
    """Two blocks of a stack: residual (``kind`` "residual") or plain maps ("plain"); returning a non-tensor too
    ("int")."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        plain = nn.Sequential(nn.Linear(4, 4))
        self.blocks = nn.ModuleList([plain, nn.Sequential(nn.Linear(4, 4))] if kind == "plain" else
                                    [_Residual(), _Residual()])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return (x, 3) if self.kind == "int" else x


STACKS = {"blocks": frozenset()}
BATCH_X = torch.ones(2, 3, 4)
ROLES = ("batch", "pos", "feature")


def _recorder(kind: str = "residual") -> _ModuleRecorder:
    recorder = _ModuleRecorder(_symbolic_trace(_Blocks(kind), (BATCH_X,)),
                               SimpleNamespace(stack_outside=STACKS, stream_carried={}))
    recorder.run(BATCH_X)
    return recorder


def _unread_stream() -> _ModuleRecorder:
    """A recorder whose first block's stream input the observed forward left unread."""
    recorder = _recorder()
    node = recorder.stream_inputs[("blocks", recorder.blocks["blocks"][0])]
    recorder.unread[node] = f"{node}: planted unread"
    return recorder


def _at(recorder, node: str):
    return recorder.positions[node]


def _nodes_of(node: str, layout):
    recorder = _recorder()
    return UserModule._nodes(recorder, [SimpleNamespace(name="t")], [(_at(recorder, node), layout)])


def _values(node: str, role=None, recorded=False):
    """`_recorded_values` at ``node``'s position; ``recorded``: its reference path recorded an intermediate of
    ``role``."""
    recorder = _recorder()
    if recorded:
        recorder.values[node, role] = recorder.values[node]
    return V._recorded_values(recorder, "t", _at(recorder, node), role)


TRACED = SimpleNamespace(stacks=(), graph=SimpleNamespace(tensors={}), internal_nodes={}, tensor_nodes={"t": "x"},
                         layout_nodes={})


def _tensor(dims: int):
    return SimpleNamespace(name="y", dims=("f",) * dims)


def _contribution(grad):
    leaf = torch.ones(2, requires_grad=True)
    use = Use((torch.ones(2),), grad, lambda xs: leaf * xs[0])
    return GradientPass({}, {"w": [("copy", leaf)]}).contribution("w", use)


MLP_BASE = {"in": 4, "hidden": 4, "out": 4}


def _mlp_model() -> GraphModel:
    d = mlp_derivation()
    return GraphModel(d.graph, d, parameterize(d, ADAM), Shape(MLP_BASE, {"width": 1.0}, {})).double()


def _drawn(layout: str):
    return V.draw_inputs(projection_model(layout), 2, 3)


def _noise(layers: str):
    model = _mlp_model()
    return V.measure_noise(model, V.draw_inputs(model, 2, 3), layers=layers)


def _tiny_measure(**kwargs):
    return V.measure(M.mlp(), ADAM, "width", (1,), MLP_BASE, {}, batch=1, seq=1, seeds=1, **kwargs)


def _stepped(fail_at: int):
    """`measure` of steps 1 and 2 in one run, each optimizer's update ``fail_at`` (0: none) failing: an optimizer is
    one model's run, so its k-th step is update k."""
    real = EngineOptimizer.step

    def failing(self, *args, **kw):
        self.planted_updates = getattr(self, "planted_updates", 0) + 1
        if self.planted_updates == fail_at:
            raise RuntimeError(f"planted failure of update {fail_at}")
        return real(self, *args, **kw)
    with mock.patch.object(EngineOptimizer, "step", failing):
        return _tiny_measure(step=(1, 2))


class _Planted(RuntimeError):
    """The failure `_limited` plants."""


def _limited(fail_at: int):
    """`measure` of steps 1 and 2, the limiting-unit reading of step ``fail_at`` failing."""
    real, read = V._limiting_units, []

    def failing(*args):
        read.append(args)
        if len(read) == fail_at:
            raise _Planted(f"reading {fail_at}")
        return real(*args)
    with mock.patch.object(V, "_limiting_units", failing):
        return _tiny_measure(step=(1, 2))


def _kept():
    """Step 2's failure, `deferred`'s last call: kept until step 1 is complete, then raised by `measure`."""
    with mock.patch.object(V, "_cancellations", wraps=V._cancellations) as checked, pytest.raises(_Planted):
        _limited(2)
    assert [call.args[2][2] for call in checked.call_args_list] == [1], "step 1 was not completed first"


def _routed_measure():
    """`measure` of a MoE block whose routed expert's rules read its count (auto-rank Muon): no one step shows it."""
    from tensor_engine.primitives.route import moe_block
    g = moe_block(router="softmax", shared_act=None, normalize=False)     # the cheapest block with a routed expert
    base = {name: dim.base_size or 16 for name, dim in g.dims.items()}
    d = derive_for(V.at_measurement(g, base, {}, batch=2, seq=8), AUTO_MUON)
    return V.measure(d.graph, AUTO_MUON, "width", (1, 2), base, {}, batch=2, seq=8, seeds=1, derivation=d)


def _unfed(missed: bool):
    """`measure` of a block whose first layer's tanh reads the untracked stream start (no gradient there); with
    ``missed``, `unfed_first_layer` missing it, so its gradient is read at every layer."""
    g = Graph()
    n = g.dim("n", width=1, base_size=16)
    h = g.stream(g.input("x", n, encoding="dense"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(h, "tanh", "a"), n, "B"), "res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    with mock.patch.object(V, "unfed_first_layer", lambda graph: frozenset()) if missed else contextlib.nullcontext():
        return V.measure(g, ADAM, "width", (1, 2), {"n": 16, "out": 8}, {"stream": 2}, batch=1, seq=2, seeds=1)


def _distinct(start: bool, recorded: int, later: int = 0):
    """`_distinct_inputs` of W's input in the looped block of `test_bounds_rank._fed` (``start``: the stream, else the
    graph input c), ``recorded`` values recorded for its four executions and ``later`` for the block's output (0:
    none)."""
    g = _fed(FEEDS["tied norm"][0])
    x = g.tensors["stream" if start else "c"]

    def values(t):
        if t is not x and not later:
            raise KeyError(t.name)
        return [torch.ones(2)] * (recorded if t is x else later)
    return V._distinct_inputs(g, x, values, 4, "r: ")


def _spectra(nonfinite: bool):
    real = V._backward_pass

    def poisoned(*args, **kwargs):
        out = real(*args, **kwargs)
        next(iter(out[3].values()))[0].data.fill_(math.nan)
        return out
    with mock.patch.object(V, "_backward_pass", poisoned) if nonfinite else contextlib.nullcontext():
        return V.measure_spectra(M.mlp(), ADAM, MLP_BASE, {}, batch=4, seq=4)


def _first_step(fault=None):
    """A readout group's first step; ``fault``: "zero" at a zeroed loss gradient, "two" over two loss inputs."""
    real = V._record_pass

    def zeroed(*args, **kwargs):
        outputs, rec, targets = real(*args, **kwargs)
        (t,) = targets
        rec[t.name][0].grad.zero_()
        return outputs, rec, targets
    if fault == "two":
        return V.measure_first_step(two_heads(True), ADAM, TWO_HEADS_BASE, {}, batch=2, seq=2,
                                    groups={"all": ["head_a"]})
    with mock.patch.object(V, "_record_pass", zeroed) if fault == "zero" else contextlib.nullcontext():
        return V.measure_first_step(M.mlp(), ADAM, MLP_BASE, {}, batch=2, seq=2, groups={"all": ["W_out"]})


VALIDATE = {
    "tensor_engine.validate:Check._require_calibrated": Plant(replace(AT, uncalibrated="no null")._require_calibrated,
                                                             AT._require_calibrated, raises=ValueError),
    "tensor_engine.validate:Check.band": Plant(lambda: _capped(0.01).band(0.1), lambda: _capped(0.2).band(0.1),
                                               raises=ValueError),
    "tensor_engine.validate:Check.margin": Plant(lambda: replace(AT, seeds=1).margin(0.05), lambda: AT.margin(0.05),
                                                 raises=ValueError),
    "tensor_engine.validate:Check.seeds_needed": guards(lambda c, a: c.seeds_needed(a, 0.05), (AT, 0.01), [
        (replace(AT, se=math.nan), 0.01), (AT, 0.0), (AT, 1e-15)]),       # its margin is 0.024 at 8 seeds
    "tensor_engine.validate:Deviation.__post_init__": guards(lambda kw: _deviation(**kw), ({"offset": -0.1},), [
        ({"side": "both"},), ({"derived": True},), ({"offset": -0.1, "cap": 0.1},), ({"offset": 0.1},),
        ({"cap": -0.1},), ({"premises": (DENSE_GRADIENT_SUPPORT,)},), ({"offset": 0.0},), ({"offset": math.nan},),
        ({"offset": -math.inf},), ({"cap": math.nan},), ({"cap": math.inf},)]),
    "tensor_engine.validate:GradientPass.contribution": Plant(lambda: _contribution(None),
                                                              lambda: _contribution(torch.ones(2)), raises=ValueError),
    "tensor_engine.validate:UserModule._nodes": Plant(lambda: _nodes_of("output", ROLES), lambda: _nodes_of("x", ROLES),
                                                      raises=ValueError),
    "tensor_engine.validate:_ModuleRecorder.run_node": Plant(lambda: _recorder("int"), _recorder, raises=U),
    "tensor_engine.validate:_ModuleRecorder.stream_nodes": (
        Plant(lambda: _recorder("plain").stream_nodes("blocks"), lambda: _recorder().stream_nodes("blocks"), raises=U),
        Plant(lambda: _unread_stream().stream_nodes("blocks"), lambda: _recorder().stream_nodes("blocks"), raises=U)),
    "tensor_engine.validate:_classes": Plant(
        lambda: V._classes(SimpleNamespace(loss_inputs=(_tensor(2),)), None),
        lambda: V._classes(M.mlp(), Shape(MLP_BASE, {}, {})), raises=U),
    "tensor_engine.validate:_distinct_inputs": (
        *guards(_distinct, (True, 1, 3), [(True, 1)], U), *guards(_distinct, (False, 4), [(False, 2)], U)),
    "tensor_engine.validate:_finite_reading": guards(V._finite_reading, (1.0, "q"), [(math.nan, "q")], U),
    "tensor_engine.validate:_recorded_nodes": guards(lambda at: V._recorded_nodes(_recorder(), "t", at),
                                                     (("outside", 0),), [(("outside", 99),)], U),
    "tensor_engine.validate:_recorded_values": (
        *guards(_values, ("x", "role", True), [("x", "role")], U), *guards(_values, ("x",), [("output",)], U)),
    "tensor_engine.validate:_structural_position": guards(
        lambda name, positions: V._structural_position(TRACED, positions, name), ("t", {"x": ("outside", 0)}),
        [("u", {}), ("t", {})], U),
    "tensor_engine.validate:draw_inputs": guards(_drawn, ("BTF",), [("BHWF",)], U),
    "tensor_engine.validate:measure": guards(lambda kw: _tiny_measure(**kw), ({},), [
        ({"step": 0},), ({"nulls": {1: None}},)]) + guards(
        lambda edit: _tiny_measure(edit_rules=edit), (lambda rules: rules,), [(list,), (lambda rules: {},)]) + (
        Plant(lambda: _stepped(2), lambda: _stepped(0), raises=RuntimeError),
        Plant(lambda: _measured(_fed(FEEDS["untied ones gain"][0]), 4, 8), _tiny_measure, raises=U),
        Plant(lambda: _unfed(True), lambda: _unfed(False), raises=U)),
    "tensor_engine.validate:measure.<locals>.deferred": Plant(lambda: _limited(1), _kept, raises=_Planted),
    "tensor_engine.validate:measure.<locals>.uses_counted": Plant(_routed_measure, _tiny_measure, raises=U),
    "tensor_engine.validate:measure_first_step": guards(_first_step, (), [("zero",), ("two",)], U),
    "tensor_engine.validate:measure_noise": guards(_noise, ("mean",), [("first",)]),
    "tensor_engine.validate:measure_spectra.<locals>.eigenvalues": guards(_spectra, (False,), [(True,)], U),
}



# ----- primitives.base ------------------------------------------------------------------------------------------------
def _named(name: str = "s", **fields):
    return SimpleNamespace(output=SimpleNamespace(name=name), **fields)


def _map(slopes):
    """A parameter map over three entries scaling each by ``slopes``."""
    return SimpleNamespace(source_shape=(3,), apply=lambda source: source * torch.tensor(slopes, dtype=torch.float64))


def _raw(axes, group_dims=()):
    return SimpleNamespace(attrs={"raw_parameter_view": True, "parameter_map": SimpleNamespace(axes=axes,
                                                                                              storage_shape=(2, 3))},
                           param=SimpleNamespace(is_matrix=True, group_dims=group_dims, name="W"))


def _averaging(energy) -> base.Averaging:
    return base.Averaging("p", ONE, (), ATTENTION_VALUE_WEIGHT_GRADIENT, energy, "c", "l", "w", "j")


UNWEIGHTED = next(claim for claim in CLAIMS.values() if PROBABILITY_WEIGHTS not in claim.facts)
SEQ = Mono.of(seq=1)
WIDE = Mono.of(width=1)


def _pairs(keys, given=False) -> base.PairCounts:
    return base.PairCounts(keys, ONE, (given, False))


def _read_pairs(attr_keys):
    """`read_pairs` of a read reaching one contraction whose own keys grow with seq, its keys attribute
    ``attr_keys``."""
    op = _named(own_pairs=_pairs(SEQ), attrs={"keys": attr_keys, "queries": ONE})
    with mock.patch.object(base, "_reached", return_value=[(op, _pairs(SEQ), False)]):
        return base.read_pairs(SimpleNamespace(name="t"))


def _visible(pairs):
    restriction = SimpleNamespace(hidden="masked", pairs=pairs, why="its counts are not derived")
    with mock.patch.object(base, "visible_keys", return_value=restriction):
        return base.visible_counts(SimpleNamespace(name="t"), "masked")


def _keys(extent: int):
    """`first_step_keys` of an op of 4 keys whose key-side operand has ``extent`` positions."""
    sc = SimpleNamespace(ctx=SimpleNamespace(position_count=lambda count: 4), extent=lambda source: extent)
    return base.first_step_keys(SimpleNamespace(kind="contract", attrs={}), sc, "b")


@cache
def _transformer_contract():
    op = next(op for op in M.transformer(1).ops if op.kind == "contract")
    return of(op), op


def _mlp_op(kind: str):
    d = mlp_derivation()
    return d, next(op for op in d.graph.ops if op.kind == kind and op.param is not None)


def _weights_logits(exponential: bool):
    """`weights_logits`, without the core, of a softmax of scores (``exponential``), else of their tanh."""
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    scores = g.contract(x, x, d, "scores")
    weights = g.softmax(scores, "weights") if exponential else g.act(scores, "tanh", name="weights")
    with mock.patch.object(core, "_LIB", None):
        return base.weights_logits(weights)


def _gain(law):
    """`refuse_unknown_gain` of a gain whose init law is ``law`` (None: its own, a constant)."""
    g = Graph()
    d = g.dim("d")
    op = g.gain(g.input("x", d, encoding="dense"), "g", (d,)).producer
    return base.refuse_unknown_gain(replace(op, param=replace(op.param, init_law=law)))


def _gradient(effective=ONE, **fields):
    d, op = _mlp_op("linear")
    return base.weight_gradient(op, d, effective, **fields)


DIMS = tuple(M.mlp().dims.values())
BASE = {
    "tensor_engine.primitives.base:Averaging.__post_init__": guards(_averaging, (ATTENTION_AVERAGE_ENERGY,),
                                                                    [(UNWEIGHTED,)]),
    "tensor_engine.primitives.base:_capped": guards(lambda given: base._capped(_pairs(WIDE, given), _pairs(SEQ),
                                                                                  _named()),
                                                    (True,), [(False,)], DerivationError),
    "tensor_engine.primitives.base:_stored_transposed": guards(lambda axes, groups: base._stored_transposed(
        _raw(axes, groups)), ((1, 0), ()), [((0, 1, 2), ()), ((1, 0), ("g",))], DerivationError),
    "tensor_engine.primitives.base:_tighter": guards(lambda keys: base._tighter(_pairs(keys), _pairs(SEQ), _named()),
                                                     (SEQ,), [(WIDE,)], DerivationError),
    "tensor_engine.primitives.base:attr_axes": guards(lambda i: base.attr_axes(*_transformer_contract(), i, "over"),
                                                      (0,), [(None,)], DerivationError),
    "tensor_engine.primitives.base:feature_axis": guards(base.feature_axis, ((DIMS[0], DIMS[1]), (DIMS[1],), 1),
                                                         [((DIMS[0], DIMS[1]), (DIMS[2],), 1)], DerivationError),
    "tensor_engine.primitives.base:first_step_keys": guards(_keys, (4,), [(3,)], UnsupportedFirstStepError),
    "tensor_engine.primitives.base:mapped_parameter": guards(base.mapped_parameter, (_map([2.0] * 3), 1.0),
                                                             [(_map([1.0, 2.0, 3.0]), 1.0)], DerivationError),
    "tensor_engine.primitives.base:read_pairs": guards(_read_pairs, (SEQ,), [(WIDE,)], DerivationError),
    "tensor_engine.primitives.base:refuse_unknown_gain": guards(_gain, (None,), [("normal",)], FirstStepRefused),
    "tensor_engine.primitives.base:visible_counts": guards(_visible, (_pairs(SEQ),), [(None,)], DerivationError),
    "tensor_engine.primitives.base:weights_logits": guards(_weights_logits, (False,), [(True,)], DerivationError),
    "tensor_engine.primitives.base:weight_gradient": guards(lambda kw: _gradient(**kw), ({"spans": (ONE,)},), [
        ({"effective": WIDE},), ({"share": WIDE},), ({"spans": (WIDE,)},)]),
}



# ----- primitives.reshape ---------------------------------------------------------------------------------------------
_DIMS = Graph()
A, B, AB = _DIMS.dim("a", base_size=2), _DIMS.dim("b", base_size=3), _DIMS.dim("ab", base_size=6)
RESHAPE = Reshape()


def reshape_op(attrs, before=(A, B), after=(A, B), layout=None):
    x = SimpleNamespace(name="x", dims=before, physical_layout=layout, placement=None, producer=None)
    return SimpleNamespace(kind="reshape", attrs=attrs, inputs=(x,),
                           output=SimpleNamespace(name="y", dims=after, physical_layout=None, placement=None))


def _sliced(pick):
    g = Graph()
    x = g.input("x", g.dim("a"), encoding="dense")
    return Reshape.slice(g, x, x.dims, "s", position_index=pick)


def _reshaped(width: int, order=None):
    """``x`` (a, b) fixed regrouped to one dim growing as width^``width``, read in ``order``."""
    g = Graph()
    x = g.input("x", (g.dim("a", base_size=2), g.dim("b", base_size=3)), encoding="dense")
    return Reshape.reshape(g, x, (g.dim("ab", width=width, base_size=6),), "r", order)


RUN_CTX = SimpleNamespace(size=lambda dim: dim.base_size, runtime_size=lambda name, axis: 3)


def _run(attrs, before=(A, B), after=(A, B), shape=(2, 2, 3)):
    return RESHAPE.run(reshape_op(attrs, before, after), [torch.ones(shape)], None, RUN_CTX)


def _limit(attrs, kept=True):
    """`Reshape.limit` of a pairwise (B, P, K) input whose fixed map keeps (``kept``) its leading axes, or not."""
    x = SimpleNamespace(mask=None, pairwise=True, shape=(2, 3, 4), axes=("B", "P", "K", A))
    model = SimpleNamespace(fn=lambda op: None, layout=SimpleNamespace(base={}),
                            fixed_map=lambda *args, **kwargs: SimpleNamespace(shape=(2, 3, 4) if kept else (9, 9, 9)))
    return RESHAPE.limit(reshape_op(attrs, (A,), (A,)), model, [x], 0, "y")


def _packed_limit(mask):
    """`Reshape.limit` of a tensor with key mask ``mask`` unpacked from a physical layout holding a x b in one axis."""
    op = reshape_op({}, layout=("batch", ("mul", A, B)))
    op.output.physical_layout = ("batch", A, B)
    model = SimpleNamespace(linear_map=lambda *args: None)
    return RESHAPE.limit(op, model, [SimpleNamespace(mask=mask)], 0, "y")


RESHAPE_PLANTS = {
    "tensor_engine.primitives.reshape:Reshape._executed_links": guards(
        lambda order: RESHAPE._executed_links(reshape_op({"order": order}), ("batch", A, B)), ((0, 1, 2),),
        [((0, 1),)], DerivationError),
    "tensor_engine.primitives.reshape:Reshape.axis_links": guards(
        lambda attrs, before, layout, after=(A, B): RESHAPE.axis_links(reshape_op(attrs, before, after, layout)),
        ({"order": (0, 1, 2, 3)}, (A, B), None),
        [({"order": (0, 1, 2, 3)}, (A, A), None), ({"order": (0, 1, 2)}, (A, B), None),
         ({"physical_index": (2, 0)}, (A, B), None, (B,))], DerivationError) + guards(
        lambda layout: RESHAPE.axis_links(reshape_op({}, layout=layout)), (("batch", A, B),), [(("batch", B, A),)],
        DerivationError),
    "tensor_engine.primitives.reshape:Reshape.limit": guards(
        _limit, ({},),
        [({"physical_index": (0, 0)},), ({"order": (0, 2, 1, 3)},), ({}, False)], LimitRefusal) + guards(
        _packed_limit, (None,), [(torch.ones(2),)], LimitRefusal),
    "tensor_engine.primitives.reshape:Reshape.slice": guards(_sliced, ((1, 0),), [
        (0,), (slice(0, 1),), ([1],), ((1, True),), ((1, [True, False, True, False]),), ((1, [True, 2]),),
        ((1, np.array([True, False, True, False])),), ((1, torch.tensor([True, False, True, False])),)]),
    "tensor_engine.primitives.reshape:Reshape.reshape": guards(_reshaped, (0, (1, 0)), [(1,), (0, (0, 0))]),
    "tensor_engine.primitives.reshape:_run": (
        *guards(_run, ({"physical_shape": (2, 2, 3)},), [({"physical_shape": (2, 5)},)]),
        *guards(lambda attrs, after: _run(attrs, (A,), after, (2, 4, 2)), ({"position_index": (1, 0)}, (A,)),
                [({"position_index": (1, 0)}, (B,))]),
        *guards(lambda attrs, after: _run(attrs, (A,), after, (2, 4, 2)), ({"slice": True}, (A,)),
                [({"slice": True}, (B,))], UnsupportedMeasurementError)),
    "tensor_engine.primitives.reshape:_run.<locals>.runtime_extent": guards(
        lambda leaf: _run({"physical_shape": (2, 2, leaf)}), (("input", "x", 1),), [("seq",)]),
    "tensor_engine.primitives.reshape:_features": guards(
        lambda layout: reshape_module._features(SimpleNamespace(name="t", dims=(A, B)), layout), (("batch", A, B),),
        [(("batch", B, A),)], DerivationError),
    "tensor_engine.primitives.reshape:_linked": guards(
        lambda before, pairs: reshape_module._linked(reshape_op({}), before, ("batch", A, B), pairs),
        (("batch", A, B), [(0, 0), (1, 1), (2, 2)]),
        [(("batch", ("mul", A, B)), [(1, 1)]), (("batch", A, B), [(0, 0), (1, 2)])], DerivationError),
}



# ----- primitives.mix -------------------------------------------------------------------------------------------------
def _mixed(width: int = 1, targets: bool = True, keys=None, copies: bool = True):
    """`step_constants` under Adam of a mix of values (copies of an embedding, else their own map; along d growing as
    width^``width``) by sigmoid weights of the tokens over n (``targets``: onto n targets), per (query, key) pair with
    ``keys``."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=width), g.dim("n")
    tokens = g.input("tokens", vocab)
    weights = g.act(g.linear(tokens, (n, n) if targets else (n,), "W_res"), "sigmoid", name="B")
    values = (g.expand(g.linear(tokens, d, "embed"), (n, d), "copies", new=(0,)) if copies else
              g.linear(tokens, (n, d), "V"))
    g.loss(g.linear(g.mix(weights, values, n, "mixed", keys=keys), vocab, "head"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(MHC_BASE, V._ratios_of({"width": 1}), {}))
    return step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)


def _paired_first_step():
    """`Mix.first_step` on pair values (the prediction pass refuses their mixed Gram sorts before reaching it)."""
    g = Graph()
    n, d = g.dim("n"), g.dim("d")
    op = g.mix(g.input("w", n, encoding="dense"), g.input("v", (n, d), encoding="dense"), n, "m", keys=SEQ).producer
    return Mix().first_step(op, [], None, None)


def _mix_built(weights, values, over, keys=None):
    g = Graph()
    n, t, d = g.dim("n"), g.dim("t"), g.dim("d")
    dims = {"n": n, "t": t, "d": d}
    w, v = (g.input(name, tuple(dims[c] for c in spec), encoding="dense") for name, spec in (("w", weights),
                                                                                            ("v", values)))
    return Mix.mix(g, w, v, tuple(dims[c] for c in over), "m", keys=keys)


class _Mixed(nn.Module):
    """``mix`` of sigmoid weights over 4 and values (4, width): as is ("clean"), along positions ("position"), the
    weights broadcast over a feature axis of the values ("feature")."""

    def __init__(self, width: int, case: str = "clean"):
        super().__init__()
        self.width, self.case = width, case
        self.gate, self.head = nn.Linear(width, 4), nn.Linear(width, 8)
        self.values, self.wide = nn.Linear(width, 4 * width), nn.Linear(width, 8 * width)

    def forward(self, x):
        b, t, _ = x.shape
        w = torch.sigmoid(self.gate(x))
        v = self.values(x).view(b, t, 4, self.width)
        if self.case == "position":
            return self.head(mix(w.transpose(1, 2), v.transpose(1, 2)))
        if self.case == "feature":
            return self.head(mix(w[:, :, None, :], self.wide(x).view(b, t, 2, 4, self.width)).sum(2))
        return self.head(mix(w, v))


def _mix_traced(case: str):
    return trace(lambda width: _Mixed(width, case), lambda m: (torch.randn(2, 3, m.width),), (8, 16), {"x": "BTF"})


def _axis(role: str, dim=None):
    return SimpleNamespace(role=role, dim=dim)


def _misplaced():
    """`Mix.trace` of values whose axis after the leading ones is not the weights' summed one."""
    weights = SimpleNamespace(axes=[_axis("batch"), _axis("pos"), _axis("feat", A)])
    values = SimpleNamespace(axes=[_axis("batch"), _axis("pos"), _axis("feat", B), _axis("feat", AB)])
    return Mix().trace(None, SimpleNamespace(name="m"), (weights, values))


def _mixed_stream_backward(gradient):
    """`mixed_stream`'s backward over one source into four targets (`hyper_residual`'s write) on an output gradient
    ``gradient`` of Stat fields over the targets: a read, an unread along, an unread share or an oblique one."""
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    ctx = SimpleNamespace(size=lambda dim: MHC_BASE[dim.name],
                          numel=lambda dims: math.prod(MHC_BASE[dim.name] for dim in dims), factor=lambda op: 1.0)
    sc = StepContext(ctx, batch=1, seq_len=1, tracked=frozenset())
    _, backward, _ = mixed_stream(sc, op, Stat(1.0, along=Along(0.5)), Stat(1.0, along=Along(0.0)), 1, 4, 256, 1.0)
    return backward(Stat(1.0, **{"along": Along(0.0, np.eye(4)), "radial": 1.0, **gradient}))


MIX = {
    "tensor_engine.primitives.mix:mixed_stream.<locals>.backward": guards(
        _mixed_stream_backward, ({},), [({"along": None},), ({"radial": None},), ({"oblique": True},)],
        UnsupportedFirstStepError),
    "tensor_engine.primitives.mix:Mix.first_step": (
        *guards(lambda kw: _mixed(**kw), ({"targets": False},), [({},)], FirstStepRefused),
        *guards(lambda targets: _mixed(width=0, copies=False, targets=targets), (False,), [(True,)], FirstStepRefused),
        Plant(_paired_first_step, lambda: _mixed(targets=False), raises=FirstStepRefused)),
    "tensor_engine.primitives.mix:Mix.mix": guards(_mix_built, ("n", "nd", "n"), [
        ("n", "nd", ""), ("tn", "nd", "n"), ("nt", "dn", "n"), ("nt", "nd", "n", SEQ)],
        (ValueError, ValueError, ValueError, DerivationError)),
    "tensor_engine.primitives.mix:Mix.trace": (
        *guards(_mix_traced, ("clean",), [("position",), ("feature",)], FrontendError),
        Plant(_misplaced, lambda: _mix_traced("clean"), raises=FrontendError)),
}



# ----- crossover ------------------------------------------------------------------------------------------------------
def _crossover(**fields) -> Crossover:
    return replace(coverage_crossover(8, 2), **fields)


def _reach(**fields) -> Reach:
    return Reach(**{"crossover": coverage_crossover(8, 2), "direction": "lowers", "coefficient": Fraction(1)} | fields)


def _shrunk_coverage(shrunk: bool):
    """`coverage_max_ratio` of a coverage certified from its ray's endpoint box (a slope within 1 all along), its
    interval exponential (``shrunk``) enclosing values 1e3 times too small: the box then misses the ray."""
    real = crossover.exp
    with mock.patch.object(crossover, "exp", lambda x: real(x) * I.of(Fraction(1, 1000))) if shrunk else \
            contextlib.nullcontext():
        return crossover.coverage_max_ratio(coverage_crossover(8, 2), 1.0)


ABOVE = {"holds": "above", "kind": "sum"}
# an undetermined law's crossover (`Crossover.unlocated`)
LAW = {"kind": "identity", "holds": "above", "regime": "step one", "crossover": None, "constant": None,
       "conservative": True}
CROSSOVER = {
    "tensor_engine.crossover:Crossover.__post_init__": guards(lambda kw: _crossover(**kw), ({},), [
        ({"holds": "sideways"},), ({"regime": "bogus"},), ({"kind": "sum"},), ({"held": (("depth", 2.0),)},)]) + guards(
        lambda span: _crossover(**LAW, span=span), ((0.0, math.inf),), [((0.0, 1.0),)]),
    "tensor_engine.crossover:Crossover.applies": guards(lambda step: _crossover().applies(step), (1,), [(0,)]),
    "tensor_engine.crossover:Crossover.min_ratio": guards(
        lambda leading: _crossover(**ABOVE, leading=Fraction(leading), dropped=Fraction(0)).min_ratio(0.1), (1,),
        [(-1,)]),
    "tensor_engine.crossover:Reach.__post_init__": guards(lambda kw: _reach(**kw), ({},), [
        ({"coefficient": None},), ({"coefficient": None, "why": "w", "cycle": True},),
        ({"coefficient": None, "why": "w", "tied": True},)]),
    "tensor_engine.crossover:Reach.law": guards(lambda tied: _reach(tied=tied).law(), (False,), [(True,)]),
    "tensor_engine.crossover:coverage_max_ratio": guards(
        lambda draws, covered: crossover.coverage_max_ratio(coverage_crossover(draws, covered), 0.1), (8, 2), [(2, 8)],
        DerivationError),
    "tensor_engine.crossover:coverage_max_ratio.<locals>.at": guards(_shrunk_coverage, (False,), [(True,)],
                                                                      ArithmeticError),
}



# ----- param_geometry -------------------------------------------------------------------------------------------------
def _use_read(roles=None):
    """`_use_read` of the MLP's first linear use, its primitive's roles ``roles`` (None: its own)."""
    op = next(op for op in M.mlp().ops if op.kind == "linear")
    with mock.patch.object(type(of(op)), "param_roles", return_value=roles) if roles else contextlib.nullcontext():
        return PG._use_read(op, False)


def _spectral(kind="spectral"):
    return replace(PG.param_geometry(M.mlp())["W_h1"].norm, kind=kind)


def _geometry(*uses):
    """`_param_geometry` of `tied_roundtrip` with W's uses declaring ``uses`` (one per use, then left as built)."""
    g = M.tied_roundtrip()
    for op, count in zip((op for op in g.ops if op.param is not None and op.param.name == "W"), uses):
        op.attrs["uses"] = count
    return PG._param_geometry(g)


VOCAB = Mono.of(vocab=1)


def _step_count(step_batch: Fraction):
    g = Graph()
    g.step_batch = step_batch
    return PG.step_count(g, 3, "W")


PARAM_GEOMETRY = {
    "tensor_engine.param_geometry:ParamGeometry._lookup_rows": guards(
        lambda uses: PG.ParamGeometry(VOCAB, ONE, lookup_only=True, uses=uses)._lookup_rows, (VOCAB,), [(SEQ,)],
        DerivationError),
    "tensor_engine.param_geometry:_use_read": guards(_use_read, (), [(("out",),)]),
    "tensor_engine.param_geometry:norm_value": guards(lambda kind: PG.norm_value(_spectral(kind), 0, torch.eye(4)),
                                                      ("spectral",), [(None,)], DerivationError),
    "tensor_engine.param_geometry:_param_geometry": guards(_geometry, (), [(-WIDE,), (WIDE, SEQ)],
                                                           (ValueError, DerivationError)),
    "tensor_engine.param_geometry:routed_share": guards(PG.routed_share, (4, Fraction(1, 2), "w"),
                                                        [(3, Fraction(1, 2), "w")], DerivationError),
    "tensor_engine.param_geometry:slice_bounds": guards(PG.slice_bounds, ((Fraction(1, 3), Fraction(2, 3)), 6),
                                                        [((Fraction(1, 3), Fraction(2, 3)), 4)]),
    "tensor_engine.param_geometry:step_count": guards(_step_count, (Fraction(2),), [(Fraction(1, 2),)], DerivationError),
    "tensor_engine.param_geometry:spectral_factor": guards(
        lambda kind: PG.spectral_factor(_spectral(kind), 0, (4, 4)), ("spectral",), [(None,)], DerivationError),
    "tensor_engine.param_geometry:summed": guards(lambda *counts: PG.summed("uses", counts), ((WIDE, 1), (ONE, 1)),
                                                  [((WIDE, 1), (SEQ, 1))], DerivationError),
}



# ----- fx_rewrites ----------------------------------------------------------------------------------------------------
def _gm(body) -> torch.fx.GraphModule:
    """``body`` (a function of two tensors) traced by fx."""
    return torch.fx.symbolic_trace(_Body(body))


class _Body(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, a, b):
        return self.body(a, b)


def _equation(literal: bool):
    gm = _gm(lambda a, b: torch.einsum("ij,jk->ik", a, b))
    if not literal:
        node = next(node for node in gm.graph.nodes if node.target is torch.einsum)
        node.args = (node.args[1], *node.args[1:])
    return fx_rewrites.einsums_as_matmul(gm)


def _stacked(listed: bool):
    gm = _gm(lambda a, b: torch.stack([a, b]))
    if not listed:
        node = next(node for node in gm.graph.nodes if node.target is torch.stack)
        node.args = (node.args[0][0],)
    return fx_rewrites.stacks_as_cat(gm)


FX_REWRITES = {
    "tensor_engine.fx_rewrites:_fake_shapes": guards(
        lambda inner: fx_rewrites._fake_shapes(_gm(lambda a, b: a @ b), (torch.ones(2, 3), torch.ones(inner, 4))),
        (3,), [(5,)], FrontendError),
    "tensor_engine.fx_rewrites:einsum_plan": guards(lambda equation, count=2: fx_rewrites.einsum_plan(
        "e", equation, count), ("ij,jk->ik",), [("ij,jk",), ("ij->ij",), ("ii,ij->j",), ("ij->i", 1),
                                               ("ijk,jkl->il",)], FrontendError),
    "tensor_engine.fx_rewrites:einsums_as_matmul": guards(_equation, (True,), [(False,)], FrontendError),
    "tensor_engine.fx_rewrites:stacks_as_cat": guards(_stacked, (True,), [(False,)], FrontendError),
}



# ----- tp.series ------------------------------------------------------------------------------------------------------
def _smooth(**options):
    """`smooth` of the identity on a series of orders 0 and -1/100 (its window: ``options``)."""
    x = Series.of(torch.ones(3))
    x.add_term(Fraction(-1, 100), torch.ones(3), {})
    return series.smooth(lambda a: a, [x], [None], **options)


SERIES = {
    "tensor_engine.tp.series:Series.value_rms": guards(
        lambda floor: Series(floor=floor).value_rms(2.0) if floor else Series.of(torch.ones(3)).value_rms(2.0),
        (None,), [(series.Floor(Fraction(0)),)], LimitRefusal),
    "tensor_engine.tp.series:_shape_of": guards(lambda like: series._shape_of(Series(), like), (torch.ones(2),),
                                                [(None,)]),
    "tensor_engine.tp.series:l2_clamp_branches": guards(
        lambda eps: series.l2_clamp_branches(Series.of(torch.ones(2, 3)), lambda t: t.sum(-1), eps,
                                             series.Scalar(1.0), torch.ones(2, 3)), (1.0,), [(-1.0,)]),
    "tensor_engine.tp.series:smooth": (
        *guards(lambda kw: _smooth(**kw), ({"active": [True], "roles": [None]},), [
            ({"active": [True, True]},), ({"roles": ["bogus"]},)]),
        *guards(lambda window: _smooth(window=window, all_orders=True), (Fraction(1, 10),), [(Fraction(10),)],
                LimitRefusal)),
}


# ----- score_clip -----------------------------------------------------------------------------------------------------
def _score(kind: str):
    """`clip_plan` of a contraction of feature concatenations: two along different contracted axes ("axes"), or one
    projection paired with a scalable part and with an unscalable one ("overlap"); else `concatenated_score`'s."""
    if kind not in ("axes", "overlap"):
        return clip_plan(*concatenated_score(**{"clean": {"shared_parts": True}, "one_sided": {"one_sided": True},
                                               "counts": {"counts": (2, 1)}, "incompatible": {"incompatible": True},
                                               "unscalable": {"unscalable": True}}[kind]))
    g = Graph()
    x = g.input("x", g.dim("source"), encoding="dense")
    if kind == "axes":
        c1, c2, h = g.dim("c1", base_size=4), g.dim("c2", base_size=4), g.dim("h", base_size=2)
        q = g.concat([g.linear(x, (h, c2), f"W_q{i}") for i in range(2)], (c1, c2), "q")
        k = g.concat([g.linear(x, (c1, h), f"W_k{i}") for i in range(2)], (c1, c2), "k")
        over = (c1, c2)
    else:
        first, combined = g.dim("first", base_size=2), g.dim("combined", base_size=4)
        shared = g.linear(x, first, "W_q")
        q = g.concat([shared, shared], (combined,), "q")
        k = g.concat([g.linear(x, first, "W_k0"), g.norm(g.linear(x, first, "W_k1"), "unit", gain=False)],
                     (combined,), "k")
        over = combined
    score = g.contract(q, k, over=over, name="score", scale=ONE)
    g.loss(score)
    return clip_plan(g, score.producer)


SCORE_CLIP = {
    "tensor_engine.score_clip:_score_components": guards(_score, ("clean",), [
        ("one_sided",), ("axes",), ("counts",), ("incompatible",)], DerivationError),
    "tensor_engine.score_clip:clip_plan": guards(_score, ("clean",), [("unscalable",), ("overlap",)],
                                                 DerivationError),
}


# ----- rulelang -------------------------------------------------------------------------------------------------------
RULELANG = {
    "tensor_engine.rulelang:Acting.__post_init__": guards(
        lambda e, grown: rulelang.Acting(e, (0,), grown, True), (rulelang.Cat(X, X), (1,)),
        [(rulelang.Cat(X, X), (0,)), (rulelang.Cat(X, X), (5,))]) + guards(     # a claim present, and a bare leaf
        lambda e: rulelang.Acting(e, (0,), (1,), True), (rulelang.present("GAIN_DELTA", sigma=X),), [(X,)], TypeError),
    "tensor_engine.rulelang:Fail.__init__": guards(lambda arg: rulelang.Fail("w", a=arg), (X,),
                                                   [(rulelang.Fail("inner"),)]),
    "tensor_engine.rulelang:RuleSet.__post_init__": guards(
        lambda first: rulelang.RuleSet("r", X, X, rulelang.Each(X, first)), (0,), [(1,)]),
}


# ----- primitives.scale -----------------------------------------------------------------------------------------------
SCALE = PRIMITIVES["scale"]


def _scale_op(table=None):
    return SimpleNamespace(attrs={} if table is None else {"table_value": table}, output=SimpleNamespace(name="s"))


def _scale_limit(table):
    """`Scale.limit` of masked scores through the per-entry ``table``."""
    x = SimpleNamespace(mask=torch.zeros(2), pairwise=False, axes=(), shape=(2,),
                        zeros=lambda dtype: torch.zeros(2, dtype=dtype))
    model = SimpleNamespace(dtype=torch.float64, context=lambda op: None, check_table=lambda *args: None,
                            factor=lambda op: series.Scalar(1.0), linear_map=lambda op, x, fn, name: x,
                            tape=SimpleNamespace(scale=lambda x, factor, name: x))
    return SCALE.limit(_scale_op(table), model, [x], 0, "s")


SCALE_PLANTS = {
    "tensor_engine.primitives.scale:Scale.limit": guards(_scale_limit, ([2.0, 1.0],), [([0.0, 1.0],)], LimitRefusal),
    "tensor_engine.primitives.scale:Scale.limit_fluctuation": guards(
        lambda table: SCALE.limit_fluctuation(_scale_op(table), SimpleNamespace(factor=lambda op: series.Scalar(2.0)),
                                              0, Fraction(0), 1.0), (None,), [([0.0, 1.0],)], LimitRefusal),
}


# ----- grades, the strict feasibility LP, depth push, formats, top-k regions ------------------------------------------
STATE = grades.State("g", grades.Grade(first=1))
SIZE = grades.Norm(STATE, "|g|")
STRICT = (((Fraction(1),), Fraction(1), True),)      # x < 1
EMPTY = (((Fraction(1),), Fraction(0), True), ((Fraction(-1),), Fraction(0), True))      # x < 0 < x


def _strict(fault: str | None = None, system=STRICT):
    """`_strict_witness_uncached` of ``system``, its LP without a finite optimum ("unbounded"), or its rational point
    and vertex at a zero margin against a positive dual bound ("disagree")."""
    unbounded = SimpleNamespace(status="unbounded", optimal=False, x=None, dual=None)
    patches = {"unbounded": {"maximize": mock.patch.object(PA.Polyhedron, "maximize", return_value=unbounded)},
               "disagree": {name: mock.patch.object(PA, name, return_value={0: Fraction(0), 1: Fraction(0)})
                            for name in ("rational_point", "vertex")}}.get(fault, {})
    with contextlib.ExitStack() as stack:
        for patch in patches.values():
            stack.enter_context(patch)
        return PA._strict_witness_uncached(system)


def _pushed(start: str):
    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.input("x", d, encoding="dense")
    stack = {"stack": lambda: g.depth_stack(x, "stack", depth=Mono.of(depth=1)),
             "stream": lambda: g.stream(x, "stream", depth=Mono.of(depth=1)), "input": lambda: x}[start]()
    return DepthPush.depth_push(g, stack, g.input("entry", d, encoding="dense"), "push")


def _derived_scale(table=None, excluded=None):
    """`Primitive.first_step` of a scale op: derived from its term; ``table``: a recorded per-entry table (outside the
    class), ``excluded``: the kind states an exclusion."""
    g = Graph()
    y = g.scale(g.input("x", g.dim("d"), encoding="dense"), factor=Mono())
    op = y.producer
    if table is not None:
        op.attrs["table_value"] = table
    with mock.patch.object(type(of(op)), "first_step_excluded", excluded):
        return base.Primitive.first_step(of(op), op, [Stat(1.0)], None, SimpleNamespace(ctx=SimpleNamespace(
            factor=lambda _: 2.0)))


def _derived_product(repeated=False):
    """`Primitive.first_step` of a mul op, derived from its term; ``repeated``: its first input twice, whose factors are
    not independent."""
    g = Graph()
    d = g.dim("d")
    op = g.mul(g.input("a", d, encoding="dense"), g.input("b", d, encoding="dense"), "ab").producer
    defn = of(op).defn(op)
    if repeated:
        first, _ = defn.out.args
        defn = replace(defn, out=term.co("mul", first, first))
    with mock.patch.object(type(of(op)), "defn", lambda self, _: defn):
        ctx = SimpleNamespace(size=lambda dim: 4, numel=lambda dims: 4 ** len(dims), factor=lambda _: 1.0)
        return base.Primitive.first_step(of(op), op, [Stat(1.0), Stat(1.0)], None,
                                         StepContext(ctx, batch=2, seq_len=3, tracked=frozenset()))


@cache
def _attention_calls():
    """Every `Primitive.first_step` call's arguments of the attention block's first step."""
    return [a for a, _ in calls(base.Primitive, "first_step",
                                test_first_step_runs_through_attention_layer_norm_and_an_activation)]


def _attention_step(kind: str):
    """The first ``kind`` op's `Primitive.first_step` arguments there."""
    return next(a for a in _attention_calls() if a[1].kind == kind)


@cache
def _parameter_calls():
    """Every `Primitive.first_step` call's arguments of a width-32 net with a drawn bias and a gain."""
    g = Graph()
    w = g.dim("width", width=1)
    h = g.gain(g.bias(g.linear(g.input("x", g.dim("in"), encoding="dense"), w, "W"), "b", zero_init=False), "g", (w,))
    g.loss(g.linear(h, g.dim("classes"), "Wo"), CROSS_ENTROPY)
    base_sizes = {"in": 16, "width": 32, "classes": 8}
    return [a for a, _ in calls(base.Primitive, "first_step", lambda: predict(g, ADAM, base_sizes, {}, 2, 4))]


def _parameter_step(kind: str, out_of=None, reread: bool = False):
    """`Primitive.first_step` at the net's bias or gain, its term replaced by ``out_of(term)`` (a combination no kind
    builds), its input's facts naming the parameter among its atoms where ``reread``."""
    primitive, op, xs, y, sc = next(a for a in _parameter_calls() if a[1].kind == kind)
    if reread:
        name = op.inputs[0].name
        sc = replace(sc, facts=replace(sc.facts, atoms={**sc.facts.atoms,
                                                        name: sc.facts.atoms[name] | {op.param.name}}))
    defn = primitive.defn(op)
    if out_of is not None:
        defn = replace(defn, out=out_of(defn.out))
    with mock.patch.object(type(primitive), "defn", lambda self, o: defn):
        return base.Primitive.first_step(primitive, op, xs, y, sc)


def _unlabelled(out):
    return replace(out, labels=out.labels[:-1])


def _offset_step(table: bool):
    """`Primitive.first_step` of x + c, c a scalar or (``table``) a recorded table, for a Gaussian x."""
    g = Graph()
    op = g.offset(g.input("x", g.dim("d"), encoding="dense"), "shifted", value=1.0).producer
    if table:
        del op.attrs["value"]
        op.attrs["table_value"] = [1.0]
    return base.Primitive.first_step(PRIMITIVES["offset"], op, [Stat(1.0)], None,
                                     StepContext(context(), 2, 4, frozenset()))


def _led(out):
    """``out`` over a positioned lead axis (a layout's extra leading dim) in front of its labels."""
    lead = term.Label("lead", term.POSITION, out.labels[-1].dim)
    return replace(out, labels=(lead, *out.labels),
                   args=tuple(replace(a, labels=(lead, *a.labels)) if isinstance(a, term.Input) else a
                              for a in out.args))


def _activation_step(mean: float = 0.0, broken: bool = False, fn: str | None = None):
    """`Primitive.first_step` at that relu: its input's derived mean along its fixed axes replaced by ``mean`` (the
    Gaussian moments read it zero), its term's labels not its input's where ``broken``, its function ``fn``."""
    primitive, op, xs, y, sc = _attention_step("act")
    defn = primitive.defn(op)
    if fn is not None:
        defn = replace(defn, out=replace(defn.out, fn=fn))
    if broken:
        defn = replace(defn, out=replace(defn.out, labels=defn.out.labels[:-1]))
    with mock.patch.object(type(primitive), "defn", lambda self, o: defn):
        return base.Primitive.first_step(primitive, op, [replace(xs[0], along=Along(mean))], y, sc)


def _stub_step(out_of):
    """`Primitive.first_step` at that residual with its term replaced by ``out_of(stream, branch)`` (a combination no
    kind builds)."""
    primitive, op, xs, y, sc = _attention_step("residual")
    defn = term.Defn(out_of(*pointwise.inputs(op)), lambda inputs, w, ctx: inputs[0])
    with mock.patch.object(type(primitive), "defn", lambda self, o: defn):
        return base.Primitive.first_step(primitive, op, xs, y, sc)


def _two_growths(split: bool):
    """The stream and a branch of the multiplier's growth, or the stream under two growths."""
    return _stub_step(lambda a, b: term.co("add", a, term.co("mul", a if split else b, term.Fac())))


def _labelled(fn: str, broken: bool):
    """``fn`` of the stream and branch, the branch's labels not the sum's where ``broken``."""
    def out(a, b):
        last = replace(b, labels=a.labels[:-1]) if broken else b
        return term.Co(labels=a.labels, fn=fn, args=(last,) if fn == "neg" else (a, last))
    return _stub_step(out)


def _residual_step(normalized=False, same=False):
    primitive, op, xs, y, sc = _attention_step("residual")
    if normalized:
        op = stack_ops()[0]
    if same:
        op = replace(op, inputs=(op.inputs[0], op.inputs[0]))
    return base.Primitive.first_step(primitive, op, xs, y, sc)


REST = {
    "tensor_engine.primitives.base:Primitive.first_step": (
        Plant(lambda: _derived_scale(table=[1.0, 2.0]), _derived_scale, raises=UnsupportedFirstStepError),
        Plant(lambda: _derived_scale(excluded="stated"), _derived_scale, raises=UnsupportedFirstStepError),
        Plant(lambda: _derived_product(True), _derived_product, raises=UnsupportedFirstStepError),
        Plant(lambda: _two_growths(True), lambda: _two_growths(False), raises=UnsupportedFirstStepError),
        *(Plant(lambda fn=fn: _labelled(fn, True), lambda fn=fn: _labelled(fn, False), raises=UnsupportedFirstStepError)
          for fn in ("add", "neg")),
        Plant(lambda: _residual_step(normalized=True), _residual_step, raises=UnsupportedFirstStepError),
        Plant(lambda: _residual_step(same=True), _residual_step, raises=UnsupportedFirstStepError),
        Plant(lambda: _activation_step(broken=True), lambda: _activation_step(fn="leaky_relu@0.2"),
              raises=UnsupportedFirstStepError),
        *(Plant(lambda kind=kind, f=f: _parameter_step(kind, f), lambda kind=kind: _parameter_step(kind),
                raises=UnsupportedFirstStepError)
          for kind, f in (("bias", _unlabelled), ("gain", _unlabelled), ("bias", _led))),
        Plant(lambda: _offset_step(True), lambda: _offset_step(False), raises=UnsupportedFirstStepError),
        Plant(lambda: _parameter_step("bias", reread=True), lambda: _parameter_step("bias"), raises=UnsupportedFirstStepError)),
    "tensor_engine.step_constants:pointwise_rule": Plant(lambda: _activation_step(0.5), lambda: _activation_step(0.0),
                                                         raises=UnsupportedFirstStepError),
    "tensor_engine.grades:Expression.grade": guards(lambda e: e.grade, (STATE,),
                                                    [(grades.Polynomial(STATE, (1, 3), 1),)], grades.GradeError),
    "tensor_engine.grades:Expression.powers_of": guards(lambda e, node: e.powers_of(node), (SIZE, STATE),
                                                        [(STATE, SIZE)], grades.GradeError),
    "tensor_engine.grades:Expression.without": guards(lambda e: e.without((SIZE,)), (SIZE,), [(STATE,)],
                                                      grades.GradeError),
    "tensor_engine._parametric_affine:_strict_witness_uncached": (
        *guards(_strict, (), [("unbounded",)]), *guards(_strict, (None, EMPTY), [("disagree",)])),
    "tensor_engine.primitives.depth_push:DepthPush.depth_push": guards(_pushed, ("stack",), [("input",),
                                                                                              ("stream",)]),
    "tensor_engine.formats:Format.round": guards(E4M3.round, (Fraction(1, 3),), [(Fraction(1000),)]),
    "tensor_engine.topk_dispatch:_Region.__init__": Plant(
        lambda: trace(lambda width: Selection(width, largest=False), MOE_TOKENS, (8, 16), {"tokens": "BT"}),
        moe_trace, raises=FrontendError),
}

PLANTS = (VALIDATE | BASE | RESHAPE_PLANTS | MIX | CROSSOVER | PARAM_GEOMETRY | FX_REWRITES | SERIES
          | SCORE_CLIP | RULELANG | SCALE_PLANTS | REST)

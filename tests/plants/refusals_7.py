"""Planted faults of the engine's refusals: the measurement layer's gates and recorders, the kappa probes, the primitive
base and reshape / mix / scale rules, crossovers, parameter geometry, the fx rewrites, series, score clipping, the rule
language, grades, the strict feasibility LP, depth push, formats and the top-k regions."""
from __future__ import annotations

import contextlib
import math
from fractions import Fraction
from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, rules
from tensor_engine.assumptions import Assumptions, DENSE_GRADIENT_SUPPORT, DataLaw
from tensor_engine import (_parametric_affine as PA, crossover, fx_rewrites, grades, onset, param_geometry as PG,
                           rulelang, solve)
from tensor_engine import validate as V
from tensor_engine.crossover import Crossover, Reach
from tensor_engine.claims import ATTENTION_AVERAGE_ENERGY, ATTENTION_VALUE_WEIGHT_GRADIENT, CLAIMS
from tensor_engine.claims.core import PROBABILITY_WEIGHTS
from tensor_engine.errors import (DerivationError, FirstStepRefused, FrontendError, LimitRefusal, NoLimit,
                                  UnsupportedMeasurementError)
from tensor_engine.exponents import ONE
from tensor_engine.graph import Dim
from tensor_engine.primitives import PRIMITIVES, base, of
from tensor_engine.primitives import reshape as reshape_module
from tensor_engine.primitives.base import Moments, UnsupportedFirstStepError
from tensor_engine.primitives.depth_push import DepthPush
from tensor_engine.primitives.mix import Mix, mix
from tensor_engine.primitives.reshape import Reshape
from tensor_engine.formats import E4M3
from tensor_engine.frontend import _symbolic_trace, trace
from tensor_engine.intervals import I
from tensor_engine.model_zoo import models as M
from tensor_engine.objectives import CROSS_ENTROPY, MSE, Objective
from tensor_engine.parameterization import parameterize
from tensor_engine.rulelang import X
from tensor_engine.score_clip import clip_plan
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import Context
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.tp import kappa, series
from tensor_engine.tp.series import Series
from tensor_engine.validate import UPPER, Check, Deviation, GradientPass, Use, UserModule, _ModuleRecorder
from tests.first_step_mhc_cases import BASE as MHC_BASE, _predict as mhc_predict
from tests.plants import Plant, calls as mock_calls, guards
from tests.plants.refusals_6 import mlp_derivation
from tests.plants.floors import _pool_premised
from tests.plants.validate import AT
from tests.test_bounds_rank import AUTO_MUON, FEEDS, _fed, _measured
from tests.test_crossovers import _coverage as coverage_crossover, _floored, listed, sign_with
from tests.test_frontend_moe import TOKENS as MOE_TOKENS, _Selection as Selection, _trace as moe_trace
from tests.test_kappa_radial import model as radial_model
from tests.test_tp_kappa import _estimate as estimate
from tests.test_update_norms import _concatenated_score as concatenated_score
from tests.tp_kappa_helpers import CONSTANT_BASE, MLP_BASE as KAPPA_BASE, PROBE as KAPPA_PROBE, \
    _constant_layer_norm, _model as kappa_model, mlp as kappa_mlp
from tests.tp_models import mlp_zero_readout

U = UnsupportedMeasurementError

NOT_CHECKS = {
    "tensor_engine.primitives.base:Primitive.limit": "unplantable: the default refuses unconditionally (a primitive "
                                                     "without a limit rule), so no clean case returns",
    "tensor_engine.primitives.base:Primitive.first_step": "unplantable: the default always raises, a stated exclusion "
                                                          "(UnsupportedFirstStepError) or a missing rule "
                                                          "(NotImplementedError), so no clean case returns",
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


def _values(node: str, role=None):
    recorder = _recorder()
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


def _drawn(extents=None):
    model = _mlp_model()
    with mock.patch.object(Context, "input_extents", return_value=extents) if extents else contextlib.nullcontext():
        return V.draw_inputs(model, 2, 3)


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


def _routed_measure():
    """`measure` of a MoE block whose routed expert's rules read its count (auto-rank Muon): no one step shows it."""
    from tensor_engine.primitives.route import moe_block
    g = moe_block()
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


def _distinct(start: bool, recorded: int):
    """`_distinct_inputs` of W's input in the looped block of `test_bounds_rank._fed` (``start``: the stream, else the
    graph input c), ``recorded`` values recorded for its four executions, none for the block's output."""
    g = _fed(FEEDS["tied norm"][0])
    x = g.tensors["stream" if start else "c"]

    def values(t):
        if t is not x:
            raise KeyError(t.name)
        return [torch.ones(2)] * recorded
    return V._distinct_inputs(g, x, values, 4, "r: ")


def _spectra(nonfinite: bool):
    real = V._backward_pass

    def poisoned(*args, **kwargs):
        out = real(*args, **kwargs)
        next(iter(out[3].values()))[0].data.fill_(math.nan)
        return out
    with mock.patch.object(V, "_backward_pass", poisoned) if nonfinite else contextlib.nullcontext():
        return V.measure_spectra(M.mlp(), ADAM, MLP_BASE, {}, batch=4, seq=4)


def _first_step(zero: bool):
    real = V._record_pass

    def zeroed(*args, **kwargs):
        logits, rec, t_out = real(*args, **kwargs)
        rec[t_out.name][0].grad.zero_()
        return logits, rec, t_out
    with mock.patch.object(V, "_record_pass", zeroed) if zero else contextlib.nullcontext():
        return V.measure_first_step(M.mlp(), ADAM, MLP_BASE, {}, batch=2, seq=2, groups={"all": ["W_out"]})


VALIDATE = {
    "tensor_engine.validate:Check._require_calibrated": Plant(replace(AT, uncalibrated="no null")._require_calibrated,
                                                             AT._require_calibrated, raises=ValueError),
    "tensor_engine.validate:Check.band": Plant(lambda: _capped(0.01).band(0.1), lambda: _capped(0.2).band(0.1),
                                               raises=ValueError),
    "tensor_engine.validate:Check.margin": Plant(lambda: replace(AT, seeds=1).margin(0.05), lambda: AT.margin(0.05),
                                                 raises=ValueError),
    "tensor_engine.validate:Check.seeds_needed": guards(lambda c, a: c.seeds_needed(a, 0.05), (AT, 0.1), [
        (replace(AT, se=math.nan), 0.1), (AT, 0.0), (AT, 1e-15)]),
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
    "tensor_engine.validate:_distinct_inputs": guards(_distinct, (True, 4), [(True, 1), (False, 2)], U),
    "tensor_engine.validate:_finite_reading": guards(V._finite_reading, (1.0, "q"), [(math.nan, "q")], U),
    "tensor_engine.validate:_recorded_nodes": guards(lambda at: V._recorded_nodes(_recorder(), "t", at),
                                                     (("outside", 0),), [(("outside", 99),)], U),
    "tensor_engine.validate:_recorded_values": guards(_values, ("x",), [("x", "role"), ("output",)], U),
    "tensor_engine.validate:_structural_position": guards(
        lambda name, positions: V._structural_position(TRACED, positions, name), ("t", {"x": ("outside", 0)}),
        [("u", {}), ("t", {})], U),
    "tensor_engine.validate:draw_inputs": guards(_drawn, (), [([2, 3],)], U),
    "tensor_engine.validate:measure": guards(lambda kw: _tiny_measure(**kw), ({},), [
        ({"step": 0},), ({"edit_rules": list},), ({"edit_rules": lambda rules: {}},),
        ({"nulls": {1: None}},)]) + (
        Plant(lambda: _stepped(2), lambda: _stepped(0), raises=RuntimeError),
        Plant(lambda: _measured(_fed(FEEDS["untied ones gain"][0]), 4, 8), _tiny_measure, raises=U),
        Plant(_routed_measure, _tiny_measure, raises=U),
        Plant(lambda: _unfed(True), lambda: _unfed(False), raises=U)),
    "tensor_engine.validate:measure.<locals>.deferred": Plant(lambda: _stepped(1), lambda: _stepped(0),
                                                              raises=RuntimeError),
    "tensor_engine.validate:measure.<locals>.uses_counted": Plant(_routed_measure, _tiny_measure, raises=U),
    "tensor_engine.validate:measure_first_step": guards(_first_step, (False,), [(True,)], U),
    "tensor_engine.validate:measure_noise": guards(_noise, ("mean",), [("first",)]),
    "tensor_engine.validate:measure_spectra.<locals>.eigenvalues": guards(_spectra, (False,), [(True,)], U),
}



# ----- tp.kappa -------------------------------------------------------------------------------------------------------
def _sphere_mlp(tail: str = "sphere", objective: Objective = CROSS_ENTROPY) -> Graph:
    """`tp_kappa_helpers.mlp` with its readout input on a sphere ("sphere"), a tanh ("tanh"), a pooled tanh ("pooled"),
    a zero-initialised readout ("zero"),
    a norm of a zero-initialised map ("vanishing"); or readouts that are not the limit's: two loss inputs ("two"), an
    activation ("act"), growing classes ("growing"), two class dims ("classes"); each loss under ``objective``."""
    if tail in ("sphere", "tanh"):
        return kappa_mlp(sphere=tail == "sphere")
    if tail == "zero":
        return mlp_zero_readout()
    g = Graph()
    n, out = g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh")
    match tail:
        case "pooled":
            g.loss(g.linear(g.position_reduce(h, "pooled"), out, "W_out"), objective)
        case "vanishing":
            g.loss(g.linear(g.norm(g.linear(h, n, "Z", zero_init=True), "nz"), out, "W_out"), objective)
        case "two":
            g.loss(g.linear(h, out, "W_out"), objective)
            g.loss(g.linear(h, out, "W_aux"), objective)
        case "act":
            g.loss(g.act(g.linear(h, out, "W_out"), "tanh"), objective)
        case "growing":
            g.loss(g.linear(h, g.dim("wide", width=1), "W_out"), objective)
        case "classes":
            g.loss(g.linear(h, (out, g.dim("out2")), "W_out"), objective)
    return g


def _raised(rule, field: str, power=1):
    """``rule`` with its ``field`` exponent raised by width^``power``."""
    return replace(rule, **{field: getattr(rule, field) + Mono.of(width=power)})


def _kappa_run(group: str, tail: str = "sphere", optimizer=SGD, data=None, edit=None):
    """`kappa._run` (one replica at V = 4, its step piloted) of ``group`` on `_sphere_mlp`(``tail``), its rules edited
    by ``edit`` ({param: (field, power)}: that exponent raised, `_raised`)."""
    model = kappa_model(_sphere_mlp(tail), optimizer, KAPPA_BASE)
    rules = {name: rule if name == group else replace(rule, lr=None) for name, rule in model.rules.items()}
    rules |= {name: _raised(rules[name], *change) for name, change in (edit or {}).items()}
    data = data or KAPPA_PROBE["data"]
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, KAPPA_PROBE["batch"], KAPPA_PROBE["seq_len"], data, gen)
               for _ in range(2)]
    return kappa._run(model, group, rules, optimizer, KAPPA_PROBE["betas"], 4, 0, data, batches, None)


def _unreached():
    with mock.patch.object(kappa, "take_unreached", side_effect=[[], [1e9]]):
        return _kappa_run("W_out")


def _fake_line(init: float, reach: float):
    """A run's line whose forward at c gives logits ``init`` + c and whose rules reach ``reach`` of their smooth
    region."""
    return SimpleNamespace(forward=lambda c: torch.full((2,), init + c), limit=SimpleNamespace(
        smooth_reach={"n": reach}), readout=SimpleNamespace(classes=None))


def _readout_op(model):
    return model.graph.tensors[model.graph.loss_inputs[0].name].producer


def _perp(group: str):
    model = radial_model(64)
    integrated = kappa._classes(torch.tensor(DataLaw.zipf(64).targets), torch.zeros(4, dtype=torch.long), 4, True,
                                torch.Generator())
    return kappa._perp(model, group, _readout_op(model), integrated)


def _radial(group: str):
    model = kappa_model(_sphere_mlp("tanh"), ADAM, KAPPA_BASE)
    return kappa._radial(model, group, _readout_op(model))


def _group(averaged: bool):
    """`kappa._group` of Adam on `_constant_layer_norm`'s S (no growing dim), else of SGD on the MLP's readout."""
    optimizer = ADAM if averaged else SGD
    model = (kappa_model(_constant_layer_norm(None), optimizer, CONSTANT_BASE) if averaged else
             kappa_model(_sphere_mlp(), optimizer, KAPPA_BASE))
    return kappa._group(model, "S" if averaged else "W_out", optimizer, **KAPPA_PROBE, replicas=2, virtual=2, seed=0,
                        certificates={})


def _moving(c: float) -> torch.Tensor:
    """Logits moving linearly in the step c."""
    return torch.full((2,), c)


def _moving_at_one(c: float) -> torch.Tensor:
    """Logits moving at c = 1 only: still at the pilot's step."""
    return torch.full((2,), float(c >= 1))


def _ratio(rows: int):
    gen = torch.Generator().manual_seed(0)
    side = lambda n: estimate(1 + 0.1 * torch.rand(n, 12, generator=gen, dtype=torch.float64))  # noqa: E731
    return kappa.ratio(side(4), side(rows))


def _executed(group: str = "W_out", tail: str = "sphere", data=None, negated: bool = False):
    model = kappa_model(_sphere_mlp(tail), SGD, KAPPA_BASE)
    probe = KAPPA_PROBE | ({"data": data} if data is not None else {})
    with mock.patch.object(kappa, "_adjusted", lambda y, c: -y) if negated else contextlib.nullcontext():
        return kappa.executed(model, SGD, group, **probe, seeds=range(2))


def _first_steps(**kwargs):
    return kappa.first_steps(kappa_model(_sphere_mlp(), SGD, KAPPA_BASE), SGD, **KAPPA_PROBE, groups=set(), **kwargs)


def _drawn_probe(targets):
    graph = _sphere_mlp()
    return kappa.probe(graph, KAPPA_BASE, 2, 2, DataLaw(targets=targets), torch.Generator().manual_seed(0))


KAPPA = {
    "tensor_engine.tp.kappa:_Line.forward": Plant(lambda: _kappa_run("W_h", "tanh", edit={"W_h": ("lr",)}),
                                                  lambda: _kappa_run("W_out"), raises=LimitRefusal, slow=True),
    "tensor_engine.tp.kappa:_admissible": guards(kappa._admissible, (_fake_line(0.0, 0.5), 0.1),
                                                 [(_fake_line(0.0, 1.5), 0.1)], LimitRefusal),
    "tensor_engine.tp.kappa:_group": Plant(lambda: _group(True), lambda: _group(False), raises=LimitRefusal,
                                           slow=True),
    "tensor_engine.tp.kappa:_logits": guards(
        lambda group, tail, optimizer, edit: _kappa_run(group, tail, optimizer, edit=edit),
        ("W_out", "sphere", SGD, None),
        [("Z", "vanishing", ADAM, None), ("W_out", "tanh", SGD, {"W_out": ("lr",)}), ("W_out", "pooled", SGD, None)],
        LimitRefusal, slow=True),
    "tensor_engine.tp.kappa:_perp": guards(_perp, ("W",), [("norm",)], LimitRefusal),
    "tensor_engine.tp.kappa:_pilot": (Plant(lambda: _kappa_run("W_in", "zero"), lambda: _kappa_run("W_out"),
                                            raises=LimitRefusal),
                                      *guards(kappa._pilot, (_moving,), [(_moving_at_one,)], LimitRefusal)),
    "tensor_engine.tp.kappa:_quadratic": guards(kappa._quadratic, (torch.ones(3, 4),), [(-torch.ones(3, 4),)],
                                                LimitRefusal),
    "tensor_engine.tp.kappa:_radial": guards(_radial, ("W_out",), [("W_h",)], LimitRefusal),
    "tensor_engine.tp.kappa:_readout": guards(
        lambda tail, objective=CROSS_ENTROPY: kappa._readout(_sphere_mlp(tail, objective)), ("sphere",),
        [("two",), ("pooled", MSE), ("act",), ("growing",), ("classes",)], LimitRefusal),
    "tensor_engine.tp.kappa:_replica": (
        Plant(lambda: kappa._replica(_fake_line(1.0, 0.5), 0.1, False), lambda: _kappa_run("W_out"),
              raises=LimitRefusal),
        Plant(_unreached, lambda: _kappa_run("W_out"), raises=LimitRefusal)),
    "tensor_engine.tp.kappa:_step_bound": guards(kappa._step_bound, (1.0, 0.1), [(1.0, 0.7)], LimitRefusal),
    "tensor_engine.tp.kappa:_stepped": guards(
        lambda tail, data, edit: _kappa_run("W_out", tail, data=data, edit=edit), ("sphere", None, None),
        [("sphere", DataLaw(), None), ("tanh", None, {"W_h": ("init_std",)}),
         ("tanh", None, {"W_out": ("init_std", Fraction(1, 2))})], LimitRefusal, slow=True),
    "tensor_engine.tp.kappa:executed": (
        Plant(lambda: _executed(tail="zero", data=DataLaw()), _executed, raises=UnsupportedMeasurementError),
        Plant(lambda: _executed("W_in", "zero"), _executed, raises=UnsupportedMeasurementError),
        Plant(lambda: _executed(negated=True), _executed, raises=UnsupportedMeasurementError)),
    "tensor_engine.tp.kappa:first_steps": guards(lambda kw: _first_steps(**kw), ({},),
                                                 [({"replicas": 1},), ({"virtual": 3},)]),
    "tensor_engine.tp.kappa:probe.<locals>.draw": guards(_drawn_probe, (None,), [((0.5, 0.5),)]),
    "tensor_engine.tp.kappa:ratio": guards(_ratio, (4,), [(3,)]),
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
    with mock.patch.object(base, "_reached", return_value=[(op, _pairs(SEQ))]):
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
    "tensor_engine.primitives.base:refuse_unknown_gain": guards(lambda kind: base.refuse_unknown_gain(
        _mlp_op(kind)[1]), ("bias",), [("linear",)], FirstStepRefused),
    "tensor_engine.primitives.base:visible_counts": guards(_visible, (_pairs(SEQ),), [(None,)], DerivationError),
    "tensor_engine.primitives.base:weight_gradient": guards(lambda kw: _gradient(**kw), ({},), [
        ({"effective": WIDE},), ({"share": WIDE},), ({"spans": WIDE},)]),
}



# ----- primitives.reshape ---------------------------------------------------------------------------------------------
_DIMS = Graph()
A, B, AB = _DIMS.dim("a", base_size=2), _DIMS.dim("b", base_size=3), _DIMS.dim("ab", base_size=6)
RESHAPE = Reshape()


def reshape_op(attrs, before=(A, B), after=(A, B), layout=None):
    return SimpleNamespace(kind="reshape", graph=None, attrs=attrs, inputs=(SimpleNamespace(name="x", dims=before,
                                                                                physical_layout=layout),),
                           output=SimpleNamespace(name="y", dims=after, physical_layout=None))


def _reshaped(width: int):
    """``x`` (a, b) fixed regrouped to one dim growing as width^``width``."""
    g = Graph()
    x = g.input("x", (g.dim("a", base_size=2), g.dim("b", base_size=3)), encoding="dense")
    return Reshape.reshape(g, x, (g.dim("ab", width=width, base_size=6),), "r")


RUN_CTX = SimpleNamespace(size=lambda dim: dim.base_size, runtime_size=lambda name, axis: 3, guard_shape_counts=True)


def _run(attrs, before=(A, B), after=(A, B), shape=(2, 2, 3), layout=None):
    return RESHAPE.run(reshape_op(attrs, before, after, layout), [torch.ones(shape)], None, RUN_CTX)


def _premised_crossovers(sourceless: bool):
    """`_eps_crossovers` of `_pool_premised` (its norm's location premised on the pool's logit scale), its premised
    reading naming no source when ``sourceless``."""
    d = _pool_premised()
    fwd = {d.graph.tensors[name]: v for name, v in d.forward.items()}
    unsourced = mock.patch.object(solve, "lower_premises", lambda *args: frozenset())
    with unsourced if sourceless else contextlib.nullcontext():
        return solve._eps_crossovers(d.graph, fwd, frozenset())


def _shape_control():
    g = Graph(seq=ONE)
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    return g, x, {"d": 2}


def _check_reference(expr, actual=1, base_seq=1):
    g, x, base_sizes = _shape_control()
    op = g.reshape(x, x.dims, "regrouped").producer
    model = GraphModel(g, None, {}, Shape(base_sizes, {}, {}, base_seq=base_seq))
    model.ctx.check_extent(op, "position", expr, actual)


def _validate_crop(stop):
    g, x, base_sizes = _shape_control()
    d = g.dim("kept", base_size=1)
    g.slice(x, (d,), "cropped", select={0: (0, stop)})
    return GraphModel(g, None, {}, Shape({**base_sizes, "kept": 1}, {}, {}))


def _validate_tail(base_seq):
    """A tail slice 2: of a growing sequence, its model built at reference length ``base_seq``."""
    g = Graph(seq=Mono.of(width=1))
    d = g.dim("d", base_size=2)
    g.slice(g.input("x", d, encoding="dense"), (d,), "tail", position_index=(1, slice(2, None)))
    return GraphModel(g, None, {}, Shape({"d": 2}, {}, {}, base_seq=base_seq))


def _declared_tail(base):
    """A tail slice 2: of an input whose growing length declares base extent ``base``."""
    g = Graph(seq=Mono.of(width=1))
    x = g.input("x", g.dim("d", base_size=2), encoding="dense")
    x.layout = ("batch", g.dim("length", width=1, base_size=base), *x.dims)
    return g.slice(x, x.dims, "tail", position_index=(1, slice(2, None)))


def _base_leaf():
    """`_base_extent`'s leaf (`count_value`'s second argument)."""
    probe = Dim("probe", ONE, 1)
    return mock_calls(reshape_module, "count_value", lambda: reshape_module._base_extent(probe, None))[0][0][1]


def _expand(positions, features=2):
    g, x, base_sizes = _shape_control()
    copies = g.dim("copies", base_size=2)
    op = g.expand(x, (copies, *x.dims), "expanded", new=(0,)).producer
    model = GraphModel(g, None, {}, Shape({**base_sizes, "copies": 2}, {}, {}))
    return model.execute(op, [torch.ones(1, positions, features)], 0)


def _keymask_run(keys):
    """A window keymask executed on scores of 4 queries and ``keys`` keys (`Keymask.run`'s visible diagonal)."""
    g, x, base_sizes = _shape_control()
    masked = g.keymask(g.contract(x, x, over=x.dims[0], name="scores"), "masked", "window", count=1)
    model = GraphModel(g, None, {}, Shape(base_sizes, {}, {}, base_seq=4, base_batch=1))
    return model.execute(masked.producer, [torch.zeros(1, 4, keys)], 0)


def _masked_reader(picked):
    """A reshape of window-masked scores: a regroup (it reads the visible entries) or a position selection (``picked``:
    it may drop them, so the whole-tensor reading refuses)."""
    g, x, _ = _shape_control()
    masked = g.keymask(g.contract(x, x, over=x.dims[0], name="scores"), "masked", "window", count=1)
    if picked:
        return g.slice(masked, (), "picked", position_index=(1, 0)).producer
    return g.reshape(masked, (), "copied").producer


def _rms_refusal(picked):
    op = _masked_reader(picked)
    return of(op).rule_set.rms_refusal(op)


def _shape_rms_rule(direction, picked):
    op = _masked_reader(picked)
    ctx = SimpleNamespace(assumptions=Assumptions())
    if direction == "forward":
        return rules.forward(op, [ONE], None, ctx)
    return rules.delta(op, [ONE], [ONE], None, ctx)


def _limit(attrs, layout=None, mask=None, kept=True):
    """`Reshape.limit` of a pairwise (B, P, K) input whose fixed map keeps (``kept``) its leading axes, or not."""
    x = SimpleNamespace(mask=mask, pairwise=True, shape=(2, 3, 4), axes=("B", "P", "K", A))
    model = SimpleNamespace(fn=lambda op: None, layout=SimpleNamespace(base={}),
                            fixed_map=lambda *args, **kwargs: SimpleNamespace(shape=(2, 3, 4) if kept else (9, 9, 9)))
    return RESHAPE.limit(reshape_op(attrs, (A,), (A,), layout), model, [x], 0, "y")


RESHAPE_PLANTS = {
    "tensor_engine.primitives.reshape:Reshape._executed_links": guards(
        lambda order: RESHAPE._executed_links(reshape_op({"order": order}), ("batch", A, B)), ((0, 1, 2),),
        [((0, 1),)], DerivationError),
    "tensor_engine.primitives.reshape:Reshape.axis_links": guards(
        lambda attrs, before, layout, after=(A, B): RESHAPE.axis_links(reshape_op(attrs, before, after, layout)),
        ({"order": (0, 1, 2, 3)}, (A, B), None),
        [({}, (A, B), ("batch", B, A)), ({"order": (0, 1, 2, 3)}, (A, A), None), ({"order": (0, 1, 2)}, (A, B), None),
         ({"physical_index": (2, 0)}, (A, B), None, (B,))], DerivationError),
    "tensor_engine.primitives.reshape:Reshape.limit": guards(
        lambda attrs, layout=None, mask=None, kept=True: _limit(attrs, layout, mask, kept), ({},),
        [({}, ("batch", ("mul", A, B)), 1.0), ({"physical_index": (0, 0)},), ({"order": (0, 2, 1, 3)},),
         ({}, None, None, False)], LimitRefusal),
    "tensor_engine.primitives.reshape:Reshape.reshape": guards(_reshaped, (0,), [(1,)]),
    "tensor_engine.primitives.reshape:Reshape.run": guards(_run, ({"physical_shape": (2, 2, 3)},), [
        ({}, (A, B), (A, B), (0, 2, 3)), ({"physical_shape": (2, 5)},),
        ({"select": {0: (0, 0.5)}}, (A,), (A,), (2, 4, 3)),
        ({"position_index": (1, [0])}, (A,), (A,), (2, 2), ("batch", 4, A)),
        ({"select": {0: (0, 0.25)}}, (A,), (A,), (2, 4, 2)),
        ({"position_index": (1, slice(0, 0))}, (A,), (A,), (2, 4, 2)),
        ({"position_index": (1, 0)}, (A,), (B,), (2, 4, 2)),
        ({"slice": True}, (A,), (B,), (2, 4, 2))], (ValueError,) * 7 + (UnsupportedMeasurementError,)),
    "tensor_engine.primitives.reshape:Reshape.run.<locals>.runtime_extent": guards(
        lambda leaf: _run({"physical_shape": (2, 2, leaf)}), (("input", "x", 1),), [("seq",)]),
    "tensor_engine.primitives.reshape:Reshape.validate_shape": guards(_validate_crop, (0.5,), [(0.25,)])
    + guards(_validate_tail, (3,), [(2,)]),
    "tensor_engine.primitives.reshape:_effective_selection": guards(_declared_tail, (3,), [(2,)], DerivationError),
    "tensor_engine.primitives.reshape:_base_extent.<locals>.leaf": Plant(
        lambda: _base_leaf()(Dim("undeclared", ONE)), lambda: _base_leaf()(Dim("declared", ONE, 1)),
        raises=reshape_module._Undeclared),
    "tensor_engine.primitives.expand:Expand.run": guards(_expand, (1,), [(0,), (1, 3)]),
    "tensor_engine.primitives.keymask:Keymask.run": guards(_keymask_run, (4,), [(2,)]),
    "tensor_engine.rulelang:RuleSet.rms_refusal": Plant(lambda: _rms_refusal(True), lambda: _rms_refusal(False),
                                                         fired=lambda reason: reason is not None,
                                                         silent=lambda reason: reason is None),
    "tensor_engine.torch_ops:Context.check_extent": guards(_check_reference, (1,), [(0, 0), (1, 2)]),
    "tensor_engine.torch_ops:Context._declared_extent.<locals>.check_base": guards(
        _check_reference, (ONE,), [(ONE, 1, 0)]),
    "tensor_engine.torch_ops:Context._declared_extent.<locals>.leaf": guards(
        _check_reference, (ONE,), [(ONE, 1, None)]),
    **{f"tensor_engine.rulelang.semantics:{direction}": guards(
        _shape_rms_rule, (direction, False), [(direction, True)], DerivationError)
       for direction in ("forward", "delta")},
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


MIX = {
    "tensor_engine.primitives.mix:Mix.first_step": guards(
        lambda kw: _mixed(**kw), ({"targets": False},), [({"keys": SEQ, "targets": False, "copies": False},), ({},),
                                                       ({"width": 0, "copies": False},)], FirstStepRefused),
    "tensor_engine.primitives.mix:Mix.mix": guards(_mix_built, ("n", "nd", "n"), [
        ("n", "nd", ""), ("tn", "nd", "n"), ("nt", "dn", "n"), ("nt", "nd", "n", SEQ)],
        (ValueError, ValueError, ValueError, DerivationError)),
    "tensor_engine.primitives.mix:Mix.trace": (
        *guards(_mix_traced, ("clean",), [("position",), ("feature",)], FrontendError),
        Plant(_misplaced, lambda: _mix_traced("clean"), raises=FrontendError)),
    "tensor_engine.primitives.mix:mixed_stream.<locals>.backward": guards(
        lambda case: mhc_predict(case, "adam"), ("gated_mix",),
        [("gated_mix_reshaped",), ("multi_stream",), ("gated_mix_normalised",)], UnsupportedFirstStepError),
}



# ----- crossover ------------------------------------------------------------------------------------------------------
def _crossover(**fields) -> Crossover:
    return replace(coverage_crossover(8, 2), **fields)


def _reach(**fields) -> Reach:
    return Reach(**{"crossover": coverage_crossover(8, 2), "direction": "lowers", "coefficient": Fraction(1)} | fields)


def _shrunk_coverage(shrunk: bool):
    """`coverage_max_ratio` of a coverage whose interval exponential (``shrunk``) encloses values 1e3 times too small:
    the ray's endpoint boxes then miss it."""
    real = crossover.exp
    with mock.patch.object(crossover, "exp", lambda x: real(x) * I.of(Fraction(1, 1000))) if shrunk else \
            contextlib.nullcontext():
        return crossover.coverage_max_ratio(coverage_crossover(8, 2), 0.1)


ABOVE = {"holds": "above", "kind": "sum"}
CROSSOVER = {
    "tensor_engine.crossover:Crossover.__post_init__": guards(lambda kw: _crossover(**kw), ({},), [
        ({"holds": "sideways"},), ({"regime": "bogus"},), ({"kind": "sum"},), ({"span": (0.0, 1.0)},),
        ({"held": (("depth", 2.0),)},)]),
    "tensor_engine.crossover:Crossover.applies": guards(lambda step: _crossover().applies(step), (1,), [(0,)]),
    "tensor_engine.crossover:Crossover.min_ratio": guards(
        lambda leading: _crossover(**ABOVE, leading=Fraction(leading), dropped=Fraction(0)).min_ratio(0.1), (1,),
        [(-1,)]),
    "tensor_engine.crossover:Reach.__post_init__": guards(lambda kw: _reach(**kw), ({},), [
        ({"coefficient": None},), ({"coefficient": None, "why": "w", "cycle": True},),
        ({"coefficient": None, "why": "w", "tied": True},)]),
    "tensor_engine.solve:_phased": Plant(lambda: solve._phased(("delta", "z"), [Fraction(1), Fraction(0)]),
                                         lambda: solve._phased(("delta", "z"), [Fraction(1), Fraction(1)])),
    "tensor_engine.crossover:Reach.law": guards(lambda tied: _reach(tied=tied).law(), (False,), [(True,)]),
    "tensor_engine.crossover:coverage_max_ratio": guards(
        lambda draws, covered: crossover.coverage_max_ratio(coverage_crossover(draws, covered), 0.1), (8, 2), [(2, 8)],
        DerivationError),
    "tensor_engine.crossover:coverage_max_ratio.<locals>.at": guards(_shrunk_coverage, (False,), [(True,)],
                                                                      ArithmeticError),
    "tensor_engine.crossover:_live": guards(lambda z: listed(sign_with((("fan_in", Fraction(1, 2)), ("z", z)))),
                                            (Fraction(1),), [(Fraction(-1),)], NoLimit),
    "tensor_engine.solve:_eps_crossovers": guards(lambda normed: onset.init_reading(derive_for(_floored(normed), ADAM)),
                                                  (False,), [(True,)], NoLimit)
    + guards(_premised_crossovers, (False,), [(True,)], AssertionError),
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
    """`param_geometry` of `tied_roundtrip` with W's uses declaring ``uses`` (one per use, then left as built)."""
    g = M.tied_roundtrip()
    for op, count in zip((op for op in g.ops if op.param is not None and op.param.name == "W"), uses):
        op.attrs["uses"] = count
    return PG.param_geometry(g)


VOCAB = Mono.of(vocab=1)


def _step_uses(step_batch: Fraction):
    g = Graph()
    d = g.dim("d", width=1, base_size=2)
    g.linear(g.input("x", d, encoding="dense"), d, "W", base_uses=3)
    g.step_batch = step_batch
    return PG.step_uses(g.ops[0], g)


PARAM_GEOMETRY = {
    "tensor_engine.param_geometry:ParamGeometry._lookup_rows": guards(
        lambda uses: PG.ParamGeometry(VOCAB, ONE, lookup_only=True, uses=uses)._lookup_rows, (VOCAB,), [(SEQ,)],
        DerivationError),
    "tensor_engine.param_geometry:_use_read": guards(_use_read, (), [(("out",),)]),
    "tensor_engine.param_geometry:norm_value": guards(lambda kind: PG.norm_value(_spectral(kind), 0, torch.eye(4)),
                                                      ("spectral",), [(None,)], DerivationError),
    "tensor_engine.param_geometry:param_geometry": guards(_geometry, (), [(-WIDE,), (WIDE, SEQ)],
                                                          (ValueError, DerivationError)),
    "tensor_engine.param_geometry:routed_share": guards(PG.routed_share, (4, Fraction(1, 2), "w"),
                                                        [(3, Fraction(1, 2), "w")], DerivationError),
    "tensor_engine.param_geometry:slice_bounds": guards(PG.slice_bounds, ((Fraction(1, 3), Fraction(2, 3)), 6),
                                                        [((Fraction(1, 3), Fraction(2, 3)), 4)]),
    "tensor_engine.param_geometry:step_uses": guards(_step_uses, (Fraction(2),), [(Fraction(1, 2),)], DerivationError),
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
    "tensor_engine.tp.series:smooth": guards(lambda kw: _smooth(**kw), ({},), [
        ({"active": [True, True]},), ({"roles": ["bogus"]},), ({"window": Fraction(10), "all_orders": True},)],
        (ValueError, ValueError, LimitRefusal)),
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
        lambda e, init, grown: rulelang.Acting(e, init, grown, True), (rulelang.Cat(X, X), (0,), (1,)),
        [(X, (0,), (1,)), (rulelang.Cat(X, X), (0,), (0,)), (rulelang.Cat(X, X), (0,), (5,))],
        (TypeError, ValueError, ValueError)),
    "tensor_engine.rulelang:Fail.__init__": guards(lambda arg: rulelang.Fail("w", a=arg), (X,),
                                                   [(rulelang.Fail("inner"),)]),
    "tensor_engine.rulelang:RuleSet.__post_init__": guards(
        lambda first: rulelang.RuleSet("r", X, X, rulelang.Each(X, first)), (0,), [(1,)]),
}


# ----- primitives.scale -----------------------------------------------------------------------------------------------
SCALE = PRIMITIVES["scale"]


def _scale_op(table: bool):
    return SimpleNamespace(attrs={"table_value": [0.0, 1.0]} if table else {}, output=SimpleNamespace(name="s"))


def _scale_limit(table: bool):
    """`Scale.limit` of masked scores through a table with a zero entry (``table``), else of a plain scale."""
    x = SimpleNamespace(mask=torch.zeros(2), pairwise=False, axes=(), shape=(2,),
                        zeros=lambda dtype: torch.zeros(2, dtype=dtype))
    model = SimpleNamespace(dtype=torch.float64, context=lambda op: None, check_table=lambda *args: None,
                            factor=lambda op: series.Scalar(1.0),
                            tape=SimpleNamespace(scale=lambda x, factor, name: x))
    return SCALE.limit(_scale_op(table), model, [x], 0, "s")


STAT = SimpleNamespace(along=None, abs=1.0, kurt=3.0)
SCALE_PLANTS = {
    "tensor_engine.primitives.scale:Scale.first_step": guards(
        lambda table: SCALE.first_step(_scale_op(table), [STAT], None, SimpleNamespace(
            ctx=SimpleNamespace(factor=lambda op: 2.0))), (False,), [(True,)], FirstStepRefused),
    "tensor_engine.primitives.scale:Scale.limit": guards(_scale_limit, (False,), [(True,)], LimitRefusal),
    "tensor_engine.primitives.scale:Scale.limit_fluctuation": guards(
        lambda table: SCALE.limit_fluctuation(_scale_op(table), SimpleNamespace(factor=lambda op: series.Scalar(2.0)),
                                              0, Fraction(0), 1.0), (False,), [(True,)], LimitRefusal),
    "tensor_engine.primitives.scale:Scale.predict": guards(
        lambda table: SCALE.predict(_scale_op(table), [Moments(1.0, 1.0)], SimpleNamespace(factor=lambda op: 2.0)),
        (False,), [(True,)], FirstStepRefused),
}


# ----- grades, the strict feasibility LP, depth push, formats, top-k regions ------------------------------------------
STATE = grades.State("g", grades.Grade(first=1))
SIZE = grades.Norm(STATE, "|g|")
STRICT = (((Fraction(1),), Fraction(1), True),)      # x < 1


def _strict(fault: str | None = None):
    """`_strict_witness_uncached` of x < 1, its LP without a finite optimum ("unbounded"), or its rational point and
    vertex at a zero margin against a positive dual bound ("disagree")."""
    unbounded = SimpleNamespace(status="unbounded", optimal=False, x=None, dual=None)
    patches = {"unbounded": {"maximize": mock.patch.object(PA.Polyhedron, "maximize", return_value=unbounded)},
               "disagree": {name: mock.patch.object(PA, name, return_value={0: Fraction(0), 1: Fraction(0)})
                            for name in ("rational_point", "vertex")}}.get(fault, {})
    with contextlib.ExitStack() as stack:
        for patch in patches.values():
            stack.enter_context(patch)
        return PA._strict_witness_uncached(STRICT)


def _pushed(start: str):
    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.input("x", d, encoding="dense")
    stack = {"stack": lambda: g.depth_stack(x, "stack", depth=Mono.of(depth=1)),
             "stream": lambda: g.stream(x, "stream", depth=Mono.of(depth=1)), "input": lambda: x}[start]()
    return DepthPush.depth_push(g, stack, g.input("entry", d, encoding="dense"), "push")


REST = {
    "tensor_engine.grades:Expression.grade": guards(lambda e: e.grade, (STATE,),
                                                    [(grades.Polynomial(STATE, (1, 3), 1),)], grades.GradeError),
    "tensor_engine.grades:Expression.powers_of": guards(lambda e, node: e.powers_of(node), (SIZE, STATE),
                                                        [(STATE, SIZE)], grades.GradeError),
    "tensor_engine.grades:Expression.without": guards(lambda e: e.without((SIZE,)), (SIZE,), [(STATE,)],
                                                      grades.GradeError),
    "tensor_engine._parametric_affine:_strict_witness_uncached": guards(_strict, (), [("unbounded",), ("disagree",)]),
    "tensor_engine.primitives.depth_push:DepthPush.depth_push": guards(_pushed, ("stack",), [("input",),
                                                                                              ("stream",)]),
    "tensor_engine.formats:Format.round": guards(E4M3.round, (Fraction(1, 3),), [(Fraction(1000),)]),
    "tensor_engine.topk_dispatch:_Region.__init__": Plant(
        lambda: trace(lambda width: Selection(width, largest=False), MOE_TOKENS, (8, 16), {"tokens": "BT"}),
        moe_trace, raises=FrontendError),
}

PLANTS = (VALIDATE | KAPPA | BASE | RESHAPE_PLANTS | MIX | CROSSOVER | PARAM_GEOMETRY | FX_REWRITES | SERIES
          | SCORE_CLIP | RULELANG | SCALE_PLANTS | REST)

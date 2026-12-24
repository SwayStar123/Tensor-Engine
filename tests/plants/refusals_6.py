"""Planted faults of the engine's refusals: the assumptions' and schedules' constructors, the first-step constants, the
torch optimizer and model, dropout, feature reductions, offsets, buffer families, symbolic betas, the rules' gains and
the Lean rule export."""
from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, Sphere, derive_for, parameterize
from tensor_engine import assumptions as A, calculus, core, rules
from tensor_engine.assumptions import Assumptions, Beta, DataLaw, Decided, Stated, Structure
from tensor_engine.backward_scale import band
from tensor_engine.buffers import AlibiSlopes, BufferFamily, RotaryFrequencies
from tensor_engine.calculus import (H, Chain, Elementwise, Kronecker, MemoryClocks, Orthogonal, transform_rule_data,
                                    with_settings)
from tensor_engine.contract import update_contract
from tensor_engine.claims import CLAIMS
from tensor_engine.copies import OpSymmetry
from tensor_engine.defn.mask import channel, probability
from tensor_engine.errors import DerivationError, FirstStepRefused, FrontendError, LimitRefusal, UnlinkedAxes, \
    UnsupportedMeasurementError
from tensor_engine.exponents import ONE
from tensor_engine.filter_transforms import AdEMAMix
from tensor_engine.graph import DENSE, POSITION_INDEX, IdMap
from tensor_engine.model_zoo.models import dropout_mlp, mlp, prenorm_mlp_stack
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.primitives import PRIMITIVES, offset as offset_module
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.frontend import _Builder
from tensor_engine.primitives.dropout import drop_path
from tensor_engine.rulelang import MaxOf, Str, Var, lean
from tensor_engine.score_clip import ScoreClip
from tensor_engine.sde import Exposure, TrainingScale, parameter_exposures, parameter_schedules, schedule
from tensor_engine import step_constants as sc_module
from tensor_engine import action as action_module
from tensor_engine.along import Along
from tensor_engine.step_constants import (Coupling, Stat, StepContext, StepRule, chi2_mean, drawn_action,
                                          gradient_matrix, mix_uses, spectral_divergence, step_constants)
from tensor_engine.symbolic_betas import Gaps, NotEvaluated, NotRational, ZeroGap, _pow
from tensor_engine.torch_model import GraphModel, Shape, loss_fn
from tensor_engine import torch_optim
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer, layout_item, update_config
from tensor_engine.use_kernels import Uses, _psd, _variance
from tests.plants import Refusal, calls, refusals
from tests.plants.refusals_3 import context
from tests.step_constants_cases import TWO_HEADS_BASE, _contract_head, _law as case_law, predict, two_heads


# ----- assumptions ----------------------------------------------------------------------------------------------------
def _supplied_mark(values=None):
    """`supplied`'s irreducible record of the data law (``values``: its values overwritten after it was built)."""
    mark = A.supplied(DataLaw(tokens=(0.5, 0.5), targets=(0.5, 0.5)), Stated("data law", "s")).irreducible
    if values is not None:
        object.__setattr__(mark, "values", values)
    return mark


def _evidence(fields):
    family = "floored divisor eps-free branch"
    return Stated(f"{family} at h", "s", family=family, **fields)._validate_evidence()


def _premised_evidence():
    """The data law made irreducible where a claim premises it."""
    stated = Stated("data law", "s", irreducible=_supplied_mark())
    with mock.patch.dict(CLAIMS, {"planted": SimpleNamespace(premises=("data law",), discharges=())}):
        return stated._validate_evidence()


ASSUMPTIONS = {
    "tensor_engine.assumptions:Assumptions.__post_init__": refusals(lambda kw: Assumptions(**kw), [
        ({"propagation": "x"},), ({"value_independence": "x"},), ({"sinkhorn_defect_decay": Mono.of(width=-1)},),
        ({"init_coherent": (("h", ()),)},), ({"across_overlaps": (("h", ONE), ("h", ONE))},),
        ({"broadcast_means": (("h", 1),)},), ({"desiderata": ("bogus",)},), ({"route_margin_exponent": "x"},),
        ({"route_margin_exponent": 0},), ({"steps": -1},)]),
    "tensor_engine.assumptions:Beta.__new__": refusals(Beta, [(1.5,), ("x",)]),
    "tensor_engine.assumptions:DataLaw.__post_init__": refusals(lambda law: DataLaw(tokens=law), [((0.5,),)]),
    "tensor_engine.assumptions:Decided.__post_init__": refusals(Decided, [("", "derived", "r")]),
    "tensor_engine.assumptions:Stated.__post_init__": refusals(
        lambda kw: Stated("data law", "s", **kw),
        [({"irreducible": "x"},), ({"irreducible": A.Irreducible(DataLaw, (("tokens", None), ("targets", None)))},),
         ({"irreducible": _supplied_mark((("tokens", None),))},), ({"references": ("a",), "check": "b"},)],
        (TypeError, ValueError, ValueError, ValueError)),
    "tensor_engine.assumptions:Stated._validate_evidence": refusals(_evidence, [
        ({"references": ("no such claim",)},), ({"references": ("adam_clock_bound",)},), ({"check": "bogus"},)]) + (
        Refusal(_premised_evidence, raises=ValueError),),
    "tensor_engine.assumptions:_declared": refusals(A._declared, [(DataLaw, "x")]),
    "tensor_engine.assumptions:_parse": refusals(A._parse, [("x", A.Coherence, False, "c")]),
    "tensor_engine.assumptions:_unit": refusals(A._unit, [(Beta(2), "w")]),
}


# ----- batch and duration schedules -----------------------------------------------------------------------------------
WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))


@cache
def mlp_derivation(optimizer=ADAM):
    return derive_for(mlp(2), optimizer)


@cache
def routed_derivation():
    from tests.test_routing import _tied_router
    return derive_for(_tied_router(cut=False, top=2), ADAM)


def _member_graph(recorded: bool):
    """`unrecorded_member_graph`, or with its member's share recorded (2 of its 8 experts)."""
    from tests.test_rank_reading import unrecorded_member_graph
    graph = unrecorded_member_graph()
    if recorded:
        next(op for op in graph.ops if op.output.name == "up").attrs.update(exposure_scale=Mono(),
                                                                            exposure_constant=Fraction(1, 4))
    return graph


@cache
def _in_batch_derivation():
    from tensor_engine.frontend import trace
    from tests.test_physical_layouts import PAIRS, Contrastive
    return derive_for(trace(Contrastive, PAIRS, (8, 16), {"image": "BF", "tokens": "BT"}).graph, ADAM)


SLOW_RANK_ONE = Chain(Orthogonal(rank=ONE, memory_class="slow"))


def _schedule(transform=ADAM.transform, scale=WEAK, **kw):
    return schedule(transform, scale, **kw)


SDE = {
    "tensor_engine.sde:Exposure.__post_init__": refusals(lambda c: Exposure(constant=c), [(0.5,), (0,)]),
    "tensor_engine.sde:TrainingScale.__post_init__": refusals(lambda kw: TrainingScale(**kw), [
        ({"stationary_response": "bogus"},), ({"axis_ranges": (("batch", 0, 1),)},), ({"duration_exponent": 0.5},),
        ({"mean_noise_ratio": 0},), ({"rho3": -1.0, "innovations": None},), ({"eps_bias": -1.0, "innovations": None},),
        ({"rho3": 1.0},)]),
    "tensor_engine.sde:parameter_exposures": (
        Refusal(lambda: parameter_exposures(mlp(2), ["ghost"]), raises=ValueError),
        Refusal(lambda: parameter_exposures(routed_derivation().graph, routed_derivation().trained_uses),
                raises=DerivationError),
        Refusal(lambda: parameter_exposures(_member_graph(False), ["up"]), raises=DerivationError)),
    "tensor_engine.sde:parameter_schedules": (
        Refusal(lambda: parameter_schedules(_in_batch_derivation(), ADAM, TrainingScale()), raises=DerivationError),
        Refusal(lambda: parameter_schedules(mlp_derivation(), ADAM, {}), raises=ValueError),
        Refusal(lambda: parameter_schedules(mlp_derivation(SLOW_RANK_ONE), SLOW_RANK_ONE, TrainingScale()),
                raises=DerivationError)),
    "tensor_engine.sde:schedule": tuple(Refusal(lambda a=a: _schedule(**a), raises=ValueError) for a in (
        {"exposure": 1}, {"betas": (0.5,)},
        {"transform": transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(Mono.of(width=1), H))},
        {"transform": transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(Mono(), H))},
        {"transform": transform_rule_data(Elementwise(damped=False), memory_class="hybrid")},
        {"scale": replace(WEAK, displacement=Mono.of(width=1))},
        {"transform": Elementwise(memory_class="fixed"),
         "scale": replace(WEAK, stationary_response="skewed", innovations=None)})) + (
             Refusal(mock.patch.object(core, "schedule", mock.Mock(side_effect=core.CoreError("protocol")))(
                         _schedule), raises=core.CoreError),),
}


# ----- buffer families ------------------------------------------------------------------------------------------------
@cache
def _rope_op():
    g = Graph()
    d = g.dim("d")
    return g.rope(g.input("x", d, encoding="dense"), "r", d).producer


@cache
def _alibi_op():
    from tests.tp_primitive_cases import _alibi_attention
    return _alibi_attention().tensors["scores_alibi"].producer


def _alibi_sample(op=None, runtime=True):
    ctx = SimpleNamespace(size=lambda d: 2, runtime_size=(lambda name, axis: 3) if runtime else None)
    return AlibiSlopes(("tokens", 1))._sample(op or _alibi_op(), ctx)


BUFFERS = {
    "tensor_engine.buffers:BufferFamily.__post_init__": refusals(BufferFamily, [(" ", len)]),
    "tensor_engine.buffers:RotaryFrequencies.__post_init__": refusals(lambda b: RotaryFrequencies(base=b), [(0.0,)]),
    "tensor_engine.buffers:RotaryFrequencies._sample": refusals(
        lambda op: RotaryFrequencies()._sample(op, SimpleNamespace(size=lambda d: 4)), [(_alibi_op(),)]),
    "tensor_engine.buffers:AlibiSlopes.__post_init__": refusals(lambda s: AlibiSlopes(("tokens", 1), span=s), [(0.0,)]),
    "tensor_engine.buffers:AlibiSlopes._sample": refusals(_alibi_sample, [(_rope_op(),), (None, False)],
                                                          (ValueError, FrontendError)),
}


# ----- symbolic betas -------------------------------------------------------------------------------------------------
BETA1, BETA2 = Gaps.betas()
GAP1, GAP2 = 1 - BETA1, 1 - BETA2
ZERO_GAP = GAP1 - GAP1

SYMBOLIC = {
    "tensor_engine.symbolic_betas:Gaps.__array_ufunc__": Refusal(lambda: np.sqrt(GAP1), raises=NotRational),
    "tensor_engine.symbolic_betas:Gaps.__pow__": refusals(lambda x, n: x ** n, [(GAP1, 0.5), (ZERO_GAP, -1)],
                                                          (NotRational, ZeroGap)),
    "tensor_engine.symbolic_betas:Gaps.__truediv__": refusals(lambda x: GAP1 / x, [(ZERO_GAP,)], ZeroGap),
    "tensor_engine.symbolic_betas:_pow": refusals(lambda n: _pow(GAP1.num, n, GAP1.size), [(1000,)], NotEvaluated),
}


# ----- rules ----------------------------------------------------------------------------------------------------------
@cache
def _hidden_op():
    return next(op for op in mlp(2).ops if op.param is not None and op.param.name == "W_h1")


def _coherent_entry(dims):
    op = _hidden_op()
    return rules.coherent_entry(op, Assumptions(init_coherent=((op.output, dims),)))


def _broadcast_mean(means):
    op = _hidden_op()
    return rules.broadcast_mean(Assumptions(broadcast_means=means(op)), op)


W = Mono.of(width=1)

RULES = {
    "tensor_engine.rules:coherent_entry": refusals(_coherent_entry, [(("ghost",),)], DerivationError),
    "tensor_engine.rules:_effective_count": refusals(rules._effective_count, [(W, Beta("-1/2"))], DerivationError),
    "tensor_engine.rules:update_gains": refusals(lambda part: rules.update_gains(W, W, Structure.ALIGNED, part=part),
                                                 [("bogus",)]),
    "tensor_engine.rules:propagation_gain": refusals(lambda share, part: rules.propagation_gain(W, W, share, part),
                                                     [(None, "bogus"), (None, "built")]),
    "tensor_engine.rules:broadcast_mean": refusals(_broadcast_mean, [(lambda op: None,)], DerivationError),
}


# ----- small modules --------------------------------------------------------------------------------------------------
def _copy_sources(built):
    graph = Graph()
    d, n = graph.dim("d"), graph.dim("n")
    x = graph.input("x", d, encoding="dense")
    op = graph.expand(x, (n, d), "copies", new=(0,)).producer
    with mock.patch.object(core, "_LIB", core._LIB if built else None):
        return PRIMITIVES[op.kind].copy_axes(op)


def _joined_copies(built):
    """Four parts of one singleton joined: copies with no broadcast, unknown without the core."""
    graph = Graph()
    s, members = graph.dim("s", base_size=1), graph.dim("members", base_size=4)
    x = graph.input("x", s, encoding="dense")
    op = graph.concat([x] * 4, (members,), "copies").producer
    with mock.patch.object(core, "_LIB", core._LIB if built else None):
        return PRIMITIVES[op.kind].copy_flow(op, [frozenset()] * 4, True)


@cache
def _shortconv_centered_case():
    """A shortconv with a zero-initialised per-copy tap matrix, and its copy symmetry's inputs."""
    graph = Graph()
    copy_dim, kernel = graph.dim("n", width=1), graph.dim("kernel")
    param = graph._param("w", (copy_dim,), (kernel,), zero_init=True)
    return graph._op("shortconv", (graph.input("x0", copy_dim, encoding="dense"),), copy_dim, "y", param=param,
                     kernel=kernel).producer


def _centered(relative):
    op = _shortconv_centered_case()
    sym = OpSymmetry((frozenset({"n"}),), ({"n": ONE},), frozenset({"n"}), {"n": ONE}, ONE, {"n": None},
                     {"n": relative}, frozenset())
    return PRIMITIVES["shortconv"].copy_backward(op, [ONE], ONE, rules.ParamScales(None, ONE), ONE, Assumptions(), {},
                                                  sym)


SMALL = {
    "tensor_engine.filter_transforms:AdEMAMix.__post_init__": refusals(
        lambda kw: AdEMAMix(**kw), [({"inner": Elementwise(damped=False)},), ({"memory": 0.5},)]),
    "tensor_engine.filter_transforms:AdEMAMix.mixture": refusals(AdEMAMix(warmup=10).mixture, [(1, 0.0)]),
    "tensor_engine.use_kernels:Uses.across_matrix": refusals(lambda a: Uses(np.eye(2), a).across_matrix, [(np.zeros((3,
                                                                                                                     3)),)]),
    "tensor_engine.use_kernels:Uses.spread_across_matrix": refusals(
        lambda s: Uses(np.eye(2), 0.0, None, s).spread_across_matrix, [(np.zeros((3, 3)),)]),
    "tensor_engine.use_kernels:_variance": refusals(       # tr(A B) = -6 of two structures that are not covariances
        _variance,
        [(-6.0, Uses(np.array([[1.0, -2.0], [-2.0, 1.0]]), 0.0), Uses(np.array([[1.0, 2.0], [2.0, 1.0]]), 0.0), 1,
          "v")]),
    "tensor_engine.use_kernels:_psd": refusals(_psd, [(np.array([[1.0, 2.0], [2.0, 1.0]]),)], FirstStepRefused),
    "tensor_engine.backward_scale:band": refusals(band, [(1, 0.5)]),
    "tensor_engine.defn.copy:broadcasts": Refusal(lambda: _copy_sources(False), raises=DerivationError, core=True),
    "tensor_engine.defn.copy:flow": Refusal(lambda: _joined_copies(False), raises=DerivationError, core=True),
    "tensor_engine.copies:check_weight": refusals(_centered, [(None,)], DerivationError),
}


# ----- the torch optimizer --------------------------------------------------------------------------------------------
def _group(transform=ADAM.transform, weight=None, **extra):
    """One 3 x 4 parameter group of ``transform`` (``weight``: its values, default Gaussian), with a gradient."""
    param = nn.Parameter(torch.randn(3, 4, generator=torch.Generator().manual_seed(0)) if weight is None else weight)
    param.grad = torch.randn(3, 4, generator=torch.Generator().manual_seed(1))
    return {"name": "probe", "betas": (0.9, 0.99), "params": [param], "lr": 0.1, "transform": transform, "eps": 1e-8,
            "optimizer": Chain(transform), **extra}


def _optimizer(**extra):
    return EngineOptimizer([_group(**extra)])


def _stepped(**extra):
    optimizer = _optimizer(**extra)
    if extra.pop("sparse", False):
        optimizer.param_groups[0]["params"][0].grad = torch.zeros(3, 4).to_sparse()
    return optimizer.step()


def _update_config(optimizer):
    from tests.plants.refusals_4 import hidden
    param, geometry, _ = hidden()
    return update_config(optimizer, param, geometry)


def _polar(m: torch.Tensor, steps: int | None = None) -> torch.Tensor:
    """`torch_optim._polar` of ``m``; ``steps``: Newton-Schulz run that many steps, not its convergence bound."""
    with mock.patch.object(torch_optim, "math", SimpleNamespace(
            ceil=lambda bound: math.ceil(bound) if steps is None else steps - 8, log=math.log, sqrt=math.sqrt)):
        return torch_optim._polar(m)


@cache
def _derived(name: str) -> dict:
    """The update config, descriptor and contract of refusals_4's hidden matrix derived for MUON or ADAM (``name``)."""
    from tests.plants.refusals_4 import hidden
    param, geometry, _ = hidden()
    optimizer = {"muon": MUON, "adam": ADAM}[name]
    config = {**update_config(optimizer, param, geometry), "optimizer": optimizer}
    return {**config, "contract": update_contract(optimizer, param, geometry).update + (layout_item(config),)}


def _loaded(saved, derived, edit=None, hook=None):
    """A one-group optimizer, derived for MUON or by hand (``derived`` False: no contract), loading its own state saved
    under the contract of ``saved`` ("muon", "adam" or None: none), its saved group's other keys edited by ``edit``;
    ``hook``: a "pre" or "post" load-state-dict hook registered, leaving the state as it is."""
    config = _derived("muon") if derived else {key: v for key, v in _derived("muon").items() if key != "contract"}
    optimizer = EngineOptimizer([_group(**config)])
    if hook == "pre":
        optimizer.register_load_state_dict_pre_hook(lambda optimizer, state: None)
    elif hook == "post":
        optimizer.register_load_state_dict_post_hook(lambda optimizer: None)
    state = optimizer.state_dict()
    state["param_groups"][0]["contract"] = None if saved is None else _derived(saved)["contract"]
    state["param_groups"][0].update(edit or {})
    optimizer.load_state_dict(state)


def _keyed(key: str):
    """Muon's transform subclassed outside the engine, declaring ``key`` (registered only while it is built)."""
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        return dataclass(frozen=True)(type("Keyed", (type(MUON.transform),), {"contract_key": key}))()


def _run_keyed(key: str):
    """A group derived for the keyed transform "mine@1" (refusals_4's hidden matrix) executing the one keyed ``key``."""
    from tests.plants.refusals_4 import hidden
    param, geometry, _ = hidden()
    config = {**_derived("muon"), "transform": _keyed(key)}
    contract = update_contract(Chain(_keyed("mine@1")), param, geometry).update + (layout_item(config),)
    return EngineOptimizer([_group(**{**config, "contract": contract})])


GAUSSIAN = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
SHAMPOO_BLOCKS = Chain(Kronecker(block=4))      # blocked Shampoo: no torch execution
TANGENT = {"step": "tangent", "sphere": True}

TORCH_OPTIM = {
    "tensor_engine.torch_optim:update_config": refusals(_update_config, [(SHAMPOO_BLOCKS,)],
                                                        UnsupportedMeasurementError),
    "tensor_engine.torch_optim:EngineOptimizer.__init__": Refusal(lambda: EngineOptimizer([{"params": []}]),
                                                                  raises=ValueError),
    "tensor_engine.torch_optim:EngineOptimizer.add_param_group": (
        *refusals(lambda kw: EngineOptimizer([_group(), _group(**kw)]), [
            ({"kind": "adam"},), ({"memory_class": "slow"},), ({"optimizer": None},), ({"optimizer": SGD},)]),
    ),
    "tensor_engine.torch_optim:EngineOptimizer._validate": (
        *refusals(lambda kw: EngineOptimizer([_group(), _group(**kw)]), [
            ({"eps": None},), ({"betas": (0.9, 0.0)},), ({"eps": -1e-8},), ({"eps": math.nan},)]),
        Refusal(lambda: _optimizer(transform=SHAMPOO_BLOCKS.transform), raises=UnsupportedMeasurementError),
    ),
    "tensor_engine.torch_optim:EngineOptimizer._validate_contract": refusals(
        lambda edit, momentum=None: EngineOptimizer([edit(_group(**_derived("muon")))], momentum=momentum), [
            (lambda g: g, 0.5), (lambda g: {**g, "momentum": 0.5},),
            (lambda g: {**g, "transform": with_settings(g["transform"], momentum=0.5)},),
            (lambda g: {**{k: v for k, v in g.items() if k != "transform"}, "direction": "adam"},),
            (lambda g: {**g, "sphere": True},), (lambda g: {**g, "contract": _derived("adam")["contract"]},),
            (lambda g: {**g, "side": "out"},), (lambda g: {**g, "out_ndim": 0},), (lambda g: {**g, "group_ndim": 1},),
            (lambda g: {**g, "transposed": True},),
            (lambda g: {**g, "weight_decay": 0.1, "gradient_coupled_l2": True},)]) + refusals(
        _run_keyed, [("mine@2",)]) + refusals(
        _loaded, [("muon", True, {"side": "out"}), ("muon", True, {"sphere": True}),
                                  ("muon", True, {"weight_decay": 0.1, "gradient_coupled_l2": True})]) + (Refusal(
        lambda: EngineOptimizer([_group(**{**_derived("muon"), "contract": tuple(
            "manifold: 'user.Mine()'" if i.startswith("manifold: ") else i for i in _derived("muon")["contract"])})]), raises=UnsupportedMeasurementError),),
    "tensor_engine.torch_optim:EngineOptimizer.load_state_dict": refusals(
        _loaded, [("adam", True), (None, True), ("muon", False), ("muon", True, None, "pre"),
                                  ("muon", True, None, "post")]),
    "tensor_engine.torch_optim:EngineOptimizer._validate_tangent": refusals(
        EngineOptimizer._validate_tangent, [({"step": "raw", "tangent_gap": 1e-3},),
                                                               ({"step": "tangent", "sphere": False},),
                                                               ({**TANGENT, "transform": ADAM.transform},)],
        (ValueError, ValueError, UnsupportedMeasurementError)),
    "tensor_engine.torch_optim:EngineOptimizer._validate_constraint": refusals(
        EngineOptimizer._validate_constraint, [
            ({"constraint": "bogus"},), ({"constraint": "stiefel", "sphere": False, "per": "matrix"},),
            ({"constraint": "spectral_ball", "sphere": True, "step": "raw"},)]),
    "tensor_engine.torch_optim:EngineOptimizer._validate_decay": refusals(
        EngineOptimizer._validate_decay, [({"sphere": True,
                                                                                        "weight_decay": 0.1},)]),
    "tensor_engine.torch_optim:EngineOptimizer._stiefel_points": refusals(
        lambda w: _optimizer(transform=MUON.transform, weight=w, sphere=True, constraint="stiefel"),
        [(torch.zeros(3, 4),)], UnsupportedMeasurementError),
    "tensor_engine.torch_optim:_polar": refusals(_polar, [
        (torch.full((3, 4), math.nan),), (torch.zeros(3, 4),), (torch.ones(3, 4),), (GAUSSIAN, 1)],
        UnsupportedMeasurementError),
    "tensor_engine.torch_optim:EngineOptimizer.step": refusals(lambda kw: _stepped(**kw),
                                                               [({"transform": SGD.transform, "sparse": True},),
        ({"transform": SGD.transform, "step": "raw", "constraint": "spectral_ball", "weight_decay": 10.0},)],
        (UnsupportedMeasurementError, ValueError)),
}


# ----- the torch model ------------------------------------------------------------------------------------------------
def _model(graph, base, optimizer=ADAM):
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    return GraphModel(graph, d, parameterize(d, optimizer), Shape(base, {"width": 1.0}, {}))


MLP_BASE = {"in": 8, "hidden": 16, "out": 4}


@cache
def _mlp_model():
    return _model(mlp(2), MLP_BASE)


def _lineage(extent):
    """An MLP whose readout's recorded physical shape reads ``extent`` as its position count."""
    graph = mlp(2)
    op = next(op for op in graph.ops if op.output.name == "W_out")
    op.attrs["physical_shape"] = ("batch", extent, *op.output.dims)
    return _model(graph, MLP_BASE)


def _rope_model():
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.rope(g.linear(g.input("tokens", vocab), d, "embed"), "rotated", d, buffer="freqs")
    g.loss(g.linear(x, vocab, "readout"))
    return _model(g, {"vocab": 8, "d": 8})


def _fixed_buffer(name, value=None):
    model = _rope_model()
    if value is not None:
        setattr(model, model._fixed_buffer_names["freqs", 0], value)
    return model.fixed_buffer(name, 0)


@cache
def _alibi_model():
    from tests.tp_primitive_cases import ALIBI_BASE, _alibi_attention
    model = _model(_alibi_attention(), ALIBI_BASE)
    model(torch.zeros(1, 3, dtype=torch.long))
    return model


def _family_buffer(value=None):
    model = _alibi_model()
    storage = model._fixed_buffer_names["alibi", 0]
    with mock.patch.object(model, storage, torch.empty(0) if value is None else value):
        return model.fixed_buffer("alibi", 0)


def _dense_mlp():
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("out"), "W"))
    return _model(g, {"in": 4, "out": 3})


@cache
def _tied_heads():
    from tests.test_executor import _BASE, _normed, _refusal, _tied_head
    return (_refusal(_tied_head(_normed), _BASE)[1],
            _refusal(_tied_head(lambda g, h: g.act(h, "tanh", name="a")), _BASE)[1])


TOKENS = torch.zeros(2, 3, dtype=torch.long)

TORCH_MODEL = {
    "tensor_engine.torch_model:GraphModel.__init__.<locals>.validate_lineage": refusals(
        _lineage, [(("input", "ghost", 1),)]),
    "tensor_engine.torch_model:GraphModel._runtime_size": refusals(
        lambda name: _alibi_model()._runtime_size(name, 1), [("ghost",)]),
    "tensor_engine.torch_model:GraphModel.fixed_buffer": refusals(_fixed_buffer, [
        ("ghost",), ("freqs",)]) + refusals(_family_buffer, [(torch.ones(1),)]),
    "tensor_engine.torch_model:GraphModel.forward": (
        Refusal(lambda: _dense_mlp()(TOKENS), raises=ValueError),
        Refusal(lambda: _mlp_model()(None), raises=ValueError)),
    "tensor_engine.torch_model:GraphModel.predicted_rms": refusals(
        lambda inputs: _mlp_model().predicted_rms(4, inputs=inputs), [({"x": 1.0},), ({"ghost": 1.0},)]),
    "tensor_engine.torch_model:GraphModel.predicted_rms.<locals>.run": (
        Refusal(lambda: _tied_heads()[1].predicted_rms(4), raises=DerivationError),
        Refusal(lambda: _tied_heads()[0].predicted_rms(4, unit_inputs=True), raises=DerivationError)),
    "tensor_engine.torch_model:loss_fn": refusals(
        lambda targets: loss_fn([torch.zeros(2, 3, 4)], targets),
        [(torch.zeros(2, 4, dtype=torch.long),)]),
}


# ----- dropout --------------------------------------------------------------------------------------------------------
def timm_drop_path(x, drop_prob=0.0, training=False, scale_by_keep=True):
    """timm's `drop_path` (`dropout.external_drop_paths` finds it in ``sys.modules``), as the engine executes it."""
    return drop_path(x, drop_prob, training)


def torchvision_stochastic_depth(input, p, mode, training=True):
    """torchvision's `stochastic_depth` in mode "row", as the engine executes it."""
    return drop_path(input, p, training)


class _TimmDrop(nn.Module):
    """timm's `DropPath`: its module-level function, ``keep``: scale_by_keep."""

    def __init__(self, keep):
        super().__init__()
        self.keep = keep

    def forward(self, x):
        return timm_drop_path(x, 0.1, True, self.keep)


class _TorchvisionDrop(nn.Module):
    """torchvision's `StochasticDepth` in ``mode``."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        return torchvision_stochastic_depth(x, 0.1, self.mode, True)


def _traced_drop(make, library):
    """`test_dropout`'s residual stack with ``make()`` on its branches, ``library`` (module, function, its name)
    loaded."""
    from tests.test_dropout import _trace_stack
    module, function, name = library
    with mock.patch.dict(sys.modules, {module: SimpleNamespace(**{name: function})}):
        return _trace_stack(make)


DROP_LIBRARIES = {"timm": ("timm.layers.drop", timm_drop_path, "drop_path"),
                  "torchvision": ("torchvision.ops.stochastic_depth", torchvision_stochastic_depth,
                                  "stochastic_depth")}


@cache
def _dropout_op(per="coordinate"):
    g = Graph()
    return g.dropout(g.input("x", g.dim("d"), encoding="dense"), 0.1, "dropped", per=per).producer


def _dropout_first_step(per="coordinate", noted=False):
    op = _dropout_op(per)
    sc = StepContext(context(notes={op.inputs[0]: None} if noted else {}), 1, 4, frozenset())
    return PRIMITIVES["dropout"].first_step(op, [Stat(1.0)], None, sc)


def _dropout_limit(exponent, per):
    from tensor_engine.tp.program import LimitModel
    graph = dropout_mlp(p=0.2, ratio=Mono.of(width=exponent), per=per)
    d = derive_for(graph, ADAM)
    model = LimitModel(graph, d, parameterize(d, ADAM), ADAM, {"in": 4, "hidden": 4, "out": 3}, virtual=4, sample=8)
    return model.forward(torch.zeros(2, 1, dtype=torch.long), inputs={"x": torch.ones(2, 1, 4, dtype=torch.float64)})


DROPOUT = {
    "tensor_engine.score_clip:ScoreClip.__init__": refusals(
        lambda tau: ScoreClip(SimpleNamespace(graph=Graph(), track=set()), tau), [(-1.,), (0.,), (math.inf,)]),
    "tensor_engine.defn.mask:probability": refusals(probability, [(.5, 2.**27)]),
    "tensor_engine.defn.mask:channel": refusals(
        lambda law: channel(PRIMITIVES["dropout"].defn(_dropout_op()).out, law), [(None,)]),
    "tensor_engine.primitives.dropout:Dropout.dropout": refusals(
        lambda kw: Graph().dropout(Graph().input("x", Graph().dim("d")), **kw), [({"per": "bogus"},),
                                                                                      ({"p": 1.0},)]),
    "tensor_engine.frontend:_Builder.bind_dropout": refusals(
        lambda rates, training: _Builder.bind_dropout(None, SimpleNamespace(name="drop"), "x", rates, training,
                                                      "example"), [((0.1, 0.1), (True, False)), ((1.5,),
                                                                                                 (True,))], FrontendError),
    "tensor_engine.step_constants:mask_rule": refusals(_dropout_first_step, [("example",),
                                                                                              ("coordinate", True)],
                                                                    FirstStepRefused),
    "tensor_engine.primitives.dropout:Dropout.limit": refusals(_dropout_limit, [
        (-1, "example"), (Fraction(-1, 4), "coordinate")], LimitRefusal),
    "tensor_engine.primitives.dropout:Dropout.trace": (
        Refusal(lambda: _traced_drop(lambda: _TimmDrop(False), DROP_LIBRARIES["timm"]), raises=FrontendError),
        Refusal(lambda: _traced_drop(lambda: _TorchvisionDrop("batch"), DROP_LIBRARIES["torchvision"]),
                raises=FrontendError)),
}


# ----- feature reductions and offsets ---------------------------------------------------------------------------------
def _feature_reduce(fault=None):
    g = Graph()
    a, b, c = g.dim("a", width=1), g.dim("b"), g.dim("c")
    x = g.input("x", (a, b), encoding="dense")
    if fault == "layout":       # a contraction records no physical layout
        x = g.contract(*(g.input(n, (a, b, c), encoding="dense") for n in "uv"), over=c, name="uv")
    arguments = {"x": x, "over": b, "out": (a,), "operation": "sum", "axes": (-1,)} | {
        "operation": {"operation": "max"}, "over": {"over": c}, "rank": {"axes": (5,)}, "twice": {"axes": (-1, -1)},
        "selects": {"axes": (-2,)}, "out": {"out": ()}, "none": {"over": (), "axes": ()}}.get(fault, {})
    return g.feature_reduce(arguments["x"], arguments["over"], arguments["out"], "reduced", arguments["operation"],
                            arguments["axes"], False)


def reordered_feature_reduce(ambiguous: bool, both: bool = False, retain_repeated: bool = False):
    g = Graph()
    d = g.dim("repeated", base_size=3)
    a = g.dim("unique", base_size=4, **({"width": 1} if retain_repeated else {}))
    x = g.input("x", (d, d, a) if ambiguous else (d, a, d), encoding="dense")
    x.layout = ("batch", g.counts.seq, d, a, d)
    if retain_repeated:
        over, out, axes = (a,), (d, d), (3,)
    else:
        over, out, axes = ((d, d), (a,), (2, 4)) if both else ((d,), (a, d), (2,))
    y = g.feature_reduce(x, over, out, "reduce", "sum", axes, False)
    g.loss(y)
    return g, y


def _reduce_links(ambiguous: bool):
    _, y = reordered_feature_reduce(ambiguous)
    return PRIMITIVES["feature_reduce"].axis_links(y.producer)


def _offset_op(**attrs):
    g = Graph()
    op = g.offset(g.input("x", g.dim("d"), encoding="dense"), "shifted", **({"value": 1.0} if not attrs else
                                                                             {"table": "t"})).producer
    op.attrs.update(attrs)
    return op


def _masked_offset(value):
    """Causal-window scores shifted by the constant ``value``, run by the width limit."""
    from tensor_engine.tp.program import LimitModel
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    q, k, v = (g.linear(x, d, f"W_{name}") for name in "qkv")
    scores = g.keymask(g.contract(q, k, over=d, name="scores", scale=Mono.of(width=-1)), "masked", "window", count=2)
    o = g.attend(g.softmax(g.offset(scores, "shifted", value=value), "probs", mask="none"), v, "attn")
    g.loss(g.linear(o, vocab, "readout"))
    derivation = derive_for(g, SGD)
    model = LimitModel(g, derivation, parameterize(derivation, SGD), SGD, {"vocab": 8, "d": 8}, virtual=4, sample=8)
    return model.forward(torch.zeros(1, 3, dtype=torch.long))


@cache
def _offset_limit_call():
    """`Offset.limit`'s arguments in the width limit of finite-shifted masked scores."""
    (args, _), = calls(type(PRIMITIVES["offset"]), "limit", lambda: _masked_offset(1.0))
    return args


def _offset_limit(value):
    """`Offset.limit` called again at the constant ``value`` (the derivation refuses a non-finite one upstream)."""
    primitive, op, *rest = _offset_limit_call()
    return primitive.limit(replace(op, attrs={**op.attrs, "value": value}), *rest)


OFFSETS = {
    "tensor_engine.primitives.feature_reduce:FeatureReduce.axis_links": refusals(
        _reduce_links, [(True,)], UnlinkedAxes),
    "tensor_engine.primitives.feature_reduce:FeatureReduce.feature_reduce": refusals(_feature_reduce, [
        (fault,) for fault in ("operation", "none", "over", "layout", "rank", "twice", "selects", "out")]),
    "tensor_engine.primitives.offset:Offset.offset": refusals(
        lambda kw: Graph().offset(Graph().input("x", Graph().dim("d")), "o", **kw),
        [({"buffer": "b"},)]),
    "tensor_engine.primitives.offset:_constant": (
        Refusal(lambda: offset_module._constant(_offset_op(table_value=[1.0], table_selection=("x",)),
                                                torch.zeros(())), raises=ValueError),
        Refusal(lambda: offset_module._constant(_offset_op(buffer_axis=0)), raises=FirstStepRefused)),
    "tensor_engine.primitives.offset:Offset.limit": refusals(_offset_limit, [(float("-inf"),)], LimitRefusal),
}


# ----- the Lean rule export -------------------------------------------------------------------------------------------
def _duplicate_rule_set():
    """The registry with a second primitive whose rule set is a copy of the linear map's (one name, two sets)."""
    linear = PRIMITIVES["linear"]
    twin = type("Twin", (type(linear),), {"rule_set": copy.copy(linear.rule_set)})()
    with mock.patch.dict(PRIMITIVES, {"twin": twin}):
        return lean.rule_sets()


def _aliased_parts():
    """The rule parts where the grouped map's module imports the linear map's fan-out by name."""
    from tensor_engine.defn import matrix
    from tensor_engine.primitives import grouped
    with mock.patch.dict(vars(grouped), {"FAN_OUT_ALIAS": matrix.FAN_OUT}):
        return lean.parts()


LEAN = {
    "tensor_engine.rulelang.lean:_modelled_axis": refusals(lean._modelled_axis, [("over",)]),
    "tensor_engine.rulelang.lean:_rank_argument": refusals(lean._rank_argument, [(MaxOf(Var("rank")),)]),
    "tensor_engine.rulelang.lean:expr": refusals(lean.expr,
                                                 {(MaxOf(Var("rank")),): ValueError, (Str("how"),): TypeError}),
    "tensor_engine.rulelang.lean:_fold": refusals(lean._fold, [("add", (), {})]),
    "tensor_engine.rulelang.lean:rule_sets": Refusal(_duplicate_rule_set, raises=ValueError),
    "tensor_engine.rulelang.lean:parts": Refusal(_aliased_parts, raises=ValueError),
}


# ----- first-step constants -------------------------------------------------------------------------------------------
def _step(graph, base, optimizer=ADAM, **kw):
    return step_constants(_model(graph, base, optimizer), optimizer, betas=DEFAULT_BETAS, **kw)


def _readout(out=4):
    return _contract_head(readout=True), {"in": 8, "head": 16, "out": out}


def _valued():
    """The readout's entries declared the loss terms (law "value"): no derived first-step moments."""
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("out"), "W_out"), Objective("value", "sum"))
    return g, {"in": 8, "out": 4}


def _identical_bias_copies():
    """A bias over d copies of a dense input, averaged over d: identical copies (`provenance.copy_sums`), read
    coherent, which the first step's gradient law cannot read."""
    g = Graph()
    d, f, one = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1)
    copies = g.bias(g.input("x", (d, f), "dense"), "b", dims=(f,))
    copies.layout = ("batch", ONE, d, f)
    out = g.feature_reduce(copies, d, (one, f), "mean", "mean", (2,), True)
    g.loss(g.linear(out, (g.dim("classes", base_size=8),), "W_out"), CROSS_ENTROPY)
    return g, {"d": 8, "f": 8, "one": 1, "classes": 8}


def _two_losses(targets=None):
    """Two cross-entropy heads on one trunk (`step_constants_cases.two_heads`) under the target law ``targets``."""
    return _step(two_heads(True), TWO_HEADS_BASE, batch=2, seq_len=4, data=DataLaw(targets=targets))


_two_losses_once = cache(_two_losses)


def _sliced_second():
    """`_two_losses`' graph with its second head reading the first position alone: the losses' rows differ."""
    g = Graph()
    i, d, a, b = g.dim("in"), g.dim("d", width=1), g.dim("a"), g.dim("b")
    h = g.act(g.linear(g.input("x", i, encoding="dense"), d, "W_h"), "tanh", name="h_h")
    g.loss(g.linear(h, a, "head_a"), CROSS_ENTROPY)
    g.loss(g.linear(g.slice(h, (d,), "first", position_index=(1, slice(0, 1))), b, "head_b"), CROSS_ENTROPY)
    return _step(g, TWO_HEADS_BASE, batch=2, seq_len=4)


def _tied_depth():
    graph = prenorm_mlp_stack(gain=True)
    graph.tie_depth("W_a", "W_b", "ln")
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"in": 4, "d_model": 4, "d_ff": 8, "out": 3},
                                                             {"width": 1, "depth": 1}, {"stream": 3}))
    return step_constants(model, ADAM, betas=DEFAULT_BETAS)


def _series():
    """One square weight used twice in series (tied weights)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.act(g.linear(g.input("x", d, encoding="dense"), d, "W1"), "tanh")
    g.loss(g.linear(g.linear(h, d, "W2", shared="W1"), g.dim("out"), "W"), CROSS_ENTROPY)
    return g, {"d": 8, "out": 4}


def _correlated_product():
    from tests.test_lineage import _model as lineage_model, _trace
    traced = _trace(lambda m, x: x * F.rms_norm(x, (m.width,)))
    model = lineage_model(traced, derive_for(traced.graph, ADAM))
    return step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)


def _own_rows():
    return step_constants(_tied_heads()[0], ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)


def _pooled_two_losses():
    """A pool's coupled gradient (`Stat.coupled`) reached by two readouts' losses."""
    from tests.first_step_graphs import BASE, BATCH, SEQ
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding=DENSE), d, "W_in")
    pooled = g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z", zero_init=True), g.dim("block"), "pooled", out=(d,))
    for classes in ("classes", "classes_b"):
        g.loss(g.linear(pooled, g.dim(classes), f"W_{classes}"), CROSS_ENTROPY)
    return predict(g, ADAM, {**BASE, "classes_b": BASE["classes"]}, {}, BATCH, SEQ)


def _coupled_under_muon():
    from tests.first_step_graphs import BASE, BATCH, SEQ, pool_graph
    return predict(pool_graph(zero_logits=True, shared=True), MUON, BASE, {}, BATCH, SEQ)


class _Projection(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.linear = nn.Linear(3, features)

    def forward(self, x):
        return self.linear(x)


def _projected(layout):
    """A traced projection of an input laid out as ``layout`` ("BTF", or "BHWF": two position axes)."""
    from tensor_engine.frontend import trace
    shape = (2, 4, 3) if layout == "BTF" else (2, 4, 4, 3)
    traced = trace(_Projection, lambda m: (torch.randn(*shape),), (8, 16), {"x": layout}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    model = GraphModel(traced.graph, d, parameterize(d, ADAM),
                       Shape(traced.base_sizes, traced.ratios({"width": 8}), {}))
    return step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)


def _scaled_probs(factor):
    """The attention block's step with its softmax output executed at scale ``factor`` (its consumers read its
    prediction metadata)."""
    from tests.plants.refusals_0 import attention_model, attention_step
    model = attention_model()
    op = next(op for op in model.graph.ops if op.kind == "softmax")
    with mock.patch.dict(model.op_scale, {(op, 0): factor}):
        return attention_step()


TANGENT_MUON = Sphere(Chain(Orthogonal(branch="linear")), step="tangent")


def _vocabulary_step(tokens=None):
    """Steps of an embedding of one-hot tokens read out, at the token law ``tokens``."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    g.loss(g.linear(g.act(g.linear(g.input("tokens", vocab), d, "embed"), "tanh"), vocab, "readout"), CROSS_ENTROPY)
    return _step(g, {"vocab": 4, "d": 8}, seq_len=4, data=DataLaw(tokens=tokens) if tokens else None)


@cache
def _pool_result():
    from tests.first_step_graphs import BASE, BATCH, SEQ, pool_graph
    return predict(pool_graph(), ADAM, BASE, {}, BATCH, SEQ)


def _cross(other):
    steps = _pool_result().params
    return steps[("W_v", 0)].cross_factor(steps[(other, 0)], 4.0)


def _sc(**fields):
    return StepContext(context(), 1, 4, frozenset(), **fields)


KERNEL = Uses(np.eye(4), 0.0)


def _coherence(x, g):
    return _sc().coherence(_hidden_op(), x, g, 4.0)


@cache
def _lookup_call():
    """`StepContext.lookup_columns`' first call (its context, tensor, uses and signal) in the token embedding's step."""
    calls = []
    real = StepContext.lookup_columns

    def spy(self, *args):
        calls.append((self, *args))
        return real(self, *args)
    with mock.patch.object(StepContext, "lookup_columns", spy):
        _vocabulary_step()
    return calls[0]


def _lookup(probs=None, encoding=None, positions=None, ids=False):
    sc, tensor, uses, delta = _lookup_call()
    sc = replace(sc, token_probs=probs)
    tensor = tensor if encoding is None else replace(tensor, encoding=encoding)
    if ids:     # computed ids (the identity map) read at twice their positions
        n = sc.ctx.numel(tensor.dims)
        tensor, uses = replace(tensor, ids=IdMap(tensor.dims[0], Mono(), 0, n, 1, False, torch.int64, ((n, n),),
                                                 ((None, lambda t: t),))), 2 * uses
    delta = delta if positions is None else replace(delta, uses=None, positions=positions)
    return sc.lookup_columns(tensor, uses, delta)


def _law(uses=8, **fields):
    return replace(case_law(uses), **fields)


def _unselected_lookup(selected):
    """SGD's action on a lookup's column whose selection count is ``selected`` (None: not derived)."""
    column = sc_module.Column(4, 2.0, 1.0, 1.0, selected)
    law = sc_module.GradientLaw(4, (column,), 1.0, Stat(0.1), 8.0, True, None)
    return action_module._lookup(law, SGD.transform, calculus.StepMap.LINEAR)


def _spectral(g, f=lambda t: t, normalised=True):
    return spectral_divergence(np.asarray(g, dtype=float), f, lambda t: np.ones_like(t), normalised)


@cache
def _profile_case(kind):
    """A ``kind`` op of a dense input: an act carries a gradient's profile, a norm maps it, a contraction declares no
    map of it; "misread" is the act read as if its input had other features (no graph builds one: `Graph._same`)."""
    g = Graph()
    a, b = g.dim("a"), g.dim("b")
    x = g.input("x", (b, a), encoding="dense")
    if kind in ("contract", "norm"):
        return (g.contract(x, x, over=a, name="xx") if kind == "contract" else g.norm(x, "n", gain=False)).producer
    op = g.act(x, "tanh").producer
    return op if kind == "act" else replace(op, inputs=(g.input("y", a, encoding="dense"),))


def _profiled(kind, profile=np.ones(16), backward=lambda g: (g,)):
    op = _profile_case(kind)
    return sc_module._profiled(op, Stat(1.0, profile=profile), StepRule(backward), _sc())


def _law_entries(along, entrywise):
    return sc_module._law_entries(_hidden_op(), _law(x=Stat(1.0, along=Along(0.0, along))), entrywise)


STEP = {
    "tensor_engine.step_constants:step_constants": (
        Refusal(_tied_depth, raises=FirstStepRefused),
        Refusal(lambda: _step(*_readout(), input_stats={"ghost": None}), raises=ValueError),
        Refusal(lambda: _two_losses((0.7, 0.1, 0.1, 0.1)), raises=FirstStepRefused),
        Refusal(lambda: _step(*_valued()), raises=FirstStepRefused),
        Refusal(lambda: _step(_contract_head(), {"in": 8, "head": 16}), raises=FirstStepRefused),
        Refusal(lambda: _step(*_readout(1)), raises=FirstStepRefused)),
    "tensor_engine.step_constants:_compose": tuple(Refusal(fault, raises=FirstStepRefused) for fault in (
        _own_rows, _correlated_product, lambda: _step(*_series()),
        lambda: _step(*_readout(), optimizer=TANGENT_MUON), _coupled_under_muon, _sliced_second, _pooled_two_losses)),
    "tensor_engine.step_constants:StepConstants.loss": refusals(lambda names: _two_losses_once().loss(names),
                                                                [(None,)], FirstStepRefused),
    "tensor_engine.step_constants:ParamStep._one_loss": refusals(
        lambda name: _two_losses_once().params[(name, 0)].jacobian_ms, [("W_h",)], FirstStepRefused),
    "tensor_engine.step_constants:_rule": (
        *refusals(_scaled_probs, [(2.0,)], FirstStepRefused),
        Refusal(lambda: _step(*_identical_bias_copies()), raises=UnsupportedFirstStepError)),
    "tensor_engine.step_constants:_input_positions": Refusal(lambda: _projected("BHWF"), raises=FirstStepRefused),
    "tensor_engine.step_constants:_input_stat": Refusal(lambda: _vocabulary_step((0.5, 0.5)), raises=ValueError),
    "tensor_engine.step_constants:GradientLaw.__post_init__": refusals(
        lambda delta, mean=0.0: _law(delta=delta, mean=mean),
        [(Stat(0.1, profile=np.ones(3)),), (Stat(0.1, profile=np.ones(16)), 1.0)], FirstStepRefused),
    "tensor_engine.step_constants:ParamStep.cross_factor": refusals(_cross, [("W_out",)], FirstStepRefused),
    "tensor_engine.step_constants:StepContext.coherence": refusals(
        _coherence,
        [(Stat(1.0, positions=2), Stat(1.0, loss_kernel=KERNEL)), (Stat(1.0), Stat(1.0))],
        (ValueError, UnsupportedFirstStepError)),
    "tensor_engine.step_constants:StepContext.uses_of": refusals(
        lambda x: _sc().uses_of(x), [(Stat(1.0, uses=Uses(np.eye(2), 0.0)),)]),
    "tensor_engine.step_constants:StepContext.lookup_columns": refusals(_lookup, [
        ((0.5, 0.5),), (None, POSITION_INDEX, 3), (None, None, None, True)]),
    "tensor_engine.step_constants:_correlation": refusals(sc_module._correlation,
                                                          [(np.array([[1.5]]), 1)], FirstStepRefused),
    "tensor_engine.step_constants:mix_uses": refusals(
        lambda parts: mix_uses(_sc(), parts),
        [(((Stat(1.0, positions=2), 1.0), (Stat(1.0, positions=3), 1.0)),)]),
    "tensor_engine.step_constants:chi2_mean": refusals(lambda dof: chi2_mean((1,), 1.0, dof, 0.0),
                                                       [(2.0,)], FirstStepRefused),
    "tensor_engine.step_constants:_row_scale": refusals(
        lambda spectrum: sc_module._row_scale(_law(delta=Stat(0.1, profile=np.ones(16),
                                                              spectrum=spectrum))), [(np.arange(16.0, 0.0,
                                                                                                -1.0),)], FirstStepRefused),
    "tensor_engine.step_constants:spectral_divergence": refusals(_spectral, [
        (np.zeros((2, 2)),), (np.diag([1.0, 0.0]), lambda t: t + 1.0)]),
    "tensor_engine.step_constants:gradient_matrix": refusals(lambda rows, cols: gradient_matrix(
        case_law(rows=rows, cols=cols)), [(1 << 12, 1 << 13)], FirstStepRefused),
    "tensor_engine.step_constants:_executed_first": refusals(
        lambda g: sc_module._executed_first(SGD.transform, np.asarray(g), DEFAULT_BETAS),
        [(np.full((2, 2), np.inf),)], FirstStepRefused),
    "tensor_engine.step_constants:drawn_action": refusals(
        lambda law: drawn_action(law, SGD.transform, DEFAULT_BETAS),
        [(_law(x=None),), (_law(delta=Stat(0.0)),)], FirstStepRefused),
    "tensor_engine.step_constants:_span_action": refusals(
        lambda delta: sc_module._span_action(_law(uses=1e4, delta=delta), SGD.transform, DEFAULT_BETAS),
        [(Stat(0.0),)], FirstStepRefused),
    "tensor_engine.action:_lookup": refusals(_unselected_lookup, [(None,)], FirstStepRefused),
    "tensor_engine.step_constants:_loss_stat": refusals(lambda probs: sc_module._loss_stat(4, 1.0, 1, 1, probs),
                                                        [((0.5, 0.5),)]),
    "tensor_engine.step_constants:_profiled": refusals(_profiled, [
        ("contract",), ("misread",), ("norm", np.ones(16), lambda g: (replace(g, profile=np.ones(3)),))],
        UnsupportedFirstStepError),
    "tensor_engine.step_constants:_law_entries": refusals(_law_entries, [
        (np.eye(2), False), (np.diag([1.0, 2.0]), True)], UnsupportedFirstStepError),
    "tensor_engine.step_constants:_total": refusals(sc_module._total, [
        ([Stat(1.0, positions=2), Stat(1.0, positions=3)],), ([Stat(1.0, coupled=Coupling(None, 1.4)), Stat(1.0)],),
        ([Stat(1.0, profile=np.ones(2)), Stat(1.0, profile=np.ones(3))],)],
        (ValueError, FirstStepRefused, ValueError)) + refusals(        # one coupling of exactly the paths it sums
        sc_module._total, [
            ([Stat(1.0, coupled=Coupling(None, 1.4, (), 2)), Stat(0.0, coupled=Coupling(None, 1.4, (), 2))],),
            ([Stat(1.0, coupled=Coupling(None, 1.4, (), 2)), Stat(1.0, coupled=Coupling(None, 1.5, (), 2))],)],
        FirstStepRefused),
    "tensor_engine.step_constants:coupled_population": refusals(          # (K - 1) ceiling sqrt(kurtosis) against 5%
        sc_module.coupled_population,
        [("W", 0.0004, 9.0, 50.0), ("W", 0.0003, 16.0, 50.0), ("W", 0.0003, 9.0, 60.0)], FirstStepRefused),
    "tensor_engine.step_constants:coherent_mean": refusals(               # a low-rank mean under a step not entrywise
        sc_module.coherent_mean, [("W", 0.1, True, False)], FirstStepRefused)
    + refusals(sc_module.coherent_mean, [("W", 0.1, True, False)], FirstStepRefused),
    "tensor_engine.step_constants:_total.<locals>.merged": refusals(
        sc_module._total, [([Stat(1.0, loss_kernel=KERNEL), Stat(1.0)],)]),
    "tensor_engine.step_constants:_merged_along": refusals(
        lambda sizes: sc_module._merged_along([Stat(1.0, along=Along(0.0, np.eye(n))) for n in sizes], [0.5,
                                                                                                        0.5]), [((2,
                                                                                                                  3),)]),
}


CASES = (ASSUMPTIONS | SDE | BUFFERS | SYMBOLIC | RULES | SMALL | TORCH_OPTIM | TORCH_MODEL | DROPOUT | OFFSETS | LEAN
          | STEP)

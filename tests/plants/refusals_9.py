"""Planted faults of the seeded escape's, the latent laws', the routing rules', the pool, sinkhorn, feature-softmax,
contract and act primitives', the bounds', the depth law's, the solver certificates' and a few other refusals."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import math
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from scipy.special import stdtrit
from torch import nn

from tensor_engine import (ADAM, SGD, Coherence, Mono, bounds, calculus, depth_law, derive_for, desiderata, latent,
                           seeded, solve)
from tensor_engine.along import INDEPENDENT, Along
from tensor_engine.assumptions import Assumptions, DataLaw
from tensor_engine.calculus import (SHAMPOO2, Assignment, Chain, Grafted, Identity, ManifoldStep, Orthogonal,
                                    Sphere)
from tensor_engine.claims import solver_certificates as SC
from tensor_engine.claims.lipschitz import _growth
from tensor_engine.errors import (DerivationError, FirstStepRefused, FrontendError, LimitRefusal,
                                  UnsupportedMeasurementError)
from tensor_engine.exponents import ONE, Affine, Var
from tensor_engine.frontend import trace
from tensor_engine.graph import POSITION_INDEX, Graph
from tensor_engine.latent import Latent, conditional
from tensor_engine.lp import SearchCertificate
from tensor_engine.model_zoo.models import mlp, prenorm_mlp_stack
from tensor_engine.newton_schulz import spectrum_status
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import contract, of, softmax
from tensor_engine.primitives import pool as pool_module
from tensor_engine.primitives import sinkhorn as sinkhorn_module
from tensor_engine.primitives.act import Act, input_regime
from tensor_engine.primitives.base import (GatedStatistic, UndeclaredSums, UnsupportedFirstStepError,
                                           forward_accumulation)
from tensor_engine.primitives.contract import Contract
from tensor_engine.primitives.feature_softmax import FeatureSoftmax, joint_growth, sharpness_deviation
from tensor_engine.primitives.linear import Linear
from tensor_engine.primitives.pool import Pool, pool
from tensor_engine.primitives.route import moe_block
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.relative import Relative
from tensor_engine.rescaling import absorbed
from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
from tensor_engine.torch_ops import sinkhorn
from tensor_engine.torch_routing import AuxFreeBias, HashRouting, QuantileBalancing
from tensor_engine.tp.nulltest import particle_t
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Series
from tensor_engine.tp.tape import Node
from tensor_engine.update_norms import ADAMUON, Balanced
from tensor_engine.use_kernels import Uses
from tensor_engine.validate import at_measurement
from tests.first_step_mhc_cases import _predict
from tests.plants import Plant, calls, guards
from tests.step_constants_cases import SIGNAL_CASES, SKEWED_TARGETS, _attention_graph, predict
from tests.test_bounds_rank import POLAR_MOMENT, _one_use
from tests.test_claims_solver import _one_variable_lp
from tests.test_desiderata import A, _alt, _row
from tests import softmax_change_audit as audit
from tests.softmax_change_audit import SETTINGS, joint_router
from tests.test_feature_softmax import (OWN_STEP_REFUSALS, Refusal, _producer,
                                        coupled_logits, gated_scan, grouped_logits, mapped_stream, sparse_logits,
                                        stream_start)
from tests.test_first_step_pool import BASE as POOL_BASE, BATCH, SEQ, pool_graph
from tests.test_seeded import _copied_pair, _curved_pair, _linear_chain, _twice_used_pair
from tests.test_streammix import _positive_eps_stream
from tests.tp_models import dense_tanh_mlp
from tests.witnessed_rows import witnessed
from tools.solver_certificates import certificates, uniqueness


def _against(clean, *faults) -> tuple[Plant, ...]:
    """One plant per (fault, exception) pair, each against ``clean``."""
    return tuple(Plant(fault, clean, raises=raises) for fault, raises in faults)


# ---- the seeded escape ------------------------------------------------------------------------------------------
def _chain(frozen: bool = False, **attrs) -> Graph:
    """`_linear_chain`, W_2 frozen, its op's ``attrs`` updated (``embedding``: a lookup, linear in its table only)."""
    g = _linear_chain()
    if frozen:
        g.freeze("W_2")
    next(op for op in g.ops if op.param is not None and op.param.name == "W_2").attrs.update(attrs)
    return g


def _gained_ids() -> Graph:
    """A gain on position ids, which declares no column gradient (`tests.test_seeded`)."""
    g = Graph(seq=Mono.of(seq=1), uses=Mono.of(seq=1))
    d = g.dim("d", width=1)
    g.loss(g.linear(g.gain(g.input("ids", d, encoding=POSITION_INDEX), "G", (d,)), d, "W"))
    return g


def _dead_end() -> Graph:
    """W_1's output feeds only an activation nothing reads; W_2 reads another input."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.act(g.linear(g.input("x", d_in), n, "W_1"), "tanh", "unused")
    g.loss(g.linear(g.input("y", n), d_out, "W_2"))
    return g


def _normed() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.norm(g.linear(g.input("x", d_in), n, "W_1"), "ln"), d_out, "W_2"))
    return g


@functools.cache
def _chain_derived(optimizer=SGD, frozen: bool = False):
    return derive_for(_chain(frozen), optimizer)


RAW_SPHERE = Sphere(SGD, step=ManifoldStep.RAW)


def _blocks(optimizer=SGD, frozen: bool = False):
    return seeded.blocks(_chain_derived(optimizer, frozen), optimizer, "W_1", "W_2")


def _blocks_with(name: str, value):
    """`_blocks` with ``seeded.name`` returning or raising ``value``."""
    effect = {"side_effect": value} if isinstance(value, Exception) else {"return_value": value}
    with mock.patch.object(seeded, name, **effect):
        return _blocks()


def _escape(rule: str | None = None, value=True):
    """`escape_scaling` on the chain with W_1's rule's ``rule`` replaced by ``value``."""
    d = _chain_derived()
    rules = parameterize(d, SGD)
    if rule is not None:
        rules = dict(rules, W_1=dataclasses.replace(rules["W_1"], **{rule: value}))
    return seeded.escape_scaling(d, SGD, "W_1", "W_2", rules)


def _symmetric(refuse: bool):
    with mock.patch.object(seeded, "index_spaces", side_effect=LimitRefusal("axis links join different dims")) \
            if refuse else contextlib.nullcontext():
        return seeded.symmetric_pairs(derive_for(_copied_pair(), SGD))


def _scaling(coupling=Mono(), momentum=Mono(), decay=None):
    return seeded.EscapeScaling(coupling, Mono(), momentum, decay, gradient_regimes=())


def _unrefused(refused: bool):
    """`seeded._unrefused` of the chain's first weight's rule, its coefficients refused with ``refused``."""
    rule = parameterize(derive_for(_linear_chain(), SGD), SGD)["W_1"]
    return seeded._unrefused(dataclasses.replace(rule, refused=("not derived",)) if refused else rule, "W_1")


WIDE, NARROW = Mono.of(width=1), Mono.of(width=-1)


SEEDED = {
    "tensor_engine.seeded:_unrefused": guards(_unrefused, (False,), [(True,)], DerivationError),
    "tensor_engine.seeded:escape_steps": guards(seeded.escape_steps, (0.1, 0.01), [(0.0, 0.01), (0.1, 2.0)]),
    "tensor_engine.seeded:momentum_log_growth": guards(seeded.momentum_log_growth, (0.1, 0.9), [
        (0.1, 1.0), (0.1, 0.9, 1.0), (-0.1, 0.9)]),
    "tensor_engine.seeded:reordered_sum_seed": guards(seeded.reordered_sum_seed, (1e-3, 4, True), [(1e-3, 1, True)]),
    "tensor_engine.seeded:_use": _against(lambda: seeded._use(_linear_chain(), "W_1"),
                                          (lambda: seeded._use(_linear_chain(), "W_9"), ValueError),
                                        (lambda: seeded._use(_twice_used_pair(), "W_1"), DerivationError)),
    "tensor_engine.seeded:pair_path": guards(seeded.pair_path, (_linear_chain(), "W_1", "W_2"), [
        (_normed(), "W_1", "ln"), (_linear_chain(), "W_3", "W_1"), (_chain(embedding={}), "W_1", "W_2"),
        (_linear_chain(), "W_1", "W_3"), (_dead_end(), "W_1", "W_2")]),
    "tensor_engine.seeded:_mono": guards(seeded._mono, (Mono(), "x"), [(WIDE.max(Mono.of(batch=1)), "x")],
                                         raises=DerivationError),
    "tensor_engine.seeded:blocks": _against(
        _blocks, (lambda: _blocks(ADAM), DerivationError), (lambda: _blocks(SGD, True), DerivationError),
        (lambda: _blocks(RAW_SPHERE), DerivationError),
        *((lambda name=name: _blocks_with(name, DerivationError("probe")), DerivationError)
          for name in ("path_change", "state")),
        (lambda: _blocks_with("state", ({}, {}, {}, {})), DerivationError)),
    "tensor_engine.seeded:_dominated": guards(seeded._dominated, (Mono(), None), [(Mono(), WIDE)],
                                              raises=DerivationError),
    "tensor_engine.seeded:reductions": guards(seeded.reductions, (_linear_chain(), "W_2"), [
        (_chain(parameter_detached=True), "W_2"), (_chain(unread=True), "W_2"), (_chain(support_over="hidden"), "W_2"),
        (_gained_ids(), "G")], raises=DerivationError),
    "tensor_engine.seeded:path_reductions": guards(seeded.path_reductions, (_linear_chain(), "W_1", "W_2"),
                                                   [(_curved_pair("norm"), "W_1", "W_2")], raises=DerivationError),
    "tensor_engine.seeded:symmetric_pairs": Plant(lambda: _symmetric(True), lambda: _symmetric(False),
                                                  raises=DerivationError),
    "tensor_engine.seeded:EscapeScaling.__post_init__": guards(_scaling, (), [(WIDE,), (NARROW, Mono(), Mono())],
                                                               raises=DerivationError),
    "tensor_engine.seeded:EscapeScaling.steps": (
        *guards(_scaling().steps, (0.1, 0.01, {}), [(0.1, 0.01, {}, 1.0, 0.0, 0.1), (0.1, 0.01, {}, 1.0, 1.0)]),
        Plant(lambda: _scaling(momentum=NARROW).steps(0.1, 0.01, {"width": 0.5}),
              lambda: _scaling().steps(0.1, 0.01, {}), raises=ValueError)),
    "tensor_engine.seeded:escape_scaling": _against(_escape, (lambda: _escape("gradient_coupled_l2"), DerivationError),
                                                    (lambda: _escape("one_minus_beta1", NARROW), DerivationError)),
}


# ---- the latent -------------------------------------------------------------------------------------------------
FEW = {"REPLICAS": 2, "POINTS": 1, "MAX_POINTS": 1, "GROUP": 4}    # a few draw groups: a cheap quadrature


def _few(case: str = "written_whole", optimizer: str = "sgd", half_width: float = stdtrit(1, 0.975),
         fresh_wide: bool = False):
    """`_predict` on a few of the latent's draw groups (2 scramblings: an interval of t_1 standard errors, which a
    relative standard error up to 1 keeps within the default ``half_width``); ``fresh_wide``: the fresh reading
    infinitely wide."""
    quadrature, reads = latent._quadrature, []

    def widened(replicas):
        entries, laws, errors = quadrature(replicas)
        reads.append(replicas)
        return entries, laws, dict.fromkeys(errors, math.inf if len(reads) > 1 else 0.0)
    patched = {**FEW, "_quadrature": widened} if fresh_wide else FEW
    with mock.patch.multiple(latent, **patched, HALF_WIDTH=half_width):
        return _predict(case, optimizer)


@functools.cache
def _latent_calls(name: str, owner=latent, case: str = "two_sources_shared") -> list[tuple]:
    """Arguments of ``owner.name``'s calls in the first step of mHC ``case`` (two sources: refused at their values)."""
    def run():
        with contextlib.suppress(DerivationError):
            _few(case)
    return [args for args, _ in calls(owner, name, run)]


def _condition(stat=lambda s, size: s, xs=lambda xs: xs):
    """`Latent.condition`'s first call, its statistic (given its source's size) and inputs changed."""
    lat, iid, op, inputs, own, sc, origin = _latent_calls("condition", Latent)[0]
    return lat.condition(iid, op, xs(inputs), stat(own, sc.ctx.numel(op.output.dims)), sc, origin)


def _executed(g=None):
    """`Latent.executed`'s first call, its backward run on cotangent ``g`` (None: not run)."""
    lat, *args = _latent_calls("executed", Latent)[0]
    rule, out = lat.executed(*args)
    return out if g is None else rule.backward(g)


def _probe(fault: str | None = None):
    """`_probe` on the instances of `written_tanh`'s gated norm: a composition refusing its own statistic again
    ("again"), or a refused op with no source upstream ("sourceless")."""
    model, instances, _, refused = _latent_calls("conditioned", case="written_tanh")[0]
    if fault == "sourceless":
        refused = GatedStatistic("norm", instances[0][0], None)

    def compose(probe):
        if fault == "again":
            raise GatedStatistic("norm", refused.op, None)
    return latent._probe(instances, model.ctx, compose, refused)


def _sources(twice: bool):
    """`sources` upstream of `written_tanh`'s gated norm, with its source repeated upstream of a second instance."""
    model, instances, _, refused = _latent_calls("conditioned", case="written_tanh")[0]
    if twice:
        (source,) = latent.sources(instances, model.ctx, [refused.op]).sources
        gated = next(found for found in instances if found[0] is refused.op)
        instances = [*instances, instances[source], (refused.op, gated[1], (len(instances),))]
    return latent.sources(instances, model.ctx, [refused.op])


@functools.cache
def _quadrature_call() -> tuple:
    return _latent_calls("_quadrature", case="written_whole")[0]


def _quadrature(finite: bool):
    """`_quadrature` at its recorded replicas, the first draw's first use stepped by a user's transform whose first-step
    gain is not finite unless ``finite``."""
    (replicas,) = _quadrature_call()
    if not finite:
        at, draw = replicas[0][0]
        key = next(iter(draw.entries))
        entry = draw.entries[key]
        transform = entry.transform
        with mock.patch.object(calculus, "_TRANSFORMS", []):      # outside the engine's registry
            class Unbounded(type(transform)):
                def first_step(self, law, betas):
                    return dataclasses.replace(super().first_step(law, betas), gain=float("inf"))
        unbounded = Unbounded(**{f.name: getattr(transform, f.name) for f in dataclasses.fields(transform) if f.init})
        stepped = dataclasses.replace(draw, entries={**draw.entries,
                                                     key: dataclasses.replace(entry, transform=unbounded)})
        replicas = [[(at, stepped), *replicas[0][1:]], *replicas[1:]]
    with mock.patch.multiple(latent, **FEW):
        return latent._quadrature(replicas)


def _law(delta: Stat = Stat(1.0), rows: int = 4) -> GradientLaw:
    x = Stat(1.0)
    return GradientLaw(rows, dense_columns(rows, 8, x), 1.0, delta, 8, True, x)


_GROUP_OF_DRAWS = [Latent({0: 0}, 1, {}, np.zeros(1), np.zeros(1), shared={0: 0.5})] * latent.GROUP
_GROUP_WEIGHTS = conditional(_GROUP_OF_DRAWS)
SINKHORN_LIKE = SimpleNamespace(kind="sinkhorn", attrs={})
UNIT = np.eye(2)


def _partial(gains):
    """`latent._entries` over two draws: W's gain at each (None: W absent there), beside V's 1."""
    def entry(gain):
        return SimpleNamespace(law=None, step=lambda key, law, sc: SimpleNamespace(gain=gain))
    return latent._entries([SimpleNamespace(entries={**({} if g is None else {("W", 0): entry(g)}),
                                                     ("V", 0): entry(1.0)}, sc=None, refused={}) for g in gains])


@dataclasses.dataclass(frozen=True)
class _Drawn:
    law: object
    gain: float
    jacobian: float = 1.0

    def step(self, key, law, sc):
        return SimpleNamespace(gain=self.gain)


def _vanishing(gain):
    """`latent._entries` over two draws, W present in one only with ``gain`` beside V's 1 (real laws, so a gain at the
    composed moments' resolution is zeroed, not refused)."""
    def entry(value):
        return _Drawn(_law(), value)
    state = SimpleNamespace(state=lambda assumption: None)
    return latent._entries([SimpleNamespace(entries={("W", 0): entry(gain), ("V", 0): entry(1.0)}, sc=state, refused={}),
                            SimpleNamespace(entries={("V", 0): entry(1.0)}, sc=state, refused={})])


LATENT = {
    "tensor_engine.latent:Latent.admit": Plant(lambda: _few("written_tanh"),
                                               lambda: Latent.admit(*_latent_calls("admit", Latent)[0]),
                                               raises=UnsupportedFirstStepError),
    "tensor_engine.latent:Latent.condition": _against(
        _condition, (lambda: _condition(lambda s, size: dataclasses.replace(s, along=None)), UnsupportedFirstStepError),
        (lambda: _condition(xs=lambda xs: [dataclasses.replace(x, rho_across=2.0) for x in xs]),
         UnsupportedFirstStepError),
        (lambda: _condition(lambda s, size: dataclasses.replace(s, along=Along(0.0, -np.eye(size)))),
         UnsupportedFirstStepError)),
    "tensor_engine.latent:Latent.executed": Plant(lambda: _few("written_tanh_biased"), _executed,
                                                  raises=UnsupportedFirstStepError),
    "tensor_engine.latent:_fluctuating": Plant(lambda: _few("two_sources_shared"),
                                               lambda: latent._fluctuating(*_latent_calls("_fluctuating")[0]),
                                               raises=UnsupportedFirstStepError),
    "tensor_engine.latent:_project_cotangent": guards(latent._project_cotangent, (SINKHORN_LIKE, UNIT, UNIT, UNIT), [
        (SINKHORN_LIKE, UNIT, UNIT, np.full((2, 2), np.nan)), (SINKHORN_LIKE, UNIT, UNIT, np.diag([1.0, 0.0]))],
        raises=UnsupportedFirstStepError),
    "tensor_engine.latent:sources": Plant(lambda: _sources(True), lambda: _sources(False), raises=DerivationError),
    "tensor_engine.latent:_probe": guards(_probe, (), [("again",), ("sourceless",)], raises=DerivationError),
    "tensor_engine.latent:conditioned": guards(_few, (), [
        ("written_whole", "muon"), ("written_whole", "sgd", 0.0), ("written_whole", "sgd", stdtrit(1, 0.975), True)],
        raises=DerivationError),
    "tensor_engine.latent:_entries": guards(_partial, ((1.0, 1.0),), [((math.nan, None),), ((1.0, None),)],
                                            raises=DerivationError)
    + guards(_vanishing, (latent.PREDICTED_ZERO / 2,), [(2 * latent.PREDICTED_ZERO,)], raises=DerivationError),
    "tensor_engine.latent:_unconfined": guards(
        lambda *refused: latent._unconfined([SimpleNamespace(refused={}), SimpleNamespace(refused=dict(refused))]),
        (), [((("W", 0), FirstStepRefused("W")),)], raises=FirstStepRefused),
    "tensor_engine.latent:_quadrature": Plant(lambda: _quadrature(False), lambda: _quadrature(True),
                                              raises=DerivationError),
    "tensor_engine.latent:conditional": guards(latent.conditional, (_GROUP_OF_DRAWS,), [(_GROUP_OF_DRAWS[:-1],)],
                                               raises=ValueError),
    "tensor_engine.latent:mixed_law": guards(latent.mixed_law, ([_law()] * latent.GROUP, _GROUP_WEIGHTS),
                                             [([_law()], _GROUP_WEIGHTS)], raises=DerivationError),
    "tensor_engine.latent:_blend": guards(latent._blend, ([1.0, 2.0], np.array([0.5, 0.5])), [
        ([None, 2.0], np.array([0.5, 0.5]))], raises=DerivationError),
    "tensor_engine.latent:_rows": guards(latent._rows, (_law(),), [
        (_law(Stat(1.0, along=Along(None, np.eye(4)))),), (_law(Stat(1.0, along=Along(0.0, np.eye(3)))),),
        (_law(Stat(1.0, along=Along(0.0, -np.eye(4)))),)], raises=DerivationError),
}


# ---- the pool ---------------------------------------------------------------------------------------------------
def _pooled(graph=None, optimizer=ADAM, seq: int = SEQ, data=None):
    return predict(pool_graph() if graph is None else graph, optimizer, POOL_BASE, {}, BATCH, seq, data=data)


@functools.cache
def _pool_call() -> tuple:
    return calls(Pool, "first_step", _pooled)[0][0]


def _pool_step(values=lambda v: v, logits=lambda z: z, g=None):
    """`Pool.first_step` at its recorded call, its inputs changed, its backward run on ``g`` (None: not run)."""
    primitive, op, (v, z), y, sc = _pool_call()
    rule = primitive.first_step(op, (values(v), logits(z)), y, sc)
    return rule if g is None else rule.backward(g(v))


def _unequal_rows():
    """The shared-input pool read out at every other position: unequal per-row output gradient variances."""
    graph = pool_graph(shared=True, zero_logits=True)
    logits = graph.loss_inputs.pop()
    graph.loss(graph.slice(logits, logits.dims, "strided", position_index=(1, slice(0, None, 2))),
               graph.objectives.pop(logits))
    return graph


class _Pooled(nn.Module):
    """Values and logits of x pooled over blocks of two with a bias: a bias of shape (1, width) ("shape"), a buffer
    ("buffer"), the pool over the channels ("axes"), fixed logits of ones ("ones") or fixed values ("values")."""

    def __init__(self, width: int, fault: str | None = None):
        super().__init__()
        self.fault = fault
        self.v, self.z = nn.Linear(3, width), nn.Linear(3, width)
        self.bias = nn.Parameter(torch.zeros(1 if fault == "shape" else 2, width))
        self.register_buffer("fixed", torch.zeros(2, width))

    def forward(self, x):
        v, z = self.v(x), self.z(x)
        if self.fault == "axes":
            return pool(v.transpose(1, 2), z.transpose(1, 2), 2)
        if self.fault == "ones":
            return pool(v, torch.ones_like(v), 2)
        if self.fault == "values":
            return pool(torch.ones_like(v), z, 2)
        return pool(v, z, 2, self.fixed if self.fault == "buffer" else self.bias)


def _trace_pooled(fault: str | None = None):
    return trace(lambda width: _Pooled(width, fault), lambda m: (torch.randn(2, 6, 3),), (4, 8), {"x": "BTF"},
                 check=False)


def _pool_builder(overlap: bool, out: bool):
    """A pool of x over (d2,), with or without ``overlap``, its output dims (d,) if ``out``."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", g.dim("d2", width=1), encoding="dense")
    return g.pool(x, x, g.dim("block"), "p", overlap=overlap, out=(d,) if out else None)


POOL = {
    "tensor_engine.primitives.pool:Pool.pool": guards(_pool_builder, (True, True), [(True, False), (False, True)]),
    "tensor_engine.primitives.pool:Pool.trace": guards(
        _trace_pooled, (), [("axes",), ("buffer",), ("shape",), ("ones",), ("values",)], raises=FrontendError),
    "tensor_engine.primitives.pool:Pool.first_step": _against(
        _pool_step, (lambda: _pooled(pool_graph(bias=True, random_bias=True)), UnsupportedFirstStepError),
        (lambda: _pooled(seq=2), UnsupportedFirstStepError),
        (lambda: _pool_step(logits=lambda z: dataclasses.replace(z, uses=Uses(np.diag(np.arange(1.0, SEQ + 1)),
                                                                                  0.0))), UnsupportedFirstStepError),
        (lambda: _pool_step(values=lambda v: dataclasses.replace(v, uses=Uses(np.zeros((SEQ, SEQ)), 0.0))),
         UnsupportedFirstStepError)),
    "tensor_engine.primitives.pool:Pool.first_step.<locals>.carried": Plant(
        lambda: _pool_step(g=lambda v: dataclasses.replace(v, loss_kernel=None)), _pooled,
        raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.pool:Pool.first_step.<locals>.backward": _against(
        lambda: _pooled(pool_graph(shared=True), SGD),
        (lambda: _refused_backward(Pool, lambda: _pooled(pool_graph(shared=True, zero_logits=True), SGD,
                                                         data=DataLaw(targets=(0.5,) + (0.5 / 7,) * 7))),
         UnsupportedFirstStepError),
        (lambda: _refused_backward(Pool, lambda: _pooled(_unequal_rows(), SGD)), UnsupportedFirstStepError)),
    "tensor_engine.primitives.pool:_slot_kurtoses": guards(
        pool_module._slot_kurtoses, (softmax.row_law([[True, True]], 1.0, 2), np.ones(2), 3.0),
        [(softmax.row_law([[True, True]], 1.0, 2, constant=[False, True]), np.ones(2), 3.0)]),
}


# ---- sinkhorn ---------------------------------------------------------------------------------------------------
def _sinkhorn_graph(n: int = 2, extra: bool = False, cols: int | None = None) -> Graph:
    """x -> W -> an n x n (n x ``cols``) Sinkhorn projection (over (k, n, n) logits with ``extra``) -> head."""
    g = Graph()
    rows = g.dim("n", base_size=n)
    columns = rows if cols is None else g.dim("c", base_size=cols)
    logits = g.linear(g.input("x", g.dim("d", width=1), encoding="dense"),
                      (g.dim("k", base_size=2), rows, columns) if extra else (rows, columns), "W")
    g.loss(g.linear(g.sinkhorn(logits, rows, columns, "s"), g.dim("classes"), "head"), CROSS_ENTROPY)
    return g


def _sinkhorn_steps(n: int = 2, extra: bool = False, cols: int | None = None):
    return predict(_sinkhorn_graph(n, extra, cols), ADAM, {"d": 16, "n": n, "c": cols or n, "k": 2, "classes": 4}, {},
                   2, 4)


@functools.cache
def _sinkhorn_call() -> tuple:
    return calls(Sinkhorn, "first_step", _sinkhorn_steps)[0][0]


def _sinkhorn_step(logits=lambda z: z, g=None):
    """`Sinkhorn.first_step` at its recorded call, its logits changed, its backward run on ``g`` (None: not run)."""
    primitive, op, (z,), y, sc = _sinkhorn_call()
    rule = primitive.first_step(op, (logits(z),), y, sc)
    return rule if g is None else rule.backward(g)


def _sinkhorn_builder(rows: str = "n", cols: str = "n", iters: int = 20, eps: float = 1e-6, last: str = "n"):
    """A Sinkhorn projection over (``rows``, ``cols``) of logits (n, ``last``); m grows with the width, n does not."""
    g = Graph()
    dims = {"n": g.dim("n", base_size=2), "m": g.dim("m", width=1)}
    logits = g.input("logits", (dims["n"], dims[last]), encoding="dense")
    return g.sinkhorn(logits, dims[rows], dims[cols], "s", iters=iters, eps=eps)


def _mixing_scales(conflicting: bool):
    """`Sinkhorn.numeric_scales` of a positive-eps mixing read by one hyper-residual, or by two of different depths."""
    g, stream, mixing, write, branch = _positive_eps_stream()
    out = g.hyper_residual(stream, mixing, write, branch, "first")
    if conflicting:
        other = g.stream(g.input("other", stream.dims, encoding="dense"), "other_stream", depth=Mono.of(other_depth=1))
        out = g.add(out, g.hyper_residual(other, mixing, write, branch, "second"), "out")
    g.loss(out)
    return Sinkhorn().numeric_scales(mixing.producer, g)


def _copy_defect(stated: bool):
    """`_copy_defect` at a declared defect decay, the column-sum sensitivity's fact present or not."""
    claim = sinkhorn_module.SINKHORN_COLUMN_SENSITIVITY
    facts = claim.facts if stated else {k: v for k, v in claim.facts.items() if k != "column_sum_sensitivity"}
    with mock.patch.object(sinkhorn_module, "SINKHORN_COLUMN_SENSITIVITY", dataclasses.replace(claim, facts=facts)):
        return sinkhorn_module._copy_defect(_positive_eps_stream()[2].producer, Mono.of(depth=-1))


class _Projected(nn.Module):
    """x -> a fixed linear to four features -> Sinkhorn over them as 2 x 2 (``square``) or over (positions,
    features)."""

    def __init__(self, width: int, square: bool = True):
        super().__init__()
        self.square = square
        self.w = nn.Linear(3, 4)

    def forward(self, x):
        h = self.w(x)
        return sinkhorn(h.view(h.size(0), h.size(1), 2, 2) if self.square else h)


def _trace_projected(square: bool):
    return trace(lambda width: _Projected(width, square), lambda m: (torch.randn(2, 6, 3),), (4, 8), {"x": "BTF"},
                 check=False)


SINKHORN = {
    "tensor_engine.primitives.sinkhorn:_copy_defect": guards(_copy_defect, (True,), [(False,)], raises=DerivationError),
    "tensor_engine.primitives.sinkhorn:Sinkhorn.sinkhorn": guards(_sinkhorn_builder, (), [
        ("m",), ("n", "m", 20, 1e-6, "m"), ("n", "n", 0), ("n", "n", 20, -1.0)]),
    "tensor_engine.primitives.sinkhorn:Sinkhorn.numeric_scales": guards(_mixing_scales, (False,), [(True,)],
                                                                        raises=DerivationError),
    "tensor_engine.primitives.sinkhorn:Sinkhorn.first_step": _against(
        _sinkhorn_step, (lambda: _sinkhorn_steps(extra=True), UnsupportedFirstStepError),
        (lambda: _sinkhorn_step(lambda z: dataclasses.replace(z, along=None)), UnsupportedFirstStepError),
        (lambda: _sinkhorn_steps(8), UnsupportedFirstStepError),
        (lambda: _sinkhorn_steps(4, cols=1), UnsupportedFirstStepError)),
    "tensor_engine.primitives.sinkhorn:Sinkhorn.first_step.<locals>.backward": tuple(
        Plant(lambda g=g: _sinkhorn_step(g=g), _sinkhorn_steps, raises=UnsupportedFirstStepError)
        for g in (Stat(1.0, along=None), Stat(0.0, along=INDEPENDENT))),
    "tensor_engine.primitives.sinkhorn:Sinkhorn.trace": guards(_trace_projected, (True,), [(False,)],
                                                               raises=FrontendError),
}


# ---- the rank-one bounds ----------------------------------------------------------------------------------------
def _tangent_linear():
    """`dense_tanh_mlp`'s W_h1 alone trained by a tangent step on the linear branch of Orthogonal."""
    graph = _one_use(dense_tanh_mlp())
    graph.freeze(*(name for name in graph.params if name != "W_h1"))
    return graph, Sphere(Chain(Orthogonal(branch="linear")), step="tangent")


def _sign_growing():
    """`Balanced` on a measured MLP whose W_in declares positions growing with the width."""
    graph = at_measurement(mlp(2), {"in": 32, "hidden": 32, "out": 32}, {}, batch=1, seq=1)
    for op in graph.ops:
        if op.param is not None and op.param.name == "W_in":
            op.attrs["positions"] = Mono.of(width=1)
    return graph, Chain(Balanced(rank="auto"))


def _unproved_layout():
    graph = _one_use(mlp(biases=False))
    next(op for op in graph.ops if op.param is not None and op.param.name == "W_h1").attrs["unproved_layout"] = True
    return graph, ADAMUON


OPPOSITE = Assignment([(lambda p, g: p.name == "W_h1", SHAMPOO2, None), (lambda p, g: True, ADAMUON, None)], "mixed")
DAMPED = Chain(Grafted(POLAR_MOMENT, Identity(memory_class="fixed")))
LIFT_FAULTS = {     # (graph, optimizer, init) whose rank-one lift is refused
    "zero init": (lambda: (_one_use(mlp(biases=False)), Chain(Relative(ADAMUON.transform))), {"W_out": "zero"}),
    "growing sign positions": (_sign_growing, None),
    "tangent": (_tangent_linear, None),
    "damped": (lambda: (_one_use(mlp(biases=False)), DAMPED), None),
    "coupled": (lambda: (_one_use(mlp(biases=False)), Chain(Grafted(Identity(), Orthogonal(
        memory_class="slow", orthogonaliser="exact_polar")), gradient_coupled_l2=True)), None),
    "damped, uses unknown": (lambda: (mlp(biases=False), DAMPED), None),
    "uses unknown": (lambda: (mlp(biases=False), ADAMUON), None),
    "unproved layout": (_unproved_layout, None),
}


@functools.cache
def _lift_derived(case: str | None):
    """(derivation, optimizer) of a `LIFT_FAULTS` case (None: AdaMuon's lifted one-use MLP)."""
    build, init = LIFT_FAULTS[case] if case else (lambda: (_one_use(mlp(biases=False)), ADAMUON), None)
    graph, optimizer = build()
    return derive_for(graph, optimizer, init=init, init_independent_of=("depth",)), optimizer


def _lifts(case: str | None = None):
    d, optimizer = _lift_derived(case)
    return bounds.rank_one_lifts(d, "width", optimizer)


def _bounds(optimizer=ADAMUON):
    d = derive_for(_one_use(mlp(depth=3, biases=False)), optimizer)
    return bounds._rank_one_lift(d, "width", optimizer)


def _lift_plants(*cases: str) -> tuple[Plant, ...]:
    return tuple(Plant(lambda case=case: _lifts(case), _lifts, raises=UnsupportedMeasurementError) for case in cases)


UP, DOWN = bounds.Bound(bounds.UPPER, "up"), bounds.Bound(bounds.LOWER, "down")
LIFT = bounds.Bound(bounds.UPPER, "lifted", lift=Fraction(1))
FLOORS = [bounds.Bound(bounds.UPPER, "floored", floor=floor) for floor in (WIDE, Mono())]
BOUNDS = {
    "tensor_engine.bounds:_merged": guards(bounds._merged, ("k", UP, UP),
                                           [("k", UP, DOWN), ("k", *FLOORS), ("k", LIFT, LIFT), ("k", LIFT, DOWN)],
                                           raises=DerivationError),
    "tensor_engine.bounds:rank_one_lifts": _lift_plants("damped, uses unknown", "uses unknown", "unproved layout"),
    "tensor_engine.bounds:_lift": _lift_plants("tangent", "damped", "coupled"),
    "tensor_engine.bounds:_lift.<locals>.gain": _lift_plants("zero init", "growing sign positions"),
    "tensor_engine.bounds:_rank_one_lift": Plant(lambda: _bounds(OPPOSITE), _bounds,
                                                 raises=UnsupportedMeasurementError),
}


# ---- the depth law ----------------------------------------------------------------------------------------------
@functools.cache
def _stack_derived(coherence: Coherence = Coherence.ALIGNED):
    return derive_for(prenorm_mlp_stack(), ADAM, Assumptions(depth_coherence=coherence))


def _depth_factors(*depths: int, coherence: Coherence = Coherence.ALIGNED, solution=None):
    """`depth_factors` of the pre-norm stack from ``depths`` (default 4 to 32), the ends' exponents changed by
    ``solution(how, exponents)``."""
    real = depth_law._solution

    def solved(d, optimizer, gauge, how):
        found, exponents = real(d, optimizer, gauge, how)
        return found, exponents if solution is None else solution(how, exponents)
    with mock.patch.object(depth_law, "_solution", solved):
        return depth_law.depth_factors(_stack_derived(coherence), ADAM, *(depths or (4, 32)))


def _split_law(branch_scale=None):
    """`depth_factors` of the pre-norm stack (4 to 32) with branch multiplier ``branch_scale`` (None: derived)."""
    return depth_law.depth_factors(derive_for(prenorm_mlp_stack(branch_scale), ADAM), ADAM, 4, 32)


def _split(law) -> bool:
    """Some lr refused for a split share while that parameter's init keeps its factor."""
    return any(f == "lr" and why.startswith(depth_law.SPLIT_SHARE) and (name, "init_std") in law.factors
               for (name, f), why in law.undetermined.items())


def _dropped(how, exponents):
    """The independent end without its first coefficient: present at some ends only."""
    return {k: e for k, e in exponents.items() if how != Coherence.INDEPENDENT or k != min(exponents)}


def _kinked(how, exponents):
    """The exponents moved at an interior end only: not affine in the blocks' change sum."""
    interior = how not in (Coherence.ALIGNED, Coherence.INDEPENDENT)
    return {k: e + 1 if interior else e for k, e in exponents.items()}


def _stream_depth(depth: Mono):
    g = Graph()
    d = g.dim("d", width=1)
    g.loss(g.stream(g.input("x", d, encoding="dense"), "stream", depth=depth))
    return depth_law._depth_units(g)


DEPTH_LAW = {
    "tensor_engine.depth_law:RunCoherence.__post_init__": guards(depth_law.RunCoherence, (Fraction(1, 2), 0), [
        (0.5, 0), (Fraction(3, 2), 0)]),
    "tensor_engine.depth_law:_depth_units": guards(_stream_depth, (Mono.of(depth=1),), [(Mono.of(depth=2),)],
                                                   raises=DerivationError),
    "tensor_engine.depth_law:depth_factors": _against(
        _depth_factors, (lambda: _depth_factors(coherence=Coherence.INDEPENDENT), ValueError),
        (lambda: _depth_factors(0, 32), ValueError), (lambda: _depth_factors(solution=_dropped), DerivationError),
        (lambda: _depth_factors(solution=_kinked), DerivationError)) + (
        Plant(lambda: _split_law(Mono.of(depth="-1/2")), _split_law, fired=_split,
              silent=lambda law: not law.undetermined),),
    "tensor_engine.model_zoo.models:prenorm_mlp_stack": guards(prenorm_mlp_stack, (), [
        (None, False, False, "postnorm"), (None, True, False, "normalized")]),
}


# ---- the feature softmax ----------------------------------------------------------------------------------------
def _feature_softmax(over: str = "b", layout: str = "ab", joint: bool = False):
    """A softmax over ``over`` of x (dims a, b; executed in ``layout`` order), or (``joint``) of logits over members
    growing with their source's width."""
    g = Graph()
    dims = {"a": g.dim("a"), "b": g.dim("b")}
    x = g.input("x", (dims["a"], dims["b"]), encoding="dense")
    x.layout = ("batch", Mono(), *(dims[name] for name in layout))
    if joint:
        dims[over] = g.dim("members", width=1)
        x = g.linear(g.input("y", g.dim("source", width=1), encoding="dense"), dims[over], "W")
    return g.feature_softmax(x, dims[over], "p")


def _input_softmax(ratios):
    """`sharpness_deviation` of a softmax over members growing with the experts, its logits a graph input."""
    g = Graph()
    m = g.dim("members", experts=1)
    g.loss(g.linear(g.feature_softmax(g.input("x", m, encoding="dense"), m, "p"), g.dim("vocab"), "out"), CROSS_ENTROPY)
    return sharpness_deviation(g, ADAM, "p", "experts", base={"members": 2, "vocab": 16}, ratios=ratios, batch=2, seq=4)


CLEAN_OWN_STEP = Refusal(joint_router, "", base=SETTINGS["base"])


def _model_refusal(case: Refusal) -> str | None:
    """The audit's `_refusal` of ``case``'s softmax."""
    d, models = audit._built(case.graph(), case.optimizer, case.axis, base=case.base, ratios=case.ratios, batch=2,
                             seq=16)
    return audit._refusal(d, case.optimizer, d.graph.tensors[case.softmax].producer, models, case.axis)


def _joint_growth(grows: bool):
    """`joint_growth` of logits read from a source whose fan-in grows with the members (``grows``) or stays fixed."""
    g = Graph()
    members, source = g.dim("members", width=1), g.dim("source", **({"width": 1} if grows else {}))
    return joint_growth(g.linear(g.input("x", source, encoding="dense"), members, "W"), members)


def _stacked_routers(fixed_top: bool = True):
    """Two softmax-routed MoE blocks: the second router reads the first block's route, whose k is fixed (clean) or grows
    with the members (``fixed_top`` False: a sum growing with the second softmax)."""
    return moe_block("softmax", layers=2, fixed_top=fixed_top)


def _group_graph(layout: bool = True, axis: int = 1):
    g = Graph()
    x = g.input("x", g.dim("feature"), encoding="dense")
    x.layout = ("batch", Mono(), x.dims[0]) if layout else None
    g.loss(g.group_softmax(x, axis, (0, 0, 1), "p"))
    return g


@functools.cache
def _group_limit_model():
    g = _group_graph()
    d = derive_for(g, SGD)
    return g, LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 2}, virtual=2, sample=8)


def _group_limit(masked: int):
    """The group softmax's limit on zero logits whose first ``masked`` entries are masked (2: its first group empty)."""
    g, model = _group_limit_model()
    values = torch.zeros(1, 3, 2, dtype=torch.float64)
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[:, :masked] = True
    op = g.loss_inputs[0].producer
    return FeatureSoftmax().limit(op, model, [Node(Series.of(values), model.act_axes(g.tensors["x"]), values.shape,
                                                   "x", mask)], 0, "p")


def _run_scan(dtype, entries: int):
    """The certified erasing scan (unit keys, bounded decay and write strength) run in ``dtype`` on keys of ``entries``
    entries: refused where its L2 norm's rounding bound fails (float16 at 128 entries: 128 u > 1/16)."""
    op = _producer(gated_scan("bounded_decay", True, True, "sigmoid"), "o")
    gen = torch.Generator().manual_seed(0)
    shapes = {"q": (entries,), "k": (entries,), "v": (2,), "decay": (entries,), "beta": ()}
    xs = [torch.rand((1, 4, 1, *shapes[slot]), generator=gen, dtype=torch.float64) for slot in op.attrs["slots"]]
    xs = [x / x.norm(dim=-1, keepdim=True) if slot == "k" else x for slot, x in zip(op.attrs["slots"], xs)]
    return of(op).run(op, [x.to(dtype) for x in xs], None, SimpleNamespace(dtype=dtype))


FEATURE_SOFTMAX = {
    "tensor_engine.primitives.delta_rule:DeltaRule.run": Plant(lambda: _run_scan(torch.float16, 128),
                                                               lambda: _run_scan(torch.float32, 128),
                                                               raises=DerivationError),
    "tensor_engine.primitives.feature_softmax:FeatureSoftmax.feature_softmax": _against(
        _feature_softmax, (lambda: _feature_softmax("a"), ValueError), (lambda: _feature_softmax(layout="ba"),
                                                                        DerivationError),
        (lambda: _feature_softmax(joint=True), DerivationError)) + (
        Plant(lambda: _stacked_routers(fixed_top=False), _stacked_routers, raises=DerivationError),
        Plant(lambda: mapped_stream("depth"), lambda: mapped_stream("experts"), raises=DerivationError),
        Plant(lambda: stream_start("depth"), lambda: stream_start("experts"), raises=DerivationError),
        Plant(lambda: gated_scan("sigmoid"), lambda: gated_scan("bounded_decay"), raises=DerivationError),
        Plant(lambda: gated_scan("sigmoid", True, True, "sigmoid"), lambda: gated_scan("bounded_decay", True, True,
                                                                                         "sigmoid"),
              raises=DerivationError),
        Plant(lambda: gated_scan("bounded_decay", True, True, "relu6"), lambda: gated_scan("bounded_decay", True,
                                                                                           True, "sigmoid"),
              raises=DerivationError),
        *(Plant(lambda s=s: gated_scan("bounded_decay", True, True, "sigmoid", s),
                lambda: gated_scan("bounded_decay", True, True, "sigmoid"), raises=DerivationError)
          for s in ("k", "beta")),
        Plant(lambda: coupled_logits(True), lambda: coupled_logits(False), raises=DerivationError),
        Plant(lambda: gated_scan("bounded_decay", True), lambda: gated_scan("bounded_decay", True, True),
              raises=DerivationError),
        Plant(lambda: grouped_logits(True), lambda: grouped_logits(False), raises=DerivationError),
        Plant(lambda: sparse_logits(True), lambda: sparse_logits(False), raises=DerivationError)),
    "tensor_engine.primitives.feature_softmax:joint_growth": Plant(lambda: _joint_growth(True),
                                                                   lambda: _joint_growth(False)),
    # 2 members at ratio 1.25 round to 2: a slope would read the rounding as sharpness
    "tensor_engine.primitives.feature_softmax:sharpness_deviation": Plant(lambda: _input_softmax((1, 1.25, 2)),
                                                                          lambda: _input_softmax((1, 2, 4)),
                                                                          raises=DerivationError),
    # each premise of the own-step change model broken alone
    "tests.softmax_change_audit:_refusal": tuple(
        Plant(lambda case=case: _model_refusal(case), lambda: _model_refusal(CLEAN_OWN_STEP))
        for case in OWN_STEP_REFUSALS.values()),
    # a softmax declares its denominator once and no other forward sum
    "tensor_engine.primitives.base:forward_accumulation": Plant(
        lambda: forward_accumulation(_feature_softmax().producer, "forward", ONE),
        lambda: forward_accumulation(_feature_softmax().producer, "denominator", ONE), raises=UndeclaredSums),
    "tensor_engine.primitives.feature_softmax:FeatureSoftmax.group_softmax": guards(_group_graph, (), [(False,),
                                                                                                       (True, 2)]),
    "tensor_engine.primitives.feature_softmax:FeatureSoftmax.predict": Plant(
        lambda: FeatureSoftmax().predict(_group_graph().loss_inputs[0].producer, None, None),
        lambda: FeatureSoftmax().predict(_feature_softmax().producer, [(1.0, 0.0)],
                                         SimpleNamespace(size=lambda dim: 4)),
        raises=DerivationError),
    "tensor_engine.primitives.feature_softmax:FeatureSoftmax.limit": Plant(
        lambda: _group_limit(2), lambda: _group_limit(1), raises=LimitRefusal),
}


def _refused_backward(cls, run):
    """Replays the first of ``cls``'s rules' backwards that ``run`` refused (confined there, `StepConstants.refused`)."""
    found, real = [], cls.first_step

    def recorded(primitive, *args):
        rule = real(primitive, *args)

        def backward(g):
            try:
                return rule.backward(g)
            except FirstStepRefused:
                found.append(((primitive, *args), g))
                raise
        return dataclasses.replace(rule, backward=backward)
    with mock.patch.object(cls, "first_step", recorded):
        run()
    (primitive, *args), g = found[0]
    return primitive.first_step(*args).backward(g)


# ---- contract ---------------------------------------------------------------------------------------------------
def _scores(data=None):
    """The first step of an attention whose zero queries read keys and values of one input (`_attention_graph`)."""
    _, base, seq = SIGNAL_CASES["T4"]
    return predict(_attention_graph(zero_query=True), ADAM, {**base, "vocab": 4}, {}, 4, seq, data=data)


@functools.cache
def _scores_backward() -> tuple:
    """`Contract.first_step`'s arguments at the scores and the cotangent its backward first reads."""
    found, real = [], Contract.first_step

    def recorded(primitive, *args):
        rule = real(primitive, *args)

        def backward(g):
            found.append(((primitive, *args), g))
            return rule.backward(g)
        return dataclasses.replace(rule, backward=backward)
    with mock.patch.object(Contract, "first_step", recorded):
        _scores()
    return found[0]


def _scores_step(rows=lambda rows: rows, uses=None):
    """The scores' backward at its recorded cotangent, its score rows changed, its use covariance ``uses``."""
    (primitive, *args), g = _scores_backward()
    g = dataclasses.replace(g, score_rows=rows(g.score_rows), **({} if uses is None else {"uses": uses}))
    return primitive.first_step(*args).backward(g)


SCORES_OP = SimpleNamespace(kind="contract", attrs={})
CONTRACT = {
    "tensor_engine.primitives.contract:Contract.first_step.<locals>.backward": _against(
        _scores_step, (lambda: _scores_step(lambda rows: dataclasses.replace(rows, law=dataclasses.replace(
            rows.law, visible=rows.visible[:1]))), ValueError),
        (lambda: _scores_step(lambda rows: dataclasses.replace(rows, classes=SimpleNamespace())),
         UnsupportedFirstStepError), (lambda: _refused_backward(Contract, lambda: _scores(SKEWED_TARGETS)),
                                     UnsupportedFirstStepError)),
    "tensor_engine.primitives.contract:Contract.first_step.<locals>.through_rows": Plant(
        lambda: _scores_step(uses=Uses(np.zeros((SIGNAL_CASES["T4"][2],) * 2), 0.0)), _scores_step,
        raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.contract:_require_independent_rows": guards(
        contract._require_independent_rows, (SCORES_OP, None, 4, 4),
        [(SCORES_OP, SimpleNamespace(one_law=False), 4, 4), (SCORES_OP, None, 4, 5)], raises=UnsupportedFirstStepError),
}


# ---- the desiderata's case split --------------------------------------------------------------------------------
AT_MOST_ZERO = _row({A: 1}, 0)
EITHER = witnessed("non_lazy", (_alt({A: 1}, 1), _alt({A: 1}, 2)), "either bound")
NEITHER = witnessed("non_lazy", (_alt({A: -1}, -1), _alt({A: -1}, -2)), "a lower bound above zero")


def _enforce(rows=(AT_MOST_ZERO,), choices=(EITHER,), certify: bool = False, cases: int | None = None,
             completion=None):
    """`desiderata.enforce` on ``rows`` in `A` and ``choices`` (certifying each completion, its case budget ``cases``,
    the completion replaced by ``completion``)."""
    token = solve._solve_certificates.set([] if certify else None)
    try:
        with mock.patch.object(desiderata, "MAX_CASES", cases) if cases is not None else contextlib.nullcontext(), \
                mock.patch.object(desiderata.SearchRows, "complete", return_value=completion) \
                if completion else contextlib.nullcontext():
            return desiderata.enforce(list(rows), [A], [A], "width", {}, choices)
    finally:
        solve._solve_certificates.reset(token)


SPLIT = {
    "tensor_engine.desiderata:enforce.<locals>.split": _against(
        lambda: _enforce(certify=True), (lambda: _enforce(cases=0), solve.CaseSplitLimitError),
        (lambda: _enforce(certify=True, completion=[Fraction(999)]), solve.CertificateValidationError),
        (lambda: _enforce((AT_MOST_ZERO, _row({A: -1}, -1))), solve.Infeasible),
        (lambda: _enforce((_row({A: -1}, 0),), ()), solve.Unbounded),
        (lambda: _enforce((AT_MOST_ZERO, _row({A: -1}, 0)), (NEITHER,)), solve.Infeasible)),
}


# ---- constants moved into multipliers ---------------------------------------------------------------------------
def _read_activation(reader: str) -> Graph:
    """x -> W -> tanh "a", read by ``reader`` ("add" with another map, "norm", "linear", or the loss itself)."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.act(g.linear(x, d, "W"), "tanh", "a")
    if reader == "loss":
        g.loss(h)
        return g
    out = {"add": lambda: g.add(h, g.linear(x, d, "V"), "z"), "norm": lambda: g.norm(h, "n"),
           "linear": lambda: g.linear(h, d, "U")}[reader]()
    g.loss(g.linear(out, g.dim("o"), "O"))
    return g


def _absorbed(graph: Graph, name: str = "a"):
    """`absorbed` of a constant 2 on op ``name``'s output."""
    return absorbed(graph, {(next(op for op in graph.ops if op.output.name == name), 0): 2.0})


def _root_read(root: bool):
    """`_absorbed` on the linear reader, its rule homogeneous of degree 1/2 in its input if ``root`` (c^(1/2) of a
    rational constant is not one)."""
    real = Linear.rescaling

    def rule(self, op):
        rescaling = real(self, op)
        return dataclasses.replace(rescaling, degrees={**rescaling.degrees, 0: Fraction(1, 2)}) if root else rescaling
    with mock.patch.object(Linear, "rescaling", rule):
        return _absorbed(_read_activation("linear"))


RESCALING = {
    "tensor_engine.rescaling:absorbed": (
        *guards(_absorbed, (_read_activation("linear"),), [
            (prenorm_mlp_stack(), "res"), (_read_activation("add"),), (_read_activation("norm"),)],
                raises=DerivationError),
        *guards(_root_read, (False,), [(True,)], raises=DerivationError)),
    "tensor_engine.rescaling:absorbed.<locals>.place": guards(_absorbed, (_read_activation("linear"),), [
        (_read_activation("loss"),)], raises=DerivationError),
    "tensor_engine.newton_schulz:spectrum_status": guards(spectrum_status, ([1.0],), [
        ([],), ([0.5],), ([1.0], [-1.0]), ([0.0], [1.0])]),
}


# ---- activations and small guards -------------------------------------------------------------------------------
def _exp(fn: str = "exp", stacked: bool = False, rewired: bool = False):
    """``fn`` of tanh(W x) (of W2 W1 x, unbounded, if ``stacked``); ``rewired``: the premises its op states once
    rewired onto W2 W1 x after the build."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    unbounded = g.linear(g.linear(x, d, "W1"), d, "W2")
    out = g.act(unbounded if stacked else g.act(g.linear(x, d, "W"), "tanh", "t"), fn, "e")
    if not rewired:
        return out
    return Act().own_stated(dataclasses.replace(out.producer, inputs=(unbounded,)))


SMALL = {
    "tensor_engine.primitives.act:Act.act": _against(_exp, (lambda: _exp("nonesuch"), ValueError),
                                                     (lambda: _exp(stacked=True), DerivationError)),
    "tensor_engine.primitives.act:input_regime": Plant(
        lambda: input_regime("tanh", _exp("tanh").producer.inputs[0]),
        lambda: input_regime("tanh", _exp("tanh", stacked=True).producer.inputs[0])),
    "tensor_engine.primitives.act:Act.own_stated": Plant(lambda: _exp(rewired=True),
                                                         lambda: Act().own_stated(_exp().producer),
                                                         raises=DerivationError),
    "tensor_engine.claims.lipschitz:_growth": guards(_growth, ("exp", (-1,)), [("exp", (0,))]),
    "tensor_engine.tp.nulltest:particle_t": guards(particle_t, ([1.0, 2.0], [1.0, 2.0], 2.0), [([1.0], [1.0, 2.0],
                                                                                               2.0)]),
}


# ---- the solver certificates ------------------------------------------------------------------------------------
def _captured(change=lambda d: d, returned=lambda d: d):
    """`capture` of the MLP's SGD derivation, its logged solve's derivation changed by ``change``; ``run`` returns
    ``returned`` of it."""
    def run():
        made = solve._solve_log.get().of(derive_for(mlp(), SGD))
        made.derivation = change(made.derivation)
        return returned(made.derivation)
    return SC.capture(run)


ABSENT = solve.Desideratum("stability", (Affine.var(Var("mu", "absent")),), "a variable no solve has")


def _absent(d):
    return dataclasses.replace(d, pruning=dataclasses.replace(d.pruning, before=d.pruning.before + (ABSENT,)))


@functools.cache
def _solves(name: str) -> list:
    """The solves of certified derivation ``name``; of the grid graph ``name`` where it is one (no certified derivation
    prunes an alternative or a desideratum)."""
    from tests.derivation_grid import GRAPHS
    if name not in GRAPHS:
        return certificates(name)[2]
    return SC.capture(lambda: derive_for(GRAPHS[name](), ADAM))


def _pruned(name: str, kind: str, change=lambda step, call: step, last: bool = False):
    """The first solve of ``name`` (`_solves`) pruning a ``kind`` step, its first (``last``: last) such step
    changed by ``change(step, call)`` (None: dropped)."""
    call = next(c for c in _solves(name) if c.pruning and any(st.kind == kind for st in c.pruning.steps))
    steps = call.pruning.steps
    k = max(i for i, st in enumerate(steps) if st.kind == kind) if last else next(
        i for i, st in enumerate(steps) if st.kind == kind)
    changed = change(steps[k], call)
    steps = steps[:k] + (() if changed is None else (changed,)) + steps[k + 1:]
    return dataclasses.replace(call, pruning=dataclasses.replace(call.pruning, steps=steps))


def _implying(step, *implications):
    return dataclasses.replace(step, implications=implications)


def _self_implied(step, call):
    """The step's implication read from its own target: implied, but not by the alternative it removes."""
    return _implying(step, (step.implications[0][1],) * 2)


def _misremoved(step, call):
    """The alternative step removing an alternative other than the one its witness implies away."""
    alternatives, (removed, target) = step.source.alternatives, step.implications[0]
    other = next(i for i, value in enumerate(alternatives) if value not in (removed, target))
    return dataclasses.replace(step, target=dataclasses.replace(
        step.source, alternatives=alternatives[:other] + alternatives[other + 1:]))


def _unimplied(step, call):
    """The always step's implication retargeted at a bound no row implies."""
    return _implying(step, (None, Affine.var(call.variables[0]) + Mono.of(width=100)))


PRUNING_FAULTS = (      # (certified derivation, step kind, change, last), the exception
    (("MlpSgd", "always", lambda step, call: dataclasses.replace(step, position=len(call.pruning.before))),
     ValueError),
    (("moe", "alternative", lambda step, call: dataclasses.replace(step, target=None)), AssertionError),
    (("moe", "alternative", lambda step, call: _implying(step, (step.implications[0][0],) * 2)),
     ValueError),
    (("moe", "alternative", _misremoved), ValueError),
    (("MlpSgd", "always", _self_implied), ValueError),
    (("hdit", "desideratum", lambda step, call: dataclasses.replace(step, target=None)),
     AssertionError),
    (("hdit", "desideratum", lambda step, call: dataclasses.replace(
        step, target=dataclasses.replace(step.target, why="in no current state"))), ValueError),
    (("MlpSgd", "always", lambda step, call: dataclasses.replace(step, kind="bogus")), ValueError),
    (("MlpSgd", "always", lambda step, call: None, True), ValueError),
    (("MlpSgd", "always", lambda step, call: _implying(step, *step.implications * 2), True), ValueError),
)


def _lean_pruning(*fault):
    call = _pruned(*fault) if fault else certificates("MlpSgd")[2][0]
    return SC._lean_pruning(0, call)


def _shifted_witnesses(name: str = "hdit"):
    """`_lean_pruning` of ``name``'s first desideratum pruning, each witness's target row shifted by one."""
    call = _pruned(name, "desideratum")
    shifted = [dataclasses.replace(w, target=(w.target[0], w.target[1] + 1)) for w in SC.pruning_witnesses(call)]
    with mock.patch.object(SC, "pruning_witnesses", return_value=shifted):
        return SC._lean_pruning(0, call)


ONE_X = [({0: Fraction(1001)}, Fraction(1)), ({0: Fraction(-1001)}, Fraction(-1))]     # 1001 x = 1


def _complete_point(rows, solved=None):
    """`_complete_point` of x over ``rows``, its exact reconstruction replaced by ``solved``."""
    with mock.patch.object(SC, "solve_exact", return_value=solved) if solved else contextlib.nullcontext():
        return SC._complete_point(rows, 1, {})


@functools.cache
def _fixed_point_call() -> tuple:
    return certificates("AttentionScaledAdam")[2][0].fixed_point


def _fixed_point(row=None):
    """`fixed_point` of the certified attention's frozen reads, ``row(v, read)`` added to its final build."""
    system, built = _fixed_point_call()
    if row is not None:
        v = built.rows[0][0].coeffs[0][0]
        built = dataclasses.replace(built, rows=built.rows + [(row(v, sorted(system.axes)[0]), "planted")])
    return SC.fixed_point(system, built)


def _lean_fixed_point(repeat: bool):
    cert = _fixed_point()
    return SC._lean_fixed_point(dataclasses.replace(cert, minima=cert.minima + cert.minima[:1]) if repeat else cert)


def _lean_search(shifted: bool):
    """The first retained search with a result of the certified tanh stack, its result shifted by one."""
    search = next(c for c in certificates("PrenormTanhHalfSgd")[1].certificates
                  if isinstance(c, SearchCertificate) and c.result is not None)
    return SC._lean_search(0, dataclasses.replace(search, result=[x + 1 for x in search.result]) if shifted
                           else search)


def _controls(accepting: bool):
    """The uniqueness checker's negative controls on the MLP's data, the checker accepting everything."""
    with mock.patch.object(SC, "verify_uniqueness", return_value=[]) if accepting else contextlib.nullcontext():
        return SC._uniqueness_controls(list(uniqueness("MlpSgd")))


def _render(name: str = "MlpSgd", certs=lambda certs: certs, unique=lambda us: us):
    description, d, calls, found = certificates(name)
    return SC.render_lean_modules(name, description, d, calls, certs(found), list(unique(uniqueness(name))))


def _unbound(us):
    return [dataclasses.replace(us[0], bounds=us[0].bounds[1:]), *us[1:]]


FIRST_CALL = lambda: certificates("MlpSgd")[2][0]      # noqa: E731
SOLVER_CERTIFICATES = {
    "tensor_engine.claims.solver_certificates:capture": _against(
        _captured,
        (lambda: _captured(returned=lambda d: dataclasses.replace(d, pruning=copy.copy(d.pruning))), ValueError),
        (lambda: _captured(lambda d: dataclasses.replace(
            d, pruning=dataclasses.replace(d.pruning, after=d.pruning.after + (ABSENT,)))), ValueError),
        (lambda: _captured(_absent), ValueError)),
    "tensor_engine.claims.solver_certificates:pruning_witnesses": _against(
        lambda: SC.pruning_witnesses(FIRST_CALL()),
        (lambda: SC.pruning_witnesses(dataclasses.replace(FIRST_CALL(), pruning=None)), ValueError),
        (lambda: SC.pruning_witnesses(_pruned("MlpSgd", "always", _unimplied)), ValueError)),
    "tensor_engine.claims.solver_certificates:_carriers": guards(SC._carriers, (ONE_X, 1, {}, [ONE_X[:1]]), [
        (ONE_X, 1, {}, [[({0: Fraction(-1)}, Fraction(-1))]])]),
    "tensor_engine.claims.solver_certificates:_complete_point": guards(_complete_point, (ONE_X,), [
        ([({0: Fraction(1)}, Fraction(0)), ({0: Fraction(-1)}, Fraction(-1))],),
        ([ONE_X[0], ({0: Fraction(-1001)}, Fraction(-1) - Fraction(1, 10 ** 9))],), (ONE_X, {0: Fraction(5)})]),
    "tensor_engine.claims.solver_certificates:certify": guards(
        lambda rows: SC.certify(dataclasses.replace(_one_variable_lp(1001, 1)[0], **rows), "lp0"), ({},),
        [({"rows": []},)]),
    "tensor_engine.claims.solver_certificates:_lean_pruning": (
        Plant(lambda: SC._lean_pruning(0, dataclasses.replace(FIRST_CALL(), pruning=None)), _lean_pruning,
              raises=ValueError),
        *(Plant(lambda fault=fault: _lean_pruning(*fault), _lean_pruning, raises=raises)
          for fault, raises in PRUNING_FAULTS),
        Plant(_shifted_witnesses, lambda: _lean_pruning("hdit", "desideratum"), raises=ValueError)),
    "tensor_engine.claims.solver_certificates:_lean_pruning.<locals>.removed_index": Plant(
        lambda: _lean_pruning("moe", "alternative",
                              lambda step, call: dataclasses.replace(step, target=step.source)),
        lambda: _lean_pruning("moe", "alternative"), raises=ValueError),
    "tensor_engine.claims.solver_certificates:fixed_point": guards(_fixed_point, (), [
        (lambda v, read: -Affine.var(v),)]),
    "tensor_engine.claims.solver_certificates:fixed_point.<locals>.row": guards(_fixed_point, (), [
        (lambda v, read: Affine(Mono.of(**{read: 1}).max(WIDE), ((v, Fraction(1)),)),)]),
    "tensor_engine.claims.solver_certificates:_lean_fixed_point": guards(_lean_fixed_point, (False,), [(True,)]),
    "tensor_engine.claims.solver_certificates:_lean_search": guards(_lean_search, (False,), [(True,)]),
    "tensor_engine.claims.solver_certificates:_uniqueness_controls.<locals>.rejected": guards(_controls, (False,),
                                                                                             [(True,)]),
    "tensor_engine.claims.solver_certificates:render_lean_modules": _against(
        _render, (lambda: _render("MlpPositionsAdam", lambda certs: [SC.perturbed(c, SC.NEGATIVE_DELTA)
                                                                     for c in certs]), ValueError),
        (lambda: _render(unique=lambda us: us[:-1]), ValueError), (lambda: _render(unique=_unbound), ValueError)),
}


# ---- the routing modules ----------------------------------------------------------------------------------------
SCORES, IDS = torch.zeros(3, 2), torch.tensor([0, 1, 0])
ROUTING = {
    "tensor_engine.torch_routing:HashRouting.__init__": guards(HashRouting, ([[0, 1], [1, 0]],), [
        ([[0.0, 1.0]],), ([0, 1],), ([[-1], [0]],), ([[0, 0], [1, 1]],), ([[0], [0], [1]],)]),
    "tensor_engine.torch_routing:HashRouting.selection": guards(HashRouting([[0], [1]]).selection, (SCORES, 1, IDS), [
        (SCORES, 1, None), (torch.zeros(3, 3), 1, IDS), (SCORES, 2, IDS), (SCORES, 1, [0, 1, 0]),
        (SCORES, 1, IDS.float()), (SCORES, 1, IDS[:2]), (SCORES, 1, torch.tensor([0, 1, 2]))]),
    "tensor_engine.torch_routing:AuxFreeBias.__init__": guards(AuxFreeBias, (2, 0.1), [(2, None), (0, 0.1)]),
    "tensor_engine.torch_routing:AuxFreeBias.selection": guards(
        AuxFreeBias(3, 0.1).selection, (torch.zeros(3, 3), 1, None), [(SCORES, 1, None)]),
    "tensor_engine.torch_routing:QuantileBalancing.__init__": guards(QuantileBalancing, (2,), [(1,)]),
    "tensor_engine.torch_routing:QuantileBalancing.selection": guards(
        QuantileBalancing(2).selection, (SCORES, 1, None), [(SCORES, 2, None), (torch.zeros(3, 3), 1, None)]),
}

NOT_CHECKS = {
    "tensor_engine.primitives.pool:_shared_input.<locals>.refuse": "unplantable: refuses unconditionally (called only "
                                                                   "to refuse), so no clean case returns",
}
PLANTS = (SEEDED | LATENT | POOL | SINKHORN | BOUNDS | DEPTH_LAW | FEATURE_SOFTMAX | CONTRACT | SPLIT | RESCALING
          | SMALL | SOLVER_CERTIFICATES | ROUTING)

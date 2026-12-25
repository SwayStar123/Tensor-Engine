"""Planted faults of the seeded escape's, the routing rules', the pool, sinkhorn (and its moments), feature-softmax,
contract and act primitives', the bounds', the solver certificates' and a few other refusals."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

from tensor_engine import ADAM, LION, SGD, Mono, bounds, derive_for, desiderata, seeded, solve
from tensor_engine import lp
from tensor_engine import sinkhorn_moments as moments
from tensor_engine.defn import alternating, term
from tensor_engine.defn.rules import _activation_stated
from tensor_engine.sinkhorn_defect import _moment, gradient_moment
from tensor_engine.along import INDEPENDENT, Along
from tensor_engine.assumptions import DataLaw
from tensor_engine.calculus import (SHAMPOO2, Assignment, Chain, Grafted, Identity, ManifoldStep, Orthogonal,
                                    Sphere)
from tensor_engine.claims import solver_certificates as SC, tp4_fixture
from tensor_engine.claims.lipschitz import _growth
from tensor_engine.errors import (DerivationError, FirstStepRefused, FrontendError, LimitRefusal,
                                  UnsupportedMeasurementError)
from tensor_engine.exponents import ONE, Affine, Var
from tensor_engine.frontend import trace
from tensor_engine.graph import POSITION_INDEX, Graph
from tensor_engine import gram_softmax as gram_softmax_module
from tensor_engine.gram_softmax import moment, scope_failure
from tensor_engine.model_zoo.models import gated_residual, mlp, prenorm_mlp_stack
from tensor_engine.newton_schulz import spectrum_status
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import contract, of, softmax
from tensor_engine.primitives import pool as pool_module
from tensor_engine.primitives import sinkhorn as sinkhorn_module
from tensor_engine.primitives.act import Act
from tensor_engine.primitives.base import (UndeclaredSums, UnsupportedFirstStepError, forward_accumulation,
                                         undeclared)
from tensor_engine.primitives.contract import Contract
from tensor_engine.primitives.feature_softmax import FeatureSoftmax, joint_growth, sharpness_deviation
from tensor_engine.primitives.linear import Linear
from tensor_engine.primitives.pool import Pool, pool
from tensor_engine.primitives.route import moe_block
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.relative import Relative
from tensor_engine.rescaling import absorbed
from tensor_engine.solve import _excluded_cone, _growth_limits, check_ray_domain, excluded_axis, require_ray_domain
from tensor_engine.step_constants import Column, GradientLaw, Stat, StepContext, _check_meeting, _check_sub_damping
from tensor_engine.torch_routing import AuxFreeBias, HashRouting, QuantileBalancing
from tensor_engine.tp.nulltest import particle_t
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Series
from tensor_engine.tp.tape import Node
from tensor_engine.update_norms import ADAMUON, Balanced
from tensor_engine.use_kernels import Uses
from tensor_engine.validate import at_measurement
from tests.plants import Plant, calls, guards
from tests.step_constants_cases import SIGNAL_CASES, SKEWED_TARGETS, _attention_graph, predict
from tests.test_bounds_rank import POLAR_MOMENT, _one_use
from tests.test_claims_solver import _one_variable_lp
from tests.test_desiderata import A, _alt, _row
from tests.joint_router import EMPIRICAL_RAY, joint_router
from tests.test_feature_softmax import _producer, gated_scan
from tests.first_step_graphs import BASE as POOL_BASE, BATCH, SEQ, pool_graph
from tests.test_seeded import _curved_pair, _linear_chain, _neuron, _twice_used_pair
from tests.test_streammix import _positive_eps_stream
from tests.tp_models import dense_tanh_mlp
from tests.witnessed_rows import witnessed
from tests.solver_corpus import certificates, uniqueness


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


def _biased() -> Graph:
    """A bias, the only parameter its op is not linear in, between W_1's input and W_2."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.bias(g.linear(g.input("x", d_in), n, "W_1"), "b"), d_out, "W_2"))
    return g


@functools.cache
def _chain_derived(optimizer=SGD, frozen: bool = False):
    return derive_for(_chain(frozen), optimizer)


RAW_SPHERE = Sphere(SGD, step=ManifoldStep.RAW)


def _blocks(optimizer=SGD, frozen: bool = False):
    return seeded.blocks(_chain_derived(optimizer, frozen), optimizer, "W_1", "W_2")


def _blocks_past(stop: bool):
    """`blocks` of a linear chain's first pair at the chain's derived scales, on the chain with a detach after the
    pair if ``stop``: the pair keeps its updates and loses its gradients."""
    def chain(stop: bool) -> Graph:
        g = Graph()
        n = g.dim("hidden", width=1)
        h = g.linear(g.linear(g.input("x", g.dim("in")), n, "W_1"), n, "W_2")
        g.loss(g.linear(g.stop_gradient(h) if stop else h, g.dim("out"), "W_3"), CROSS_ENTROPY)
        return g
    d = derive_for(chain(False), SGD)
    return seeded.blocks(solve.evaluate(chain(stop), d.scales, d.assumptions, d.evaluated_factors), SGD, "W_1", "W_2")


def _blocks_at(bump: int):
    """`blocks` of the neuron pair at a hand-written parameterization: W_1's update ``bump`` powers of width above
    the derived one (a forward change past O(1))."""
    d = derive_for(_neuron(), SGD)
    scales = dict(d.scales, W_1=dataclasses.replace(d.scales["W_1"], mu=d.scales["W_1"].mu + Mono.of(width=bump)))
    return seeded.blocks(solve.evaluate(d.graph, scales, d.assumptions, d.evaluated_factors), SGD, "W_1", "W_2")


def _blocks_over_stream(multiplier=None):
    """`blocks` of a pair read off a frozen residual stream, its residual multiplier ``multiplier`` (None: the derived
    one): nothing changes forward, and a growing multiplier diverges only the training state's backward sweep."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("d", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in, encoding="dense"), n, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(h, n, "W_b"), "res")
    g.freeze("W_e", "W_b")
    g.loss(g.linear(g.linear(g.norm(h, "ln_f"), n, "W_1"), d_out, "W_2"), CROSS_ENTROPY)
    d = derive_for(g, SGD)
    factors = d.evaluated_factors if multiplier is None else {"res": multiplier}
    return seeded.blocks(solve.evaluate(d.graph, d.scales, d.assumptions, factors, unsettled=True), SGD, "W_1", "W_2")


def _tied_read(dim: str) -> Graph:
    """`_copied_pair` beside a weight W_3 read again, untransposed, from an input over ``dim`` (W_3's input is d)."""
    g = Graph()
    d_in, d, copies, d_out = g.dim("in"), g.dim("d", width=1), g.dim("copies"), g.dim("out")
    h = g.expand(g.linear(g.input("x", d_in), d, "W_0"), (copies, d), "h", new=(0,))
    y = g.linear(g.gain(h, "W_1", (copies, d)), d_out, "W_2", zero_init=True)
    v = g.linear(g.input("v", d), d_out, "W_3")
    u = g.input("u", d if dim == "d" else g.dim(dim, width=1))
    g.loss(g.add(g.add(y, v, "a1"), g.linear(u, d_out, "tied", shared="W_3", parameter_transpose=False), "a2"))
    return g


def _escape(rule: str | None = None, value=True):
    """`escape_scaling` on the chain with W_1's rule's ``rule`` replaced by ``value``."""
    d = _chain_derived()
    rules = parameterize(d, SGD)
    if rule is not None:
        rules = dict(rules, W_1=dataclasses.replace(rules["W_1"], **{rule: value}))
    return seeded.escape_scaling(d, SGD, "W_1", "W_2", rules)


def _symmetric(dim: str):
    return seeded.symmetric_pairs(derive_for(_tied_read(dim), SGD))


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
    "tensor_engine.seeded:pair_path": guards(seeded.pair_path, (_neuron(), "W_1", "W_2"), [
        (_normed(), "W_1", "ln"), (_biased(), "b", "W_2"), (_linear_chain(), "W_3", "W_1"),
        (_chain(embedding={}), "W_1", "W_2"), (_linear_chain(), "W_1", "W_3"), (_dead_end(), "W_1", "W_2")]),
    "tensor_engine.seeded:_mono": guards(seeded._mono, (Mono(), "x"), [(WIDE.max(Mono.of(batch=1)), "x")],
                                         raises=DerivationError),
    "tensor_engine.seeded:blocks": _against(
        _blocks, (lambda: _blocks(ADAM), DerivationError), (lambda: _blocks(SGD, True), DerivationError),
        (lambda: _blocks(RAW_SPHERE), DerivationError)) + (
        *guards(_blocks_past, (False,), [(True,)], DerivationError),
        *guards(_blocks_at, (0,), [(1,)], DerivationError),
        *guards(_blocks_over_stream, (), [(Mono.of(width=Fraction(1, 2)),)], DerivationError)),
    "tensor_engine.seeded:_dominated": guards(seeded._dominated, (Mono(), Mono()), [(Mono(), WIDE)],
                                              raises=DerivationError),
    "tensor_engine.seeded:reductions": guards(seeded.reductions, (_linear_chain(), "W_2"), [
        (_chain(parameter_detached=True), "W_2"), (_chain(unread=True), "W_2"), (_chain(support_over="hidden"), "W_2"),
        (_gained_ids(), "G")], raises=DerivationError),
    "tensor_engine.seeded:path_reductions": guards(seeded.path_reductions, (_neuron(), "W_1", "W_2"),
                                                   [(_curved_pair("norm"), "W_1", "W_2")], raises=DerivationError),
    "tensor_engine.seeded:symmetric_pairs": guards(_symmetric, ("d",), [("d2",)], DerivationError),
    "tensor_engine.seeded:EscapeScaling.__post_init__": guards(_scaling, (Mono(), Mono(), Mono()),
                                                               [(WIDE,), (NARROW, Mono(), Mono())],
                                                               raises=DerivationError),
    "tensor_engine.seeded:EscapeScaling.steps": (
        *guards(_scaling().steps, (0.1, 0.01, {}), [(0.1, 0.01, {}, 1.0, 0.0, 0.1), (0.1, 0.01, {}, 1.0, 1.0)]),
        Plant(lambda: _scaling(momentum=NARROW).steps(0.1, 0.01, {"width": 0.5}),
              lambda: _scaling().steps(0.1, 0.01, {}), raises=ValueError)),
    "tensor_engine.seeded:escape_scaling": _against(_escape, (lambda: _escape("gradient_coupled_l2"), DerivationError),
                                                    (lambda: _escape("one_minus_beta1", NARROW), DerivationError)),
}


# ---- the pool ---------------------------------------------------------------------------------------------------
def _pooled(graph=None, optimizer=ADAM, seq: int = SEQ, data=None):
    return predict(pool_graph() if graph is None else graph, optimizer, POOL_BASE, {}, BATCH, seq, data=data)


def _small_readout(graph):
    """``graph`` read out at base factor 0.01: its loss gradient's target mean negligible (`coupled_population`)."""
    graph.tensors["W_out"].producer.attrs["base_factor"] = 0.01
    return graph


@functools.cache
def _pool_call() -> tuple:
    return calls(Pool, "first_step", _pooled)[0][0]


def _pool_step(values=lambda v: v, logits=lambda z: z, g=None):
    """`Pool.first_step` at its recorded call, its inputs changed, its backward run on ``g`` (None: not run)."""
    primitive, op, (v, z), y, sc = _pool_call()
    rule = primitive.first_step(op, (values(v), logits(z)), y, sc)
    return rule if g is None else rule.backward(g(v))


def _relogit():
    """A pool whose zero logits read its values' input through one more map (W_m): no shared map input."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W_in")
    logits = g.linear(g.linear(h, d, "W_m"), d, "W_z", zero_init=True)
    g.loss(g.linear(g.pool(g.linear(h, d, "W_v"), logits, g.dim("block"), "pooled", out=(d,)), g.dim("classes"),
                    "W_out"), CROSS_ENTROPY)
    return g


def _loud(rms: float):
    """The shared-input pool with its random logits at base factor ``rms`` (certified within (0, 4])."""
    g = pool_graph(shared=True)
    g.tensors["pooled"].producer.inputs[1].producer.attrs["base_factor"] = rms
    return g


def _unequal_rows():
    """The shared-input pool read out at every other position: unequal per-row output gradient variances."""
    graph = pool_graph(shared=True, zero_logits=True)
    logits = graph.loss_inputs.pop()
    graph.loss(graph.slice(logits, logits.dims, "strided", position_index=(1, slice(0, None, 2))),
               graph.objectives.pop(logits))
    return graph


class _Pooled(nn.Module):
    """Values and logits of x pooled over blocks of two with a bias: a bias of shape (1, width) ("shape"), a buffer
    ("buffer"), the pool over the channels ("axes"), fixed logits ("ones"; "zeros": the block average) or fixed values
    ("values")."""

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
        if self.fault in ("ones", "zeros"):
            return pool(v, torch.ones_like(v) if self.fault == "ones" else torch.zeros_like(v), 2)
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
    "tensor_engine.primitives.pool:Pool.pool": (*guards(_pool_builder, (False, False), [(True, False)]),
                                                *guards(_pool_builder, (True, True), [(False, True)])),
    "tensor_engine.primitives.pool:Pool.trace": (
        *guards(_trace_pooled, (), [("axes",), ("buffer",), ("shape",), ("values",)], raises=FrontendError),
        *guards(_trace_pooled, ("zeros",), [("ones",)], raises=FrontendError)),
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
        lambda: _pooled(_small_readout(pool_graph(shared=True, zero_logits=True)), SGD),
        (lambda: _pooled(pool_graph(shared=True, zero_logits=True), SGD, data=DataLaw(targets=(0.5,) + (0.5 / 7,) * 7)),
         UnsupportedFirstStepError), (lambda: _pooled(_unequal_rows(), SGD), UnsupportedFirstStepError)),
    "tensor_engine.primitives.pool:_shared_input": (
        Plant(lambda: _pooled(pool_graph(overlap=True, shared=True), SGD),
              lambda: _pooled(_small_readout(pool_graph(shared=True)), SGD), raises=UnsupportedFirstStepError),
        *(Plant(fault, clean, raises=UnsupportedFirstStepError, via="tensor_engine.primitives.pool:_shared_input"
                ".<locals>.refuse") for fault, clean in (
            (lambda: _pooled(_small_readout(_relogit()), SGD),
             lambda: _pooled(_small_readout(pool_graph(shared=True, zero_logits=True)), SGD)),
            (lambda: _pooled(_small_readout(_loud(5.0)), SGD), lambda: _pooled(_small_readout(_loud(1.0)), SGD))))),
    "tensor_engine.gram_softmax:scope_failure": tuple(
        Plant(lambda a=a: scope_failure(*a), lambda: scope_failure(16, (4, 64, 64), 4.0))
        for a in ((17, (16,), 1.0), (4, (16, 16, 16, 16), 1.0), (4, (16, 3), 1.0), (4, (65,), 1.0), (4, (16,), 4.5),
                  (4, (16,), 0.0))),
    "tensor_engine.gram_softmax:_exp": guards(gram_softmax_module._exp, (np.array([-128.0, 8.0]),),
                                              [(np.array([8.5]),), (np.array([-129.0]),)], FirstStepRefused),
    "tensor_engine.primitives.pool:_uncorrelated_outputs": guards(
        lambda c, a: pool_module._uncorrelated_outputs(None, c, a), (np.eye(2), 0.0),
        [(np.array([[1.0, 0.1], [0.1, 1.0]]), 0.0), (np.eye(2), 0.1)], UnsupportedFirstStepError),
    "tensor_engine.gram_softmax:moment": guards(moment.__wrapped__, ("Q", 2, (4,), 1.0), [("Q", 2, (4,), 8.0)],
                                                FirstStepRefused),      # uncached: the call is seen
    "tensor_engine.primitives.pool:_slot_kurtoses": guards(
        pool_module._slot_kurtoses, (softmax.row_law([[True, True]], 1.0, 2), np.ones(2), 3.0),
        [(softmax.row_law([[True, True]], 1.0, 2, constant=[False, True]), np.ones(2), 3.0)]),
}


# ---- sinkhorn ---------------------------------------------------------------------------------------------------
def _sinkhorn_builder(rows: str = "n", cols: str = "n", iters: int = 20, eps: float = 1e-6, last: str = "n"):
    """A Sinkhorn projection over (``rows``, ``cols``) of logits (n, ``last``); m grows with the width, n does not."""
    g = Graph()
    dims = {"n": g.dim("n", base_size=2), "m": g.dim("m", width=1)}
    logits = g.input("logits", (dims["n"], dims[last]), encoding="dense")
    return g.sinkhorn(logits, dims[rows], dims[cols], "s", iters=iters, eps=eps)


def _projection(cols):
    g = Graph()
    r, c = g.dim("r", base_size=2), g.dim("c", base_size=cols)
    return g.sinkhorn(g.input("z", (r, c), encoding="dense"), r, c, "projection").producer


def _projected_value(cols):
    op = _projection(None)
    ctx = SimpleNamespace(numeric=lambda op, key: op.attrs[key])
    return of(op).run(op, [torch.zeros(2, cols)], None, ctx)


def _schedule(own: bool = True, regularised: bool = True, shift: bool = True, eps: float = 1e-6, stated: bool = True):
    """`alternating.checked` of a one-iteration Sinkhorn's term at ``eps``, read as its own op's or another's; not
    ``regularised``: of a plain softmax's term, which binds no epsilon; not ``shift``: the post-softmax epsilon
    removed (the denominator keeps its own); not ``stated``: the executed claim without its eps-zero column fact."""
    op = _sinkhorn_builder(iters=1, eps=eps).producer if regularised else _feature_softmax().producer
    out = of(op).defn(op).out
    if not shift:
        shifted, denominator = out.args
        scores, epsilon = shifted.args
        out = term.co("div", scores, term.co("add", dataclasses.replace(denominator.args[0], arg=scores), epsilon))
    claim = alternating.SINKHORN_EXECUTED
    facts = claim.facts if stated else {k: v for k, v in claim.facts.items() if k != "eps_zero_column_sums_one"}
    with mock.patch.object(alternating, "SINKHORN_EXECUTED", dataclasses.replace(claim, facts=facts)):
        return alternating.checked(op if own else _sinkhorn_builder(iters=1).producer, out)


def _projection_without_core():
    op = _projection(2)
    with mock.patch("tensor_engine.core._LIB", None):
        return of(op).numeric_scales(op, None)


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


def _first_step_op():
    """A 4 x 4 Sinkhorn of 20 iterations at eps 1e-6 and a step context sizing its rows ``n``."""
    g = Graph()
    rows = g.dim("rows")
    return g.sinkhorn(g.input("z", (rows, rows), encoding="dense"), rows, rows, "s", iters=20, eps=1e-6).producer


def _step_context(n: int = 4) -> StepContext:
    ctx = SimpleNamespace(size=lambda dim: n, numel=lambda dims: n ** len(dims), numeric=lambda op, key: op.attrs[key])
    return StepContext(ctx, batch=1, seq_len=1, tracked=frozenset())


def _logit_rms(n: int = 4, along: Along | None = INDEPENDENT):
    return sinkhorn_module._logit_rms(_first_step_op(), Stat(0.0, along=along), _step_context(n))


def _cotangent(along: Along | None):
    return sinkhorn_module._cotangent(_first_step_op(), Stat(1.0, along=along))


def _centred(mean: float):
    return sinkhorn_module._centred_cotangent(_first_step_op(), Stat(1.0, along=Along(mean)))


CELL = np.arange(16)
SAME_COLUMN = (CELL[:, None] % 4 == CELL[None, :] % 4).astype(float)


def _damped_check(transform, eps, sphere=False, eps_scale=1.0):
    law = GradientLaw(1, (Column(1, 1.0, 1.0),), 1.0, Stat(1e-30), 1)
    group = {"transform": transform, "eps": None if eps is None else eps * eps_scale, "sphere": sphere,
             "step": "normalized" if sphere else "raw"}
    return _check_sub_damping("w", law, 1e-30, group)


SINKHORN_MOMENTS = {
    "tensor_engine.sinkhorn_defect:gradient_moment": guards(gradient_moment, (20, 1e-6, 0.05), [
        (19, 1e-6, 0.05)], FirstStepRefused),
    "tensor_engine.sinkhorn_defect:_moment": guards(_moment.__wrapped__, (20, 1e-6, 0.05, 4), [(20, 1e-2, 0.05, 4)],
                                                    FirstStepRefused),
    "tensor_engine.step_constants:_check_meeting": guards(_check_meeting, ("x", 1e-30, 1.0), [("x", 1e-10, 1.0)],
                                                          FirstStepRefused),
    "tensor_engine.step_constants:_check_sub_damping": guards(_damped_check, (ADAM.transform, 1e-12), [
        (LION.transform, None), (ADAM.transform, 1e-12, True), (ADAM.transform, 1e-12, False, 1e-13)],
                                                              FirstStepRefused),
    "tensor_engine.sinkhorn_moments:premises": guards(moments.premises, (20, 1e-6, 0.05), [
        (19, 1e-6, 0.05), (20, 2e-6, 0.05), (20, 1e-6, 0.06)], FirstStepRefused),
    "tensor_engine.sinkhorn_moments:accepted": guards(moments.accepted, ("m", np.ones(1), np.full(1, 1.04), 1.0), [
        ("m", np.ones(1), np.full(1, 1.2), 1.0), ("m", np.zeros(1), np.full(1, np.nan), 1.0)], FirstStepRefused),
    "tensor_engine.sinkhorn_moments:_correlation_map": guards(
        lambda whole: moments._correlation_map("m", whole, moments.arb(0), moments.arb(0.5), moments.arb(0.5)),
        (moments.arb(1),), [(moments.arb(0),), (moments.arb("0 +/- 1"),)], FirstStepRefused),
    "tensor_engine.sinkhorn_moments:positive_semidefinite": tuple(
        Plant(lambda s=s: moments.positive_semidefinite(s), lambda: moments.positive_semidefinite(SAME_COLUMN))
        for s in (-np.eye(16), np.triu(np.ones((16, 16))),
                  np.diag(np.r_[0.0, np.ones(15)]) + np.eye(16, k=1) + np.eye(16, k=-1))),
    "tensor_engine.sinkhorn_moments:backward_correlation": guards(moments.backward_correlation,
                                                                  (20, 1e-6, 0.0, np.eye(16)),
                                                                  [(20, 1e-6, 0.0, -np.eye(16))], FirstStepRefused),
    "tensor_engine.sinkhorn_moments:backward_roots": guards(moments.backward_roots, (20, 0.0, 0.0, np.eye(16)), [
        (20, 0.0, 0.0, np.diag(np.arange(16.0))), (20, 0.0, 0.0, -np.eye(16)), (20, 0.0, 0.0, SAME_COLUMN)],
                                                            FirstStepRefused),
    "tensor_engine.primitives.sinkhorn:_logit_rms": guards(_logit_rms, (), [(2,), (4, None)],
                                                           UnsupportedFirstStepError),
    "tensor_engine.primitives.sinkhorn:_cotangent": guards(_cotangent, (Along(0.0),), [(None,)],
                                                           UnsupportedFirstStepError),
    "tensor_engine.primitives.sinkhorn:_centred_cotangent": guards(_centred, (0.0,), [(0.5,)],
                                                                   UnsupportedFirstStepError),
}

SINKHORN = {
    "tensor_engine.primitives.sinkhorn:_copy_defect": guards(_copy_defect, (True,), [(False,)], raises=DerivationError),
    "tensor_engine.primitives.sinkhorn:Sinkhorn.sinkhorn": guards(_sinkhorn_builder, (), [
        ("m",), ("n", "m", 20, 1e-6, "m"), ("n", "n", 0), ("n", "n", 20, -1.0)]),
    "tensor_engine.defn.alternating:matrix": guards(_projection, (2,), [(3,)], DerivationError),
    "tensor_engine.defn.alternating:projection.<locals>.execute": guards(
        _projected_value, (2,), [(3,)], DerivationError),
    "tensor_engine.defn.alternating:read": Plant(
        _projection_without_core, lambda: _mixing_scales(False), raises=DerivationError, core=True),
    "tensor_engine.defn.alternating:checked": (
        *(Plant(lambda how=how: _schedule(**how), _schedule, fired=lambda value: value is None, core=True)
          for how in ({"regularised": False}, {"own": False}, {"shift": False})),
        Plant(lambda: _schedule(eps=0.0, stated=False), lambda: _schedule(eps=0.0), fired=lambda value: value is None,
              core=True)),
    "tensor_engine.defn.alternating:numeric_scales": guards(_mixing_scales, (False,), [(True,)], DerivationError),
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
LIFT_FAULTS = {     # (graph, optimizer, init) whose rank-one lift is refused ("unlifted": Adam's has none to refuse)
    "zero init": (lambda: (_one_use(mlp(biases=False)), Chain(Relative(ADAMUON.transform))), {"W_out": "zero"}),
    "growing sign positions": (_sign_growing, None),
    "tangent": (_tangent_linear, None),
    "damped": (lambda: (_one_use(mlp(biases=False)), DAMPED), None),
    "coupled": (lambda: (_one_use(mlp(biases=False)), Chain(Grafted(Identity(), Orthogonal(
        memory_class="slow", orthogonaliser="exact_polar")), gradient_coupled_l2=True)), None),
    "damped, uses unknown": (lambda: (mlp(biases=False), DAMPED), None),
    "uses unknown": (lambda: (mlp(biases=False), ADAMUON), None),
    "uses unknown, unlifted": (lambda: (mlp(biases=False), ADAM), None),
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


def _lift(case: str | None = None):
    """`bounds._lift` of W_h1, the one matrix AdaMuon lifts."""
    d, optimizer = _lift_derived(case)
    return bounds._lift(d, "W_h1", optimizer, "width")


def _lift_plants(*cases: str, check=_lifts, clean: str | None = None) -> tuple[Plant, ...]:
    return tuple(Plant(lambda case=case: check(case), lambda: check(clean), raises=UnsupportedMeasurementError)
                 for case in cases)


UP, DOWN = bounds.Bound(bounds.UPPER, "up"), bounds.Bound(bounds.LOWER, "down")
LIFT = bounds.Bound(bounds.UPPER, "lifted", lift=Fraction(1))
FLOORS = [bounds.Bound(bounds.UPPER, "floored", floor=floor) for floor in (WIDE, Mono())]
BOUNDS = {
    "tensor_engine.bounds:_merged": (       # along an axis, either conflict is an undetermined side
        *guards(bounds._merged, ("k", UP, UP), [("k", *FLOORS)], raises=DerivationError),
        *guards(bounds._merged, ("k", UP, DOWN, "width"), [("k", UP, DOWN)], raises=DerivationError),
        *guards(bounds._merged, ("k", LIFT, LIFT, "width"), [("k", LIFT, LIFT), ("k", LIFT, DOWN)],
                raises=DerivationError)),
    "tensor_engine.bounds:rank_one_lifts": (
        *_lift_plants("damped, uses unknown", "uses unknown", clean="uses unknown, unlifted"),
        *_lift_plants("unproved layout")),
    "tensor_engine.bounds:_lift": _lift_plants("tangent", "damped", "coupled", check=_lift),
    "tensor_engine.bounds:_lift.<locals>.gain": _lift_plants("zero init", "growing sign positions"),
    "tensor_engine.bounds:_rank_one_lift": Plant(lambda: _bounds(OPPOSITE), _bounds,
                                                 raises=UnsupportedMeasurementError),
}


# ---- the model zoo --------------------------------------------------------------------------------------------------
ZOO = {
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


def _joint_growth(axis: str, declared: bool = True):
    """`joint_growth` of logits over members growing along ``axis``, read from a source growing with the width; not
    ``declared``: the map's forward sums withdrawn (every shipped primitive declares its own)."""
    g = Graph()
    members, source = g.dim("members", **{axis: 1}), g.dim("source", width=1)
    with contextlib.nullcontext() if declared else mock.patch.object(Linear, "forward_sums", lambda self, op: undeclared(
            self.kind, "its forward sums")):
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


def _router_ray(excluded: bool):
    from tensor_engine.provenance import along_ray
    d = derive_for(joint_router(), ADAM)
    ray = EMPIRICAL_RAY if excluded else {"width": Fraction(1)}
    return along_ray(d, ray)


def _router_build(width: int, experts: int, projected: bool = False):
    g = joint_router(-1)
    if projected:
        g = g.along({"width": Fraction(2), "experts": Fraction(1)})
    limits = _growth_limits(g)
    return require_ray_domain(limits, {"width": width, "experts": experts}, excluded_axis(g, limits))


FEATURE_SOFTMAX = {
    "tensor_engine.primitives.delta_rule:_scan": Plant(lambda: _run_scan(torch.float16, 128),
                                                               lambda: _run_scan(torch.float32, 128),
                                                               raises=DerivationError),
    "tensor_engine.primitives.feature_softmax:FeatureSoftmax.feature_softmax": _against(
        _feature_softmax, (lambda: _feature_softmax("a"), ValueError), (lambda: _feature_softmax(layout="ba"),
                                                                        DerivationError),
        (lambda: _feature_softmax(joint=True), DerivationError)) + (
        Plant(lambda: _stacked_routers(fixed_top=False), _stacked_routers, raises=DerivationError),),
    "tensor_engine.provenance:along_ray": Plant(lambda: _router_ray(True), lambda: _router_ray(False),
                                                raises=DerivationError),
    "tensor_engine.solve:require_ray_domain": (
        Plant(lambda: _router_build(4, 2), lambda: _router_build(2, 2), raises=DerivationError),
        Plant(lambda: _router_build(2, 2, projected=True), lambda: _router_build(2, 2), raises=DerivationError)),
    "tensor_engine.solve:_excluded_cone": Plant(
        lambda: _excluded_cone(_growth_limits(joint_router(-1)), ("width", "experts")),
        lambda: _excluded_cone(_growth_limits(joint_router(-1)), ("width", "depth")), fired=bool),
    "tensor_engine.solve:check_ray_domain": (Plant(
        lambda: check_ray_domain(_growth_limits(joint_router(-1)), {"width": Fraction(2), "experts": Fraction(1)}),
        lambda: check_ray_domain(_growth_limits(joint_router(-1)), {"width": Fraction(1), "experts": Fraction(1)}),
        fired=bool), Plant(
        lambda: check_ray_domain(_growth_limits(joint_router(-1)), {"width": 4, "experts": 2}, build=True),
        lambda: check_ray_domain(_growth_limits(joint_router(-1)), {"width": 2, "experts": 2}, build=True),
        fired=bool)),
    "tensor_engine.primitives.feature_softmax:joint_growth": (
        Plant(lambda: _joint_growth("width"), lambda: _joint_growth("experts")),
        Plant(lambda: _joint_growth("width", False), lambda: _joint_growth("width"),
              fired=lambda why: "declares no forward sums" in why,
              silent=lambda why: "declares no forward sums" not in why)),
    # 2 members at ratio 1.25 round to 2: a slope would read the rounding as sharpness
    "tensor_engine.primitives.feature_softmax:sharpness_deviation": Plant(lambda: _input_softmax((1, 1.25, 2)),
                                                                          lambda: _input_softmax((1, 2, 4)),
                                                                          raises=DerivationError),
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
         UnsupportedFirstStepError), (lambda: _scores(SKEWED_TARGETS), UnsupportedFirstStepError)),
    "tensor_engine.primitives.contract:Contract.first_step.<locals>.through_rows": Plant(
        lambda: _scores_step(uses=Uses(np.zeros((SIGNAL_CASES["T4"][2],) * 2), 0.0)), _scores_step,
        raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.contract:_require_independent_rows": guards(
        contract._require_independent_rows, (SCORES_OP, SimpleNamespace(one_law=True), 4, 4),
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
        (lambda: _enforce((AT_MOST_ZERO, _row({A: -1}, -1))), solve.Infeasible)) + _against(
        lambda: _enforce((_row({A: -1}, 0),), (EITHER,)),      # unbounded until a case bounds it
        (lambda: _enforce((_row({A: -1}, 0),), ()), solve.Unbounded),
        (lambda: _enforce((AT_MOST_ZERO, _row({A: -1}, 0)), (NEITHER,)), solve.Infeasible)),
}


# ---- constants moved into multipliers ---------------------------------------------------------------------------
def _read_activation(reader: str) -> Graph:
    """x -> W -> tanh "a", read by ``reader`` ("add" with another map, "norm", "linear", the loss itself, or "nothing":
    the loss reads another map)."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.act(g.linear(x, d, "W"), "tanh", "a")
    if reader in ("loss", "nothing"):
        g.loss(h if reader == "loss" else g.linear(x, g.dim("o"), "O"))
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
    "tensor_engine.rescaling:absorbed.<locals>.place": guards(_absorbed, (_read_activation("nothing"),), [
        (_read_activation("loss"),)], raises=DerivationError),
    "tensor_engine.newton_schulz:spectrum_status": guards(spectrum_status, ([1.0],), [
        ([],), ([0.5],), ([1.0], [-1.0]), ([0.0], [1.0])]),
}


# ---- activations and small guards -------------------------------------------------------------------------------
def _exp(fn: str = "exp", stacked: bool = False, rewired: bool = False, stated=lambda op: Act().own_stated(op)):
    """``fn`` of tanh(W x) (of W2 W1 x, unbounded, if ``stacked``); ``rewired``: the premises ``stated`` gives its op
    once rewired onto W2 W1 x after the build."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    unbounded = g.linear(g.linear(x, d, "W1"), d, "W2")
    out = g.act(unbounded if stacked else g.act(g.linear(x, d, "W"), "tanh", "t"), fn, "e")
    if not rewired:
        return out
    return stated(dataclasses.replace(out.producer, inputs=(unbounded,)))


SMALL = {
    "tensor_engine.primitives.act:Act.act": _against(_exp, (lambda: _exp("nonesuch"), ValueError),
                                                     (lambda: _exp(stacked=True), DerivationError)),
    "tensor_engine.defn.rules:_activation_stated": Plant(
        lambda: _exp(rewired=True, stated=lambda op: _activation_stated(Act(), op)),
        lambda: _activation_stated(Act(), _exp().producer), raises=DerivationError),
    "tensor_engine.claims.lipschitz:_growth": guards(_growth, ("exp", (-1,)), [("exp", (0,))]),
    "tensor_engine.tp.nulltest:particle_t": guards(particle_t, ([1.0, 2.0], [1.0, 2.0], 2.0), [([1.0], [1.0, 2.0],
                                                                                               2.0)]),
}


# ---- the solver certificates ------------------------------------------------------------------------------------
def _captured(change=lambda d: d, returned=lambda d: d, returned_only=False):
    """`capture` of the MLP's SGD derivation, its logged solve's derivation changed by ``change``; ``run`` returns
    ``returned`` of it."""
    def run():
        made = solve._solve_log.get().of(derive_for(mlp(), SGD))
        made.derivation = change(made.derivation)
        return returned(made.derivation)
    return SC.capture(run, returned_only=returned_only)


ABSENT = solve.Desideratum("stability", (Affine.var(Var("mu", "absent")),), "a variable no solve has")


def _absent(d):
    return dataclasses.replace(d, pruning=dataclasses.replace(d.pruning, before=d.pruning.before + (ABSENT,)))


def _conditioned_norms() -> Graph:
    """Two conditioned norms (scale = offset of a linear of a conditioning, as HDiT's AdaRMSNorm) in a residual stack."""
    g = Graph()
    d_cond, d, d_in, d_out = g.dim("d_cond", width=1), g.dim("d", width=1), g.dim("in"), g.dim("out")
    cond = g.norm(g.linear(g.input("cond", d_cond, encoding="dense"), d_cond, "cond_in"), "cond_norm")
    h = g.linear(g.input("x", d_in, encoding="dense"), d, "embed")
    for k in range(2):
        scale = g.offset(g.linear(cond, d, f"n{k}.linear"), f"n{k}.one_plus")
        branch = g.mul(g.norm(h, f"n{k}.rms", gain=False), scale, f"n{k}.out")
        h = g.add(h, g.linear(branch, d, f"b{k}"), f"res{k}")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


# No certified derivation prunes an alternative or a desideratum. Each graph is a small one reaching its step kind at
# the solver's pruning site: a gated residual's product alternatives, one implied by its factors'; norms conditioned
# like HDiT's.
PRUNING_GRAPHS = {"gated": gated_residual, "conditioned": _conditioned_norms}


@functools.cache
def _solves(name: str) -> list:
    """The solves of certified derivation ``name``; of `PRUNING_GRAPHS`'s ``name`` where it is one."""
    if name not in PRUNING_GRAPHS:
        return certificates(name)[2]
    return SC.capture(lambda: derive_for(PRUNING_GRAPHS[name](), ADAM))


def _pruned(name: str, kind: str, change=lambda step, call: step):
    """The first solve of ``name`` (`_solves`) pruning a ``kind`` step, its first such step changed by
    ``change(step, call)`` (None: dropped)."""
    call = next(c for c in _solves(name) if c.pruning and any(st.kind == kind for st in c.pruning.steps))
    steps = call.pruning.steps
    k = next(i for i, st in enumerate(steps) if st.kind == kind)
    changed = change(steps[k], call)
    steps = steps[:k] + (() if changed is None else (changed,)) + steps[k + 1:]
    return dataclasses.replace(call, pruning=dataclasses.replace(call.pruning, steps=steps))


def _implying(step, *implications):
    return dataclasses.replace(step, implications=implications)


def _unimplied(step, call):
    """The always step's implication retargeted at a bound no row implies."""
    return _implying(step, (None, Affine.var(call.variables[0]) + Mono.of(width=100)))


PRUNING_FAULTS = (      # (certified derivation, step kind, change), the exception
    (("MlpSgd", "always", lambda step, call: dataclasses.replace(step, position=len(call.pruning.before))),
     ValueError),
    (("gated", "alternative", lambda step, call: dataclasses.replace(      # another desideratum's position
        step, position=(step.position + 1) % len(call.pruning.before))), ValueError),
    (("conditioned", "desideratum", lambda step, call: dataclasses.replace(step, target=None)), ValueError),
    (("MlpSgd", "always", lambda step, call: dataclasses.replace(step, kind="bogus")), ValueError),
)


def _pruning_lines(*fault):
    call = _pruned(*fault) if fault else certificates("MlpSgd")[2][0]
    return SC._pruning_lines(call)


ONE_X = [({0: Fraction(1001)}, Fraction(1)), ({0: Fraction(-1001)}, Fraction(-1))]     # 1001 x = 1


def _complete_point(rows, solved=None):
    """`complete_point` of x over ``rows``, its exact reconstruction replaced by ``solved``."""
    with mock.patch.object(lp, "solve_exact", return_value=solved) if solved else contextlib.nullcontext():
        return lp.complete_point(rows, 1, {})


@functools.cache
def _fixed_point_call() -> tuple:
    return certificates("AttentionScaledAdam")[2][0].fixed_point


def _fixed_point(row=None, formal: bool = False):
    """`fixed_point` of the certified attention's frozen reads, ``row(v, read)`` added to its final build (``formal``:
    and to its formal build, the row it then is at reads 1)."""
    system, built = _fixed_point_call()
    if row is not None:
        v = built.rows[0][0].coeffs[0][0]
        added = [(row(v, sorted(system.axes)[0]), "planted")]
        built = dataclasses.replace(built, rows=built.rows + added)
        if formal:
            system = dataclasses.replace(system, build=dataclasses.replace(system.build, rows=system.build.rows + added))
    return SC.fixed_point(system, built)


def _capped(reads: bool):
    """A row whose constant is an envelope, over the formal read axis if ``reads``."""
    return lambda v, read: Affine(Mono.of(**{read if reads else "depth": 1}).max(WIDE), ((v, Fraction(1)),))


FIRST_CALL = lambda: certificates("MlpSgd")[2][0]      # noqa: E731
SOLVER_CERTIFICATES = {
    "tensor_engine.claims.solver_certificates:capture": _against(
        _captured,
        (lambda: _captured(returned=lambda d: dataclasses.replace(d, pruning=copy.copy(d.pruning))), ValueError),
        (lambda: _captured(lambda d: dataclasses.replace(
            d, pruning=dataclasses.replace(d.pruning, after=d.pruning.after + (ABSENT,)))), ValueError),
        (lambda: _captured(_absent), ValueError),
        (lambda: _captured(returned=lambda d: dataclasses.replace(d, params={}), returned_only=True), ValueError)),
    "tensor_engine.claims.solver_certificates:pruning_witnesses": _against(
        lambda: SC.pruning_witnesses(FIRST_CALL()),
        (lambda: SC.pruning_witnesses(dataclasses.replace(FIRST_CALL(), pruning=None)), ValueError),
        (lambda: SC.pruning_witnesses(_pruned("MlpSgd", "always", _unimplied)), ValueError)),
    "tensor_engine.lp:carriers": guards(lp.carriers, (ONE_X, 1, {}, [ONE_X[:1]]), [
        (ONE_X, 1, {}, [[({0: Fraction(-1)}, Fraction(-1))]])]),
    "tensor_engine.lp:complete_point": guards(_complete_point, (ONE_X,), [
        ([({0: Fraction(1)}, Fraction(0)), ({0: Fraction(-1)}, Fraction(-1))],),
        ([ONE_X[0], ({0: Fraction(-1001)}, Fraction(-1) - Fraction(1, 10 ** 9))],), (ONE_X, {0: Fraction(5)})]),
    "tensor_engine.claims.tp4_fixture:_lean_columns": guards(
        tp4_fixture._lean_columns, ("L", ["a", "b"]), [("L", ["a", "a"]), ("L", ["a»"])]),
    "tensor_engine.claims.solver_certificates:certify": guards(
        lambda rows: SC.certify(dataclasses.replace(_one_variable_lp(1001, 1)[0], **rows), "lp0"), ({},),
        [({"rows": []},)]),
    "tensor_engine.claims.solver_certificates:_pruning_lines": (
        *(Plant(lambda fault=fault: _pruning_lines(*fault), lambda fault=fault: _pruning_lines(*fault[:2]),
                raises=raises) for fault, raises in PRUNING_FAULTS[:3]),
        *(Plant(lambda fault=fault: _pruning_lines(*fault), lambda: _pruning_lines("conditioned", "desideratum"),
                raises=raises) for fault, raises in PRUNING_FAULTS[3:])),
    "tensor_engine.claims.solver_certificates:_pruning_lines.<locals>.removed_index": Plant(
        lambda: _pruning_lines("gated", "alternative",
                              lambda step, call: dataclasses.replace(step, target=step.source)),
        lambda: _pruning_lines("gated", "alternative"), raises=ValueError),
    "tensor_engine.claims.solver_certificates:fixed_point": guards(_fixed_point, (), [
        (lambda v, read: -Affine.var(v),)]),
    "tensor_engine.claims.solver_certificates:fixed_point.<locals>.row": guards(
        _fixed_point, (_capped(False), True), [(_capped(True), True)]),
    "tensor_engine.claims.solver_certificates:solver_request": guards(
        lambda calls: SC.solver_request(certificates("MlpSgd")[1], calls, list(uniqueness("MlpSgd"))),
        (certificates("MlpSgd")[2],), [([],)]),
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
    "tensor_engine.primitives.act:input_regime": "the input law an activation's rules read, or None (`Act.act` refuses)",
    "tensor_engine.primitives.pool:_shared_input.<locals>.refuse": "unplantable: refuses unconditionally (called only "
                                                                   "to refuse), so no clean case returns",
}
PLANTS = (SEEDED | POOL | SINKHORN | SINKHORN_MOMENTS | BOUNDS | ZOO | FEATURE_SOFTMAX | CONTRACT | SPLIT | RESCALING
          | SMALL | SOLVER_CERTIFICATES | ROUTING)

"""Planted faults of the engine's asserts: each breaks the invariant its def asserts."""
from __future__ import annotations

from collections import namedtuple
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import torch

from tensor_engine import affine_lineage, gram_softmax, lipschitz_growth, primitives, rulecheck_fields, solve
from tensor_engine import torch_ops
from tensor_engine.assumptions import Assumptions, Propagation
from tensor_engine.claims import act_lower, coefficient_certificates as cc
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.primitives import linear, pool
from tensor_engine.tp.slices import Slices
from tests.plants import Plant
from tests.test_propagation import _step

ONE = Mono()
WIDTH = Mono.of(width=1)


def _patched(owner, name, value, run):
    with mock.patch.object(owner, name, value):
        return run()


def _reduction(power):
    """One term of degree ``power`` whose Stein expansion has degree 0."""
    with mock.patch.object(gram_softmax, "stein", lambda name: {0: {(): 1}}):
        return gram_softmax.reduction([({(0,): Fraction(1)}, power, 0, "P")], (2,), 1.0)


def _weight_scales(dropped):
    """A derivation that drops ``dropped`` and records no unstepped parameter, under a certificate with no weight."""
    derivation = SimpleNamespace(dropped=frozenset(dropped), unstepped={})
    return lipschitz_growth.weight_scales(SimpleNamespace(weights={}), derivation)


def _matmul(plain):
    op = SimpleNamespace(param=SimpleNamespace(out_dims=("o",), in_dims=("i",)), attrs={})
    ctx = SimpleNamespace(factor=lambda op: 1.0)
    with mock.patch.object(linear, "executes_plain_linear", lambda op: plain), \
            mock.patch.object(torch_ops, "linear", lambda x, w, *args, **kwargs: x @ w.T):
        return linear._matmul(op, torch.ones(2, 3), torch.ones(4, 3), ctx)


def _pool_defn(lead=None):
    """A pool op's definition, its input read with the leading dims ``lead`` where given."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("feats")), d, "W_in")
    out = g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z"), g.dim("block"), "pooled", bias=False)
    op = next(op for op in g.ops if op.output is out)
    if lead is None:
        return primitives.of(op).defn(op)
    return _patched(pool.term, "leading", lambda t: lead, lambda: primitives.of(op).defn(op))


def _crossed_init(uses):
    """A crossed fan read by ``uses`` spectral uses of fans (width, width)."""
    graph = SimpleNamespace(ops=[SimpleNamespace(param=SimpleNamespace(name="p"))] * uses)
    with mock.patch.object(solve, "use_norm", lambda op: SimpleNamespace(kind="spectral")), \
            mock.patch.object(solve, "_built_fans", lambda op: (WIDTH, WIDTH)), \
            mock.patch.object(solve, "_use_factor", lambda op, factors: ONE):
        return solve._crossed_init_held(graph, {}, "p", ONE, "why", [])


def _propagation(uncoupled):
    """The fixed point of a fake step whose result is (``uncoupled``) taken for the uncoupled solve's."""
    step, _ = _step(None)
    run = lambda: solve._derived_propagation(Assumptions(), step, start=Propagation(),
                                             implied=lambda d: Propagation())
    return _patched(solve, "_ShareStep", type(step(Assumptions())), run) if uncoupled else run()


_Output = namedtuple("_Output", "name")


def _crossovers(premises):
    """One floored divisor whose side is read only under its inputs' premises, ``premises`` found for it."""
    sides = iter((solve.AT_MOST, solve.AT_MOST))     # the floor test, then the base value's read
    primitive = SimpleNamespace(eps_moment=lambda op, fwd, bases: (ONE, ONE, next(sides, solve.AT_LEAST)))
    graph = SimpleNamespace(ops=[SimpleNamespace(inputs=[], output=_Output("y"))])
    with mock.patch.object(solve.primitives, "of", lambda op: primitive), \
            mock.patch.object(solve, "floor_bound", lambda op: False), \
            mock.patch.object(solve, "lower_premises", lambda op, graph: premises), \
            mock.patch.object(solve, "lower_premise", lambda check, name, found: check):
        return solve._eps_crossovers(graph, {})


def _recording(started):
    """A solve whose live list held ``started`` items when it began and holds one now."""
    with solve._recording_solves() as since:
        since.lists, since.starts = [[None]], [started]


def _per_slice(index):
    return Slices(torch.ones(2, 3), index, 2, ()).per_slice(torch.ones(2, 3), "amax")


CASES = {
    "tensor_engine.affine_lineage:polynomial_dominance": Plant(
        lambda: affine_lineage.polynomial_dominance({}, ONE, None, centred=True),
        lambda: affine_lineage.polynomial_dominance({ONE: 1}, ONE, None, centred=True), raises=AssertionError),
    "tensor_engine.claims.act_lower:cdf_bracket": Plant(
        lambda: _patched(act_lower, "cdf_ok", lambda *args: False, lambda: act_lower.cdf_bracket(0)),
        lambda: act_lower.cdf_bracket(0), raises=AssertionError),
    "tensor_engine.claims.coefficient_certificates:_arctan_enclosure": Plant(
        lambda: _patched(cc, "atom_ok_arctan", lambda *args: False,
                         lambda: cc._arctan_enclosure((Fraction(0), Fraction(1)))),
        lambda: cc._arctan_enclosure((Fraction(0), Fraction(1))), raises=AssertionError),
    # a depth power whose exponent times the floor's is not whole
    "tensor_engine.claims.coefficient_certificates:_at_depth_power": Plant(
        lambda: cc._at_depth_power(cc.Q(cc.lit(1), ONE), Mono.of(depth=Fraction(1, 3)), 2, 2),
        lambda: cc._at_depth_power(cc.Q(cc.lit(1), ONE), Mono.of(depth=Fraction(1, 2)), 2, 2), raises=AssertionError),
    "tensor_engine.claims.coefficient_certificates:_power": Plant(
        lambda: cc._power(cc.lit(2), Fraction(1, 3)),
        lambda: cc._power(cc.lit(2), Fraction(1, 2)), raises=AssertionError),
    "tensor_engine.gram_softmax:reduction": Plant(lambda: _reduction(1), lambda: _reduction(0), raises=AssertionError),
    "tensor_engine.lipschitz_growth:weight_scales": Plant(lambda: _weight_scales({"W"}), lambda: _weight_scales(()),
                                                          raises=AssertionError),
    "tensor_engine.primitives.linear:_matmul": Plant(lambda: _matmul(False), lambda: _matmul(True),
                                                     raises=AssertionError),
    "tensor_engine.primitives.pool:Pool.defn": Plant(lambda: _pool_defn(lead=("B",)), _pool_defn,
                                                     raises=AssertionError),
    "tensor_engine.rulecheck_fields:query": Plant(
        lambda: rulecheck_fields.query("sweep", {"cap": "1 2"}),
        lambda: rulecheck_fields.query("sweep", {"cap": "12"}), raises=AssertionError),
    "tensor_engine.solve:_crossed_init_held": Plant(lambda: _crossed_init(0), lambda: _crossed_init(1),
                                                    raises=AssertionError),
    "tensor_engine.solve:_derived_propagation": Plant(lambda: _propagation(True), lambda: _propagation(False),
                                                      raises=AssertionError),
    "tensor_engine.solve:_eps_crossovers": Plant(
        lambda: _crossovers(()), lambda: _crossovers((SimpleNamespace(check="premise"),)), raises=AssertionError),
    "tensor_engine.solve:_recording_solves": Plant(lambda: _recording(2), lambda: _recording(0),
                                                   raises=AssertionError),
    "tensor_engine.tp.slices:Slices.per_slice": Plant(
        lambda: _per_slice(torch.tensor([0, 1])), lambda: _per_slice(torch.tensor([[0], [1]])), raises=AssertionError),
}

"""Planted faults of the effective position count's (P_eff) laws and the finite-width sign action's reads."""
from __future__ import annotations

from functools import cache

import numpy as np

from tensor_engine import ADAM, SGD, Mono, derive_for, provenance
from tensor_engine import effective_positions as ep
from tensor_engine import finite_width as fw
from tensor_engine.effective_positions import SIGN_LAW, EffectivePositions, IdScope
from tensor_engine.errors import DerivationError
from tests.plants import Plant, guards
from tests.test_finite_width import SIGN, head, scoped

HALVES = np.full(2, 0.5)
STILL_ROW = [[0.5, 0.5], [0.0, 0.0]]       # one id's successors given, the other's the marginal's remainder
BRACKETED = EffectivePositions(0.015, (SIGN_LAW,), 0.005, (0.01, 0.02), certified=False)
ESTIMATE = EffectivePositions(0.5, (SIGN_LAW,), None, certified=False)     # no certified interval


def _p(p_eff: float = 40.0, bounded: bool = False) -> EffectivePositions:
    return ep.declared(p_eff, "a plant's declared P_eff", bounded=bounded)


@cache
def _derived(optimizer=ADAM, base_uses: int = 200, batch: bool = False):
    """`head` derived; ``batch``: its uses and positions grow with the batch."""
    counts = {"uses": Mono.of(batch=1), "positions": Mono.of(batch=1)} if batch else {}
    return derive_for(head(base_uses, **counts), optimizer)


@cache
def _scoped():
    """`scoped`'s norm case derived, where the collision law's premise holds for W."""
    return derive_for(scoped("norm"), ADAM)


def _at(ids: int) -> EffectivePositions:
    """A P_eff scoped to ``ids`` ids at the norm case's 128 uses per step."""
    return EffectivePositions(0.01, (SIGN_LAW,), scope=IdScope(ids, 128))


def _misses(ids: int, sign: bool = False):
    """`misses` of a P_eff scoped to ``ids`` ids (``sign``: of its `SignAction`) for the norm case's read W."""
    d = _scoped()
    law = fw.SignAction(_at(ids)) if sign else _at(ids)
    return law.misses(d.graph, _op(d, "W"), provenance.zero_set(d))


def _unnormalised(reader: str):
    """`_unnormalised` of a depth stack's final read, read by a normaliser ("norm"), by the head itself ("head"), by
    a normaliser and a second loss ("loss"), by two normalisers ("two"), or by a normaliser of a zero stack, whose eps
    dominates ("zero")."""
    from tensor_engine import Graph
    from tensor_engine.objectives import CROSS_ENTROPY
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    embed = g.linear(g.input("tokens", vocab), d, "embed", zero_init=reader == "zero")
    stack = g.depth_stack(embed, "stack", depth=Mono.of(depth=1))
    stack = g.depth_push(stack, g.linear(g.norm(g.depth_read(stack, "read"), "ln"), d, "W", zero_init=reader == "zero"),
                         "push")
    out = g.depth_read(stack, "read_out")
    g.loss(g.linear(out if reader == "head" else g.norm(out, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    if reader == "loss":
        g.loss(out, CROSS_ENTROPY)
    if reader == "two":
        g.loss(g.linear(g.norm(out, "ln_g"), vocab, "second"), CROSS_ENTROPY)
    return ep._unnormalised(g, out.producer, provenance.zero_params(g, {}))


def _built_at(batch: int) -> None:
    """`require_build` of a read whose uses grow along batch, declared at twice the base batch and measured along
    width at ``batch`` times it."""
    d = derive_for(head(uses=Mono.of(batch=1)), ADAM)
    fw.require_build(fw.declare(d, ADAM, fw.counted(d, {"batch": 2}), damping=0.0), "width", {"batch": batch})


def _op(d, tensor: str = "W1"):
    return next(op for op in d.graph.ops if op.output.name == tensor)


def _checked(base_uses: int):
    """`_check` on W1 along the width, its read traced at ``base_uses`` uses per step."""
    d = _derived(base_uses=base_uses)
    op = _op(d)
    return fw._check(d, op, fw.SignAction(_p()), fw.fan_in(op, d.graph), "width")


def _sign_crossover(axis: str):
    """(W1's hard sign crossover along ``axis``, its fan-in) where its uses grow with the batch."""
    d = _derived(batch=True)
    op = _op(d)
    c = next(c for cs in d.crossovers.values() for c in cs
             if c.tensor == "W1" and c.axis == axis and fw._hard(c, fw.SignAction))
    return c, fw.fan_in(op, d.graph)


def _unread(axis: str):
    c, fan_in = _sign_crossover(axis)
    return fw._unread(c, fw.SignAction(_p()), fan_in)


def _along(axis: str):
    c, fan_in = _sign_crossover(axis)
    return fw._along(c, fw.SignAction(_p()), fan_in)


PLANTS = {
    # ---- effective_positions ---------------------------------------------------------------------------------------
    "tensor_engine.effective_positions:EffectivePositions.__post_init__": guards(
        EffectivePositions, (0.5, (SIGN_LAW,)),
        [(1.5, (SIGN_LAW,)), (0.5, ()), (0.5, (SIGN_LAW,), -1.0), (0.5, (SIGN_LAW,), 0.0, (0.5, 0.2)),
         (0.5, (SIGN_LAW,), None), (0.5, (SIGN_LAW,), 0.0, None, True, None, False, 0.0)]),
    "tensor_engine.effective_positions:EffectivePositions.misses": Plant(lambda: _misses(255), lambda: _misses(256)),
    "tensor_engine.finite_width:require_build": guards(_built_at, (2,), [(1,)], DerivationError),
    "tensor_engine.effective_positions:_unnormalised": tuple(
        Plant(lambda reader=reader: _unnormalised(reader), lambda: _unnormalised("norm"))
        for reader in ("head", "loss", "two", "zero")),
    "tensor_engine.effective_positions:_ids": guards(
        ep._ids, (2, 4, None, 8), [(0, 4, None, 8), (2, 4, None, None), (2, 4, None, 0)]),
    "tensor_engine.effective_positions:_law": guards(ep._law, ([0.4, 0.6], "tokens"), [([0.6, 0.6], "tokens")]),
    "tensor_engine.effective_positions:_psd_root": guards(
        ep._psd_root, (np.eye(2), "cotangent covariance"), [(np.diag([1.0, -1.0]), "cotangent covariance")]),
    "tensor_engine.effective_positions:_symmetric": guards(
        ep._symmetric, (np.eye(2), "gram"), [(np.array([[1.0, 2.0], [0.0, 1.0]]), "gram")]),
    "tensor_engine.effective_positions:_successor_closure": guards(
        ep._successor_closure, (1, 4, HALVES, [0.5, 0.5], STILL_ROW, "law"),
        [(1, 4, HALVES, None, STILL_ROW, "law"),                                   # no marginal for the tail
         (1, 4, HALVES, [0.5, 0.5], [[1.0, 0.0, 0.0]], "law"),                     # shape
         (1, 4, np.full(200, 1 / 200), [0.5, 0.5], np.full((200, 2), 0.5), "law"),  # head past the budget
         (1, 4, HALVES, [0.5, 0.5], [[0.6, 0.6], [0.0, 0.0]], "law"),              # a row not a law
         (1, 4, HALVES, [0.9, 0.1], [[0.0, 1.0], [0.0, 0.0]], "law")]),            # above the marginal
    "tensor_engine.effective_positions:collisions": Plant(
        lambda: ep.collisions(1, 2, vocab=2, targets=[1.0]), lambda: ep.collisions(1, 2, vocab=2), raises=ValueError),
    "tensor_engine.effective_positions:declared": guards(
        ep.declared, (40.0, "law"), [(0.5, "law"), (40.0, " ")]),
    "tensor_engine.effective_positions:from_kernels": (
        *guards(ep.from_kernels, (np.eye(3), np.ones((3, 2))),
                [(np.eye(3), np.ones((4, 2))), ([[1.0, 2.0], [0.0, 1.0]], np.ones((2, 1))),
                 (np.eye(3), np.zeros((3, 2)))]),
        Plant(lambda: ep.from_kernels(np.eye(3), np.ones((3, 2)), coordinates=1),
              lambda: ep.from_kernels(np.ones((3, 3)), np.ones((3, 2)), coordinates=2), raises=ValueError),
        Plant(lambda: ep.from_kernels(np.eye(4), np.ones((4, 2)), coordinates=4),           # at the 1/n floor
              lambda: ep.from_kernels(np.ones((4, 4)), np.ones((4, 2)), coordinates=4), raises=ValueError)),
    "tensor_engine.effective_positions:gaussian": guards(
        ep.gaussian, (np.eye(2),), [(np.zeros((2, 2)),), (np.eye(2), np.zeros((2, 2)))]),
    # ---- finite_width ----------------------------------------------------------------------------------------------
    "tensor_engine.finite_width:SignAction.__post_init__": guards(fw.SignAction, (_p(),), [(_p(), -1.0)]),
    "tensor_engine.finite_width:SignAction.ends": Plant(lambda: fw.SignAction(ESTIMATE).ends,
                                                        lambda: fw.SignAction(BRACKETED).ends, raises=ValueError),
    "tensor_engine.finite_width:SignAction.own": Plant(lambda: fw.SignAction(BRACKETED).own,
                                                       lambda: fw.SignAction(_p()).own, raises=ValueError),
    "tensor_engine.finite_width:SignAction.misses": Plant(lambda: _misses(255, sign=True),
                                                          lambda: _misses(256, sign=True)),
    "tensor_engine.finite_width:_laws": tuple(
        Plant(fault, lambda: fw._laws(_derived(), ADAM, _p(), SIGN), raises=DerivationError) for fault in (
            lambda: fw._laws(_derived(), ADAM, _p(201.0, bounded=True), SIGN),     # P_eff above its law's bound
            lambda: fw._laws(_derived(), ADAM, {"x": _p()}, SIGN),                 # a name no use with a law has
            lambda: fw._laws(_derived(SGD), SGD, _p(), {}))),                      # no use has a law
    "tensor_engine.finite_width:_check": Plant(lambda: _checked(1), lambda: _checked(200), raises=DerivationError),
    "tensor_engine.finite_width:_unread": Plant(lambda: _unread("batch"), lambda: _unread("width")),
    "tensor_engine.finite_width:_along": Plant(lambda: _along("batch"), lambda: _along("width")),
}

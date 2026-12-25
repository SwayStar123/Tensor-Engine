"""Planted faults of the effective position count's (P_eff) laws and the finite-width sign action's reads."""
from __future__ import annotations

from dataclasses import replace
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


def _misses(ids: int):
    """`misses` of a P_eff scoped to ``ids`` ids for the norm case's read W."""
    d = _scoped()
    return _at(ids).misses(d.graph, _op(d, "W"), provenance.zero_set(d))


def _says(reason: str):
    """A `fired` reading of a reason: whether it says ``reason`` (None: no reason)."""
    return lambda why: why is not None and reason in why


def UNSAID(why) -> bool:
    return why is None


def _row_only(tensor: str):
    """`misses` of a P_eff covering a read's own row only, for the norm case's read ``tensor``."""
    d = _scoped()
    law = EffectivePositions(0.01, (SIGN_LAW,), own_row=False)
    return law.misses(d.graph, _op(d, tensor), provenance.zero_set(d))


def _bare_reader(reader: str):
    """`_bare_reader` of a depth stack's final read, read by a normaliser ("norm"), by the head itself ("head"), by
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
    return ep._bare_reader(g, out.producer, provenance.zero_params(g, {}))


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


def _unread(axis: str, built: tuple = (), fan_in_size: Mono | None = None, **changes):
    """`_unread` of W1's sign crossover along ``axis`` with ``changes``, its fan-in scaling as ``fan_in_size``."""
    c, fan_in = _sign_crossover(axis)
    if fan_in_size is not None:
        fan_in = replace(fan_in, size=fan_in_size)
    return fw._unread(replace(c, **changes), fw.SignAction(replace(_p(), built=built)), fan_in)


def _unread_as(reason: str, **fault) -> Plant:
    """W1's width crossover with ``fault``, unread for ``reason``; the clean case reads it."""
    return Plant(lambda: _unread("width", **fault), lambda: _unread("width"), fired=_says(reason), silent=UNSAID)


NOT_CHECKS = {
    "tensor_engine.finite_width:SignAction.misses": "`EffectivePositions.misses` of its positions decides",
    "tensor_engine.finite_width:_along": "`_unread` decides; it words the reason",
}

PLANTS = {
    # ---- effective_positions ---------------------------------------------------------------------------------------
    "tensor_engine.effective_positions:EffectivePositions.__post_init__": guards(
        EffectivePositions, (0.5, (SIGN_LAW,)),
        [(1.5, (SIGN_LAW,)), (0.5, ()), (0.5, (SIGN_LAW,), -1.0), (0.5, (SIGN_LAW,), 0.0, (0.5, 0.2)),
         (0.5, (SIGN_LAW,), None), (0.5, (SIGN_LAW,), 0.0, None, True, None, False, 0.0)]),
    "tensor_engine.effective_positions:EffectivePositions.misses": (
        Plant(lambda: _misses(255), lambda: _misses(256)),
        # W is read by the head, embed by one normaliser
        Plant(lambda: _row_only("W"), lambda: _row_only("embed"),
              fired=_says("not by one normaliser alone"), silent=UNSAID)),
    "tensor_engine.effective_positions:_bare_reader": tuple(
        Plant(lambda reader=reader: _bare_reader(reader), lambda: _bare_reader("norm"))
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
        lambda: ep.collisions(1, 2, vocab=2, targets=[1.0]), lambda: ep.collisions(1, 2, vocab=2, targets=[0.5, 0.5]),
        raises=ValueError),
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
    # P_eff above its law's bound of 200 uses; a name no use with a law has; no use has a law
    "tensor_engine.finite_width:_laws": (
        *guards(lambda p_eff: fw._laws(_derived(), ADAM, _p(p_eff, bounded=True), SIGN), (200.0,), [(201.0,)],
                DerivationError),
        *guards(lambda declared, optimizer=ADAM, options=SIGN: fw._laws(_derived(optimizer), optimizer, declared,
                                                                        options),
                (_p(),), [({"x": _p()},), (_p(), SGD, {})], DerivationError)),
    "tensor_engine.finite_width:_check": Plant(lambda: _checked(1), lambda: _checked(200), raises=DerivationError),
    # a count moving along the axis; a law whose counts move along it
    "tensor_engine.finite_width:_unread": (
        Plant(lambda: _unread("batch"), lambda: _unread("width")),
        Plant(lambda: _unread("width", (("width", 1.0),)), lambda: _unread("width", (("batch", 1.0),))),
        # the law's build holds heads, which the fan-in moves along, off the base
        Plant(lambda: _unread("width", (("heads", 2.0),), Mono.of(width=1, heads=1)),
              lambda: _unread("width", (("heads", 1.0),), Mono.of(width=1, heads=1)),
              fired=_says("holds off the base"), silent=UNSAID),
        _unread_as("holds below", holds="below"),
        _unread_as("bounds step one only", regime="step one"),
        _unread_as("reads alignment at 1", unit=("alignment",)),
        _unread_as("fan-in is fixed", fan_in_size=Mono())),
}

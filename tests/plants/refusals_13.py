"""Planted faults of the effective position count's (P_eff) laws and the finite-width sign action's reads."""
from __future__ import annotations

from fractions import Fraction
from functools import cache

import numpy as np

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, provenance
from tensor_engine.exponents import ONE
from tensor_engine.assumptions import DataLaw
from tensor_engine import effective_positions as ep
from tensor_engine import finite_width as fw
from tensor_engine.effective_positions import SIGN_LAW, EffectivePositions, IdScope
from tensor_engine.errors import DerivationError
from tensor_engine.param_geometry import UNRECORDED, Share
from tests.plants import Plant, guards
from tests.test_finite_width import SIGN, head, scoped

HALVES = np.full(2, 0.5)
STILL_ROW = [[0.5, 0.5], [0.0, 0.0]]       # one id's successors given, the other's the marginal's remainder
BRACKETED = EffectivePositions(0.015, (SIGN_LAW,), 0.005, (0.01, 0.02), certified=False)
ESTIMATE = EffectivePositions(0.5, (SIGN_LAW,), None, certified=False)     # no certified interval
SPHERED = EffectivePositions(0.25, (SIGN_LAW,), 0.25, (0.0, 0.5), certified=False, sphere=True)  # its upper end alone
CONDITIONED = EffectivePositions(0.5, (SIGN_LAW,), conditional=EffectivePositions(0.5, (SIGN_LAW,)))


def _p(p_eff: float = 40.0, bounded: bool = False) -> EffectivePositions:
    return ep.declared(p_eff, "a plant's declared P_eff", bounded=bounded)


@cache
def _derived(optimizer=ADAM, base_uses: int = 200, batch: bool = False):
    """`head` derived; ``batch``: its uses and positions grow with the batch."""
    counts = {"uses": Mono.of(batch=1), "positions": Mono.of(batch=1)} if batch else {}
    return derive_for(head(base_uses, **counts), optimizer)


@cache
def _scoped():
    """`scoped`'s raw case derived, where the collision law's premise holds for W at every width."""
    return derive_for(scoped("raw"), ADAM)


def _at(ids: int) -> EffectivePositions:
    """A P_eff scoped to ``ids`` ids at the raw case's 128 uses per step."""
    return EffectivePositions(0.01, (SIGN_LAW,), scope=IdScope(ids, 128))


def _misses(ids: int, sign: bool = False):
    """`misses` of a P_eff scoped to ``ids`` ids (``sign``: of its `SignAction`) for the raw case's read W."""
    d = _scoped()
    law = fw.SignAction(_at(ids)) if sign else _at(ids)
    return law.misses(d.graph, _op(d, "W"), provenance.zero_set(d))


def _per_use(case: str):
    """`misses` of the distinct-id law at W's traced uses per step in `scoped`'s ``case``."""
    d = derive_for(scoped(case), ADAM)
    uses = 256 if case == "heads table" else 128
    law = EffectivePositions(1 / uses, (SIGN_LAW,), scope=IdScope(256, uses), bounded=True)
    return law.misses(d.graph, _op(d, "W"), provenance.zero_set(d))


def _declared_at(case: str):
    """`misses` of a declared (unscoped) P_eff at W in `scoped`'s ``case``."""
    d = derive_for(scoped(case), ADAM)
    return ep.declared(2.0, "T").misses(d.graph, _op(d, "W"), provenance.zero_set(d))


def _past_at(case: str, limit: bool):
    """`_past` at W in `scoped`'s ``case`` for a ``limit`` law or not."""
    d = derive_for(scoped(case), ADAM)
    return ep._past(ep._curved(d.graph, _op(d, "W"), provenance.zero_set(d)), limit)


def _normed(constant: float, eps: float = 1e-5):
    """A layer norm's op (its ones gain, floor ``eps``) times the fixed ``constant``, on dense features (not derived: at
    0 every read after it has a zero gradient, `onset.DegenerateInit`)."""
    g = Graph()
    return g.norm(g.input("x", g.dim("d", width=1, base_size=32), encoding="dense"), "ln", kind="layer",
                  constant_gain=constant, eps=eps).producer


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


@cache
def _dense(act: str | None, dropout: bool = False):
    """dense x (32) -> ``act`` (None: none; "gain": times a position embedding's row; "table": times a fixed
    per-position table; "linear": tanh of a random linear map; "expand": times a dense per-position scalar copied across
    x's coordinates; "heads": a dense per-position gain on a heads axis (base 1) copied across a width axis, times dense
    features over both, regrouped to one axis; "mix": a position-wise mix of dense values (4 x 32) by dense weights (4);
    "regroup": dense (4 heads x 8) regrouped to 32; "split": x split into 4 heads of width / heads each ("split_heads":
    W read over width / heads, broadcast on heads); "shrink": a dense per-position gain over width / heads copied across
    4 heads, times dense features over both, regrouped to 32; "spread": a dense per-position gain over width copied
    across 4 copies growing with width, times dense features over both, regrouped; "duplicated": x copied into 2 fixed
    heads, W read over width at each; "rescaled": dense 2 fixed heads, the second doubled (slice, scale, concat), W read
    over width at each; "tabled_heads": the same by a fixed per-head table; "layernorm": a layer norm with its ones
    gain; "scalar": times a one-entry gain drawn at random; "twice": times that gain twice; "drawn": times a gain over
    width drawn at random) -> W (width) -> (``dropout``) -> head, 128 uses per step (times W's broadcast heads),
    derived."""
    g = Graph()
    d = g.dim("d", width=1, base_size=32)
    x = g.input("x", d, encoding="dense")
    if act == "gain":
        x = g.mul(x, g.linear(g.input("pos", g.dim("seq", base_size=16), encoding="position_index"), d, "pos_embed",
                              base_uses=128), "gained")
    elif act == "table":
        x = g.scale(x, ONE, "tabled")
        x.producer.attrs["table_value"] = [[[1.0], [2.0]]]      # a fixed per-position gain over 2 positions
    elif act == "expand":
        gain = g.expand(g.input("s", g.dim("one", base_size=1), encoding="dense"), (d,), "copied", new=())
        x = g.mul(gain, x, "gained")
    elif act == "heads":
        hh, w = g.dim("hh", heads=1, base_size=1), g.dim("w", width=1, base_size=32)
        gain = g.expand(g.input("s", hh, encoding="dense"), (hh, w), "copied", new=(1,))
        x = g.reshape(g.mul(gain, g.input("v", (hh, w), encoding="dense"), "gained"),
                      (g.dim("hw", heads=1, width=1, base_size=32),), "regrouped")
    elif act == "mix":
        k = g.dim("k", base_size=4)
        x = g.mix(g.input("w", k, encoding="dense"), g.input("v", (k, d), encoding="dense"), k, "mixed")
    elif act == "regroup":
        heads = g.input("heads", (g.dim("h", base_size=4), g.dim("dh", width=1, base_size=8)), encoding="dense")
        x = g.reshape(heads, (d,), "regrouped")
    elif act in ("split", "split_heads"):
        x = g.reshape(x, (g.dim("h", heads=1, base_size=4), g.dim("dh", width=1, heads=-1, base_size=8)), "split")
    elif act == "shrink":
        h, dh = g.dim("h", heads=1, base_size=4), g.dim("dh", width=1, heads=-1, base_size=8)
        gain = g.expand(g.input("s", dh, encoding="dense"), (h, dh), "copied", new=(0,))
        x = g.reshape(g.mul(gain, g.input("v", (h, dh), encoding="dense"), "gained"), (d,), "regrouped")
    elif act == "spread":
        h, w = g.dim("h", width=1, base_size=4), g.dim("w", width=1, base_size=8)
        gain = g.expand(g.input("s", w, encoding="dense"), (h, w), "copied", new=(0,))
        x = g.reshape(g.mul(gain, g.input("v", (h, w), encoding="dense"), "gained"),
                      (g.dim("hw", width=2, base_size=32),), "regrouped")
    elif act == "tabled_heads":
        x = g.scale(g.input("hx", (g.dim("h", base_size=2), d), encoding="dense"), ONE, "tabled")
        x.producer.attrs.update(table_value=[[1.0], [2.0]], table_rows=1)     # per head, the same at every position
    elif act == "rescaled":
        hx = g.input("hx", (g.dim("h", base_size=2), d), encoding="dense")
        first = g.slice(hx, (g.dim("h0", base_size=1), d), "head0", select={0: (Fraction(0), Fraction(1, 2))})
        second = g.slice(hx, (g.dim("h1", base_size=1), d), "head1", select={0: (Fraction(1, 2), Fraction(1))})
        x = g.concat([first, g.scale(second, None, "doubled", base_factor=2.0)], (g.dim("hh", base_size=2), d),
                     "joined")
    elif act == "duplicated":
        x = g.expand(x, (g.dim("h", base_size=2), d), "copied", new=(0,))
    elif act == "layernorm":
        x = g.norm(x, "ln", kind="layer")
    elif act == "scalar":
        x = g.gain(x, "scaled", ())
        g.params["scaled"].init_law = "normal"
    elif act == "twice":
        x = g.gain(g.gain(x, "scaled", ()), "again", (), param_name="scaled")
        g.params["scaled"].init_law = "normal"
    elif act == "drawn":
        x = g.gain(x, "drawn", (d,))
        g.params["drawn"].init_law = "normal"
    elif act == "linear":
        x = g.act(g.linear(x, g.dim("h", width=1, base_size=32), "W_in", base_uses=128), "tanh", "act")
    elif act is not None:
        x = g.act(x, act, "act")
    over = {"duplicated": (d,), "rescaled": (d,), "tabled_heads": (d,), "split_heads": x.dims[1:]}.get(act)
    h = g.linear(x, g.dim("ff", width=1, base_size=64), "W", base_uses=128, over=over)
    h = g.dropout(h, name="drop") if dropout else h
    g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=128))
    return derive_for(g, ADAM)


def _downstream(dropout: bool):
    d = _dense(None, dropout)
    return ep._downstream(d.graph, _op(d, "W"))


def _refused(d):
    return ep.refused(d.graph, _op(d, "W"), provenance.zero_set(d))


HALF = Share(ONE, Fraction(1, 2))     # a member at half exposure, the same along the ray


def _of_read(tokens: int, cotangents=None, skewed: bool = False, concentrated: bool = False,
             share: Share | None = None):
    """The norm case's read W at its member's ``share`` (None: dense) under ``tokens`` uniform token probabilities (its
    lookup has 256 ids), a ``skewed`` target law (else uniform), the declared ``cotangents`` and W's Gram declared
    ``concentrated``."""
    d = _scoped()
    targets = (0.7, 0.1, 0.1, 0.1) if skewed else None
    law = DataLaw(tokens=(1 / tokens,) * tokens, targets=targets, tokens_of="ids", concentrated=("W",) * concentrated)
    return ep.of_read(d.graph, _op(d, "W"), provenance.zero_set(d), 128, share, law, cotangents)


PLANTS = {
    # ---- effective_positions ---------------------------------------------------------------------------------------
    "tensor_engine.effective_positions:EffectivePositions.__post_init__": guards(
        EffectivePositions, (0.5, (SIGN_LAW,)),
        [(1.5, (SIGN_LAW,)), (0.5, ()), (0.5, (SIGN_LAW,), -1.0), (0.5, (SIGN_LAW,), 0.0, (0.5, 0.2)),
         (0.5, (SIGN_LAW,), None), (0.5, (SIGN_LAW,), 0.0, None, True, None, False, 0.0),
         (0.5, (SIGN_LAW,), 0.0, None, True, None, False, 1.0, CONDITIONED),       # a conditional's own conditional
         (0.5, (SIGN_LAW,), 0.0, None, True, None, False, 1.0, None, True),       # a certified limit
         (0.5, (SIGN_LAW,), 0.1, (0.4, 0.6), False, None, False, 1.0, None, False, True),   # an unproved lower end
         (0.5, (SIGN_LAW,), 0.0, (0.0, 0.5), True, None, False, 1.0, None, False, True),   # a certified sphere
         (0.5, (SIGN_LAW,), 0.1, None, False, None, False, 1.0, None, False, True)]),      # a sphere with no bracket
    # faults: a P_eff for 255 ids, for a table over 2 heads W reads at each (2 uses per id), a certified one past a
    # norm (Gaussian only in the width limit); clean: 256 ids on the raw table, one use each
    "tensor_engine.effective_positions:EffectivePositions.misses": (
        Plant(lambda: _misses(255), lambda: _misses(256)),
        Plant(lambda: _per_use("heads table"), lambda: _per_use("raw")),
        Plant(lambda: _per_use("norm"), lambda: _per_use("raw")),
        Plant(lambda: _declared_at("norm"), lambda: _declared_at("raw")),           # unscoped: past a norm
        Plant(lambda: _declared_at("dense"), lambda: _declared_at("raw"))),          # past a norm of dense data
    # faults: past a norm (Gaussian in the width limit, a limit law then passing), of dense data (not Gaussian even
    # there); clean: on the raw table
    "tensor_engine.effective_positions:_past": (
        Plant(lambda: _past_at("norm", False), lambda: _past_at("raw", False)),
        Plant(lambda: _past_at("dense", True), lambda: _past_at("norm", True))),
    # faults: a read of gelu (a mean every use shares) of dense data, of a lookup's ids, of dense data times a position
    # embedding's row, a fixed per-position table, a dense per-position scalar copied across its coordinates, a gain
    # on a heads axis copied across a width axis or over width / heads copied across heads, a mix weighting dense
    # values by dense weights over 4, of tanh of a random linear map of it, of x copied into fixed heads W reads at
    # each (duplicated uses), of fixed heads the graph scales unevenly (a join, a table), of a gain over width drawn
    # at random; clean: of dense data itself
    "tensor_engine.effective_positions:refused": tuple(
        Plant(lambda d=d: _refused(d()), lambda: _refused(_dense(None)))
        for d in (lambda: _dense("gelu"), _scoped, lambda: _dense("gain"), lambda: _dense("table"),
                  lambda: _dense("expand"), lambda: _dense("heads"), lambda: _dense("shrink"),
                  lambda: _dense("linear"), lambda: _dense("mix"), lambda: _dense("duplicated"),
                  lambda: _dense("rescaled"), lambda: _dense("tabled_heads"), lambda: _dense("drawn"))),
    # faults: a join of a doubled head beside another, a fixed per-head table, a matrix's read, a gain over width drawn
    # at random, a one-entry random gain read twice, a ones gain set to zero; clean: a split reshape (one input), a
    # product whose axes all link, a layer norm's ones gain, a one-entry gain drawn at random
    "tensor_engine.effective_positions:_rescales": tuple(
        Plant(lambda f=f: ep._rescales(f(), frozenset()), lambda c=c: ep._rescales(c(), frozenset()))
        for f, c in ((lambda: _op(_dense("rescaled"), "joined"), lambda: _op(_dense("split"), "split")),
                     (lambda: _op(_dense("tabled_heads"), "tabled"), lambda: _op(_dense("heads"), "gained")),
                     (lambda: _op(_dense(None), "W"), lambda: _op(_dense("layernorm"), "ln")),
                     (lambda: _op(_dense("drawn"), "drawn"), lambda: _op(_dense("scalar"), "scaled")),
                     (lambda: _op(_dense("twice"), "again"), lambda: _op(_dense("scalar"), "scaled")))) + (
        Plant(lambda: ep._rescales(_op(_dense("layernorm"), "ln"), frozenset({"ln"})),       # its gain set to zero
              lambda: ep._rescales(_op(_dense("layernorm"), "ln"), frozenset())),
        Plant(lambda: ep._rescales(_normed(0.0), frozenset()), lambda: ep._rescales(_normed(1.0), frozenset())),
        Plant(lambda: ep._rescales(_normed(0.0, eps=0.0), frozenset()),          # unfloored: 0 wherever finite
              lambda: ep._rescales(_normed(1.0, eps=0.0), frozenset()))),
    # fault: fresh randomness (dropout) downstream of W; clean: nothing between W and the head
    "tensor_engine.effective_positions:_downstream": Plant(lambda: _downstream(True), lambda: _downstream(False)),
    # faults: a token law over 128 ids for a lookup of 256, a declared cotangent law the engine has no closure for,
    # isotropy declared against a skewed target law, a Gram concentration declared on the lookup read or on it as a
    # routed member, an unrecorded share; clean: over 256, undeclared
    "tensor_engine.effective_positions:of_read": guards(_of_read, (256,), {
        (128,): DerivationError, (256, SIGN_LAW): ValueError, (256, ep.ISOTROPIC_COTANGENTS, True): DerivationError,
        (256, None, False, True): DerivationError, (256, None, False, True, HALF): DerivationError,
        (256, None, False, False, UNRECORDED): ValueError}),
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
    "tensor_engine.finite_width:SignAction.ends": (
        Plant(lambda: fw.SignAction(ESTIMATE).ends, lambda: fw.SignAction(BRACKETED).ends, raises=ValueError),
        Plant(lambda: fw.SignAction(SPHERED).ends, lambda: fw.SignAction(BRACKETED).ends, raises=ValueError)),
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

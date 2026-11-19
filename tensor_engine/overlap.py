"""Overlaps read through exact carries (`Primitive.overlap_carry`): P36's score-value covariance of an average
(claims.attention_score_scale_moment) and the Gram behind a self-contraction's off-diagonal scores
(claims.keymask_hidden_diagonal) are read only where every op from the shared input declares that it carries the
input's values and positions exactly; an op that declares nothing refuses, and the read stays stated."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from fractions import Fraction

from .exponents import ONE, Mono
from .graph import DENSE, Op, Tensor, total_size
from .param_geometry import LOOKUP_ENCODINGS


class Role(Enum):
    SAME = auto()       # the input's values, at the same positions and coordinates
    LOOKUP = auto()     # ids in: one fresh i.i.d. Gaussian row per id, over every output coordinate
    NORM = auto()       # each position renormalised exactly over ``axes`` (output axes), every other coordinate alone
    MAP = auto()        # a fresh i.i.d. Gaussian matrix over input ``axes``; output axis k keeps input axis kept[k]
    QUERIES = auto()    # inner products over input ``axes``, this input at the query positions, free axes in place
    KEYS = auto()       # the same, this input at the key positions
    ROWS = auto()       # each query's row normalised over its keys, positions and axes kept
    WEIGHTS = auto()    # an average's weights over (query, key) pairs
    VALUES = auto()     # the values it averages at the key positions, the weights' axes a prefix of theirs


@dataclass(frozen=True)
class Carry:
    role: Role
    axes: tuple[int, ...] = ()
    kept: tuple[int | None, ...] = ()   # MAP: per output axis, the input axis it keeps (None: a new coordinate)


def _declared(op: Op) -> tuple[Carry, ...] | None:
    """Every input's carry, None where one is undeclared."""
    from .primitives import of
    carries = tuple(of(op).overlap_carry(op, i) for i in range(len(op.inputs)))
    return None if not carries or None in carries else carries


def through(t: Tensor) -> Tensor:
    """``t`` followed back through the ops returning their one input unchanged."""
    while t.producer is not None and _declared(t.producer) == (Carry(Role.SAME),):
        t = t.producer.inputs[0]
    return t


def producer(t: Tensor, *roles: Role) -> tuple[Op, tuple[Carry, ...]] | None:
    """The op behind ``t`` (past `through`) with its carries, None unless it declares exactly ``roles``."""
    op = through(t).producer
    carries = None if op is None else _declared(op)
    return None if carries is None or tuple(c.role for c in carries) != roles else (op, carries)


def _positional(op: Op) -> bool:
    """Whether ``op`` returns its one input's positions unchanged."""
    carries = _declared(op)
    positional = (Role.SAME, Role.NORM, Role.MAP, Role.LOOKUP)
    return carries is not None and len(carries) == 1 and carries[0].role in positional


def positions(t: Tensor) -> Tensor:
    """``t`` followed back through `_positional` ops: two tensors with one source index the same positions."""
    while t.producer is not None and _positional(t.producer):
        t = t.producer.inputs[0]
    return t


def contracted(pairs: Op) -> tuple | None:
    """The dims a pairwise contraction (`Role` QUERIES, KEYS) sums over, as its operand 0 names them; None where a map
    behind operand 0 keeps one of them (a coordinate of the map's input, not a fresh one)."""
    a = pairs.inputs[0]
    queries, _ = _declared(pairs)
    mapped = producer(a, Role.MAP)
    if mapped is not None and any(mapped[1][0].kept[i] is not None for i in queries.axes):
        return None
    return tuple(a.dims[i] for i in queries.axes)


def _collision(ids: Tensor) -> Mono | None:
    """The chance two positions hold one id (`LookupLaw.collision`; None: never, position indices)."""
    collision = LOOKUP_ENCODINGS[ids.encoding].collision
    return None if collision is None else collision(ids.size)


def _lookup(ids: Tensor, contracted: tuple) -> Mono | None:
    """P^1/2 of a fresh lookup's normed rows: P ~ max(pi, 1 / |contracted|) (p36 3(b)), pi the chance two positions hold
    one id (`LookupLaw.collision`); None where the two are not ordered on every ray."""
    rows, collision = -total_size(contracted), _collision(ids)
    p = rows if collision is None else collision
    if rows.le(p):
        return p * Fraction(1, 2)
    return rows * Fraction(1, 2) if p.le(rows) else None


def gram(t: Tensor, contracted: tuple) -> Mono | None:
    """The exponent of P^1/2, P = max(E[C^2], 1 / |contracted|) for C the normalised Gram across positions of ``t``'s
    rows over ``contracted``: a fresh lookup's rows (`_lookup`); a dense input of fixed size through fresh maps, of
    fixed rank, Theta(1); None otherwise."""
    if (looked := producer(t, Role.LOOKUP)) is not None:
        return _lookup(looked[0].inputs[0], contracted)
    while (mapped := producer(t, Role.MAP)) is not None:
        t = mapped[0].inputs[0]
    t = through(t)
    fixed = t.producer is None and t.encoding == DENSE and not any(t.size.get(axis) > 0 for axis in t.size.axes)
    return ONE if fixed else None


def _shared_input(op: Op) -> tuple[Tensor, tuple] | None:
    """The average ``op``'s certified shared input H and contracted coordinates: its weights a row-normalised pairwise
    contraction of two fresh maps of H, its values a third (distinct parameters, the same contracted coordinates, every
    kept coordinate in place), H normed exactly over those coordinates, every op from H's Gram source declared; None
    otherwise."""
    if (carries := _declared(op)) is None or tuple(c.role for c in carries) != (Role.WEIGHTS, Role.VALUES):
        return None
    rows = producer(op.inputs[0], Role.ROWS)
    scores = None if rows is None else producer(rows[0].inputs[0], Role.QUERIES, Role.KEYS)
    if scores is None:
        return None
    pairs, _ = scores
    maps = [producer(t, Role.MAP) for t in (*pairs.inputs, op.inputs[1])]
    if None in maps or len({id(m.param) for m, _ in maps}) != 3 or len({c for _, (c,) in maps}) != 1:
        return None
    (carry,) = maps[0][1]
    if contracted(pairs) is None:
        return None
    norms = [producer(m.inputs[0], Role.NORM) for m, _ in maps]
    if None in norms or len({id(n) for n, _ in norms}) != 1:
        return None
    norm, (normed,) = norms[0]
    if set(normed.axes) != set(carry.axes):
        return None                         # P36's |h|^2 = n holds over the contracted coordinates only
    return norm.inputs[0], tuple(norm.output.dims[a] for a in carry.axes)


def overlap(op: Op) -> Mono | None:
    """P^1/2 of the certified shared input's Gram, absent where its law is underived.

    This certifies the Gram only; the exact-output comparison also assumes `GAUSSIAN_SCORE_MOMENT_REGIME`.
    """
    shared = _shared_input(op)
    return None if shared is None else gram(*shared)


def mean_collision(op: Op) -> Mono | None:
    """The mean-square collision floor pi in m = w^T C w, through the same exact carries as P."""
    shared = _shared_input(op)
    looked = None if shared is None else producer(shared[0], Role.LOOKUP)
    return None if looked is None else _collision(looked[0].inputs[0])

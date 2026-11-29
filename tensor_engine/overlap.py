"""P36's overlap (claims.attention_score_scale_moment) on an allow-list: an average's score-value covariance is read only
where every op on every path from its shared input to its output declares, per primitive, that it carries the input's
values and positions exactly (`Primitive.overlap_carry`); an op that declares nothing refuses, and the coherent read
stays stated."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from fractions import Fraction

from .exponents import ONE, Mono
from .graph import DENSE, Op, Tensor, total_size
from .param_geometry import LOOKUP_ENCODINGS, lookup_ids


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


def _through(t: Tensor) -> Tensor:
    """``t`` followed back through the ops returning their one input unchanged."""
    while t.producer is not None and _declared(t.producer) == (Carry(Role.SAME),):
        t = t.producer.inputs[0]
    return t


def _producer(t: Tensor, *roles: Role) -> tuple[Op, tuple[Carry, ...]] | None:
    """The op behind ``t`` (past `_through`) with its carries, None unless it declares exactly ``roles``."""
    op = _through(t).producer
    carries = None if op is None else _declared(op)
    return None if carries is None or tuple(c.role for c in carries) != roles else (op, carries)


def _lookup(ids: Tensor, contracted: tuple) -> Mono | None:
    """P^1/2 of a fresh lookup's normed rows: P ~ max(pi, 1 / |contracted|) (p36 3(b)), pi the chance two positions hold
    one id (`LookupLaw.collision`); None where the two are not ordered on every ray."""
    collision = LOOKUP_ENCODINGS[ids.encoding].collision
    rows = -total_size(contracted)
    p = rows if collision is None else collision(lookup_ids(ids))
    if rows.le(p):
        return p * Fraction(1, 2)
    return rows * Fraction(1, 2) if p.le(rows) else None


def _gram(t: Tensor, contracted: tuple) -> Mono | None:
    """The exponent of P^1/2 of the normed input's Gram over ``contracted``: a fresh lookup's rows (`_lookup`); a dense
    input of fixed size through fresh maps, of fixed rank, Theta(1); None otherwise."""
    if (looked := _producer(t, Role.LOOKUP)) is not None:
        return _lookup(looked[0].inputs[0], contracted)
    while (mapped := _producer(t, Role.MAP)) is not None:
        t = mapped[0].inputs[0]
    t = _through(t)
    fixed = t.producer is None and t.encoding == DENSE and not any(t.size.get(axis) > 0 for axis in t.size.axes)
    return ONE if fixed else None


def _shared_input(op: Op) -> tuple[Tensor, tuple] | None:
    """The average ``op``'s certified shared input H and contracted coordinates: its weights a row-normalised pairwise
    contraction of two fresh maps of H, its values a third (distinct parameters, the same contracted coordinates, every
    kept coordinate in place), H normed exactly over those coordinates, every op from H's Gram source declared; None
    otherwise."""
    if (carries := _declared(op)) is None or tuple(c.role for c in carries) != (Role.WEIGHTS, Role.VALUES):
        return None
    rows = _producer(op.inputs[0], Role.ROWS)
    scores = None if rows is None else _producer(rows[0].inputs[0], Role.QUERIES, Role.KEYS)
    if scores is None:
        return None
    pairs, (queries, _) = scores
    maps = [_producer(t, Role.MAP) for t in (*pairs.inputs, op.inputs[1])]
    if None in maps or len({id(m.param) for m, _ in maps}) != 3 or len({c for _, (c,) in maps}) != 1:
        return None
    (carry,) = maps[0][1]
    if any(carry.kept[a] is not None for a in queries.axes):
        return None                         # the pairs contract a coordinate of H the maps keep
    norms = [_producer(m.inputs[0], Role.NORM) for m, _ in maps]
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
    return None if shared is None else _gram(*shared)


def mean_collision(op: Op) -> Mono | None:
    """The mean-square collision floor pi in m = w^T C w, through the same exact carries as P."""
    shared = _shared_input(op)
    looked = None if shared is None else _producer(shared[0], Role.LOOKUP)
    if looked is None:
        return None
    ids = looked[0].inputs[0]
    collision = LOOKUP_ENCODINGS[ids.encoding].collision
    return None if collision is None else collision(lookup_ids(ids))

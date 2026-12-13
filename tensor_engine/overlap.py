"""Overlaps read through exact carries (`Primitive.overlap_carry`): P36's score-value covariance of an average
(claims.attention_score_scale_moment) and the Gram behind a self-contraction's off-diagonal scores
(claims.keymask_hidden_diagonal) are read only where every op from the shared input declares that it carries the
input's values and positions exactly; an op that declares nothing refuses, and the read stays stated. The average's
read is decided in the core from the carries `fields` writes (`Core/Overlap.lean`); the self-contraction's Gram by
`gram` here."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from fractions import Fraction

from . import core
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
    """The dims a pairwise contraction (declaring `Role` QUERIES, KEYS) sums over, as its operand 0 names them; None
    where a map behind operand 0 keeps one of them (a coordinate of the map's input, not a fresh one)."""
    a = pairs.inputs[0]
    queries, _ = _declared(pairs)
    mapped = producer(a, Role.MAP)
    if mapped is not None and any(mapped[1][0].kept[i] is not None for i in queries.axes):
        return None
    return tuple(a.dims[i] for i in queries.axes)


def _collision(ids: Tensor) -> Mono | None:
    """The chance two positions hold one id (`LookupLaw.collision`; None: never, position indices)."""
    collision = LOOKUP_ENCODINGS[ids.encoding].collision
    return None if collision is None else collision(lookup_ids(ids))


def _lookup(ids: Tensor, over: tuple) -> Mono | None:
    """P^1/2 of a fresh lookup's normed rows: P ~ max(pi, 1 / |over|) (p36 3(b)), pi the chance two positions hold
    one id (`LookupLaw.collision`); None where the two are not ordered on every ray."""
    rows, collision = -total_size(over), _collision(ids)
    p = rows if collision is None else collision
    if rows.le(p):
        return p * Fraction(1, 2)
    return rows * Fraction(1, 2) if p.le(rows) else None


def _fixed(t: Tensor) -> bool:
    """Whether ``t`` is a dense graph input of fixed size."""
    return t.producer is None and t.encoding == DENSE and not any(t.size.get(axis) > 0 for axis in t.size.axes)


def gram(t: Tensor, over: tuple) -> Mono | None:
    """The exponent of P^1/2, P = max(E[C^2], 1 / |over|) for C the normalised Gram across positions of ``t``'s
    rows over ``over``: a fresh lookup's rows (`_lookup`); a dense input of fixed size through fresh maps, of
    fixed rank, Theta(1); None otherwise."""
    if (looked := producer(t, Role.LOOKUP)) is not None:
        return _lookup(looked[0].inputs[0], over)
    while (mapped := producer(t, Role.MAP)) is not None:
        t = mapped[0].inputs[0]
    return ONE if _fixed(through(t)) else None


_LETTERS = {Role.SAME: "S", Role.LOOKUP: "L", Role.ROWS: "R", Role.WEIGHTS: "W", Role.VALUES: "V",
            Role.NORM: "N", Role.QUERIES: "Q", Role.KEYS: "K", Role.MAP: "M"}


def _token(carry: Carry | None) -> str:
    """One input's declared carry (`Core/CertData.lean`'s `roleOf`; `_`: undeclared)."""
    if carry is None:
        return "_"
    letter, axes = _LETTERS[carry.role], ",".join(map(str, carry.axes)) or "-"
    if carry.role is Role.MAP:
        return f"{letter}:{axes}:{','.join('_' if k is None else str(k) for k in carry.kept) or '-'}"
    return f"{letter}:{axes}" if carry.role in (Role.NORM, Role.QUERIES, Role.KEYS) else letter


def fields(op: Op, enc=None) -> dict[str, str]:
    """The overlap data of ``op``'s certificate line (`Core/Overlap.lean`'s `Data`): ``ov`` each input's carry; ``ovc``
    a lookup's collision exponent (`_`: never); ``ovf`` the inputs that are dense graph inputs of fixed size; ``ovs`` a
    norm's output dims' sizes."""
    from .primitives import of
    from .rulecheck_fields import mono, opt
    carries = [of(op).overlap_carry(op, i) for i in range(len(op.inputs))]
    roles = {c.role for c in carries if c is not None}
    fixed = [_fixed(t) for t in op.inputs]
    return {"ov": ";".join(map(_token, carries)) or "-",
            "ovc": opt(_collision(op.inputs[0]), enc) if Role.LOOKUP in roles else "_",
            "ovf": ";".join("1" if f else "0" for f in fixed) if any(fixed) else "-",
            "ovs": ";".join(mono(d.size, enc) for d in op.output.dims) if Role.NORM in roles else "-"}


def decide(graph) -> dict[str, tuple[Mono | None, Mono | None]]:
    """The core's decision (`Core/Overlap.lean`) per average of ``graph`` reading its score-value covariance (P36): the
    exponent of P^1/2 of its shared input's Gram (None: not derived) and its shared lookup's collision floor, under
    the enclosing derivation's zero set; an average it cannot decide has no entry."""
    from . import certificate, provenance
    zero = provenance.zero_params(graph, (provenance.memoized_state() or {}).get("init", {}))
    return core.overlaps("\n".join(certificate.overlap_lines(graph, zero)))

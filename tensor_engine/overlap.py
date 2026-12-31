"""Overlaps read through exact carries (`Primitive.overlap_carry`): P36's score-value covariance of an average
(claims.attention_score_scale_moment) and the Gram behind a self-contraction's off-diagonal scores
(claims.keymask_hidden_diagonal) are read only where every op from the shared input declares that it carries the
input's values and positions exactly; an op that declares nothing refuses, and the read stays stated. Both are decided
in the core (`Core/Overlap.lean`), which derives the carries from each op's term (`Core/OverlapCarry.lean`); the
engine's keymask walks read `Primitive.overlap_carry`."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from . import core
from .exponents import Mono
from .graph import Op, Tensor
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
    SUM = auto()        # one addend of a plain sum, every input carried exactly at the output's positions and coordinates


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


def _collision(ids: Tensor) -> Mono | None:
    """The chance two positions hold one id (`LookupLaw.collision`; None: never, position indices)."""
    collision = LOOKUP_ENCODINGS[ids.encoding].collision
    return None if collision is None else collision(lookup_ids(ids))


def fields(op: Op, enc=None) -> dict[str, str]:
    """``ovc``: the collision exponent of a lookup's ids (`_`: never, or no ids in), a law of their declared encoding;
    ``pad``: its table has a padding row (`padding_idx`: not an i.i.d. draw). The core derives the carries from the op's
    term (`Core/OverlapCarry.lean`)."""
    from .rulecheck_fields import opt
    ids = op.inputs[0] if op.inputs and op.param is not None else None
    lookup = ids is not None and ids.encoding in LOOKUP_ENCODINGS
    padded = lookup and op.attrs.get("embedding", {}).get("padding_idx") is not None
    return {"ovc": opt(_collision(ids), enc) if lookup else "_", "pad": "1" if padded else "0"}


def decide(graph, zero: frozenset[str]) -> dict[str, tuple[Mono | None, Mono | None]]:
    """The core's decision (`Core/Overlap.lean`) per op of ``graph``, whose parameters ``zero`` are zero at init: for an
    average reading its score-value covariance (P36) the exponent of P^1/2 of its shared input's Gram (None: not
    derived) and its shared lookup's collision floor; for a pairwise contraction the exponent of P^1/2 of its first
    operand's Gram, no floor. An op it cannot decide has no entry."""
    from . import certificate
    return core.overlaps("\n".join(certificate.overlap_lines(graph, zero)))

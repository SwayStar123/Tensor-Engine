"""Overlaps read through exact carries (`Primitive.overlap_carry`): the score-value covariance m + lambda P of an
average (claims.attention_score_scale_moment) and the Gram behind a self-contraction's off-diagonal scores
(claims.keymask_hidden_diagonal) are read only where every op from the shared input declares that it carries the
input's values and positions exactly; an op that declares nothing refuses, and the read stays stated. Both are decided
in the core from the carries `fields` writes (`Core/Overlap.lean`)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from . import core
from .exponents import ONE, Mono
from .assumptions import Stated
from .graph import DENSE, Op, Tensor
from .param_geometry import LOOKUP_ENCODINGS, Collision, lookup_ids, sequence_uses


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
    counts: tuple[Mono, ...] = ()       # WEIGHTS: what the average sums over: keys per query, queries per key, value coordinates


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


def row_logits(weights: Tensor, *, require_plain: bool = True) -> Tensor | None:
    """Bind the row's verified score input through copies. Certificate operands need declared starts
    and plain support (`Core.Overlap.rowsBehind`); head premises use the solve's effective initialization."""
    from . import provenance
    from .defn import memo, rows, term
    from .defn.queries import init_copy
    from .primitives import of
    from .primitives.base import weights_logits
    if not core.available():
        return weights_logits(weights)   # keep the missing row proof's refusal, including noncanonical spellings
    state = None if require_plain else provenance.memoized_state()
    scope = state.setdefault("head row scope", object()) if state and state["init"] else None
    cache = memo.table(("overlap logits", scope))
    path = []
    t = weights
    while t not in cache and (op := t.producer) is not None:
        path.append(t)
        d = memo.term_for(of(op), op)
        row = rows.row(op, d) if d is not None else None
        if op.stream_role is None and row and row.axis.sort == term.KEY and row.direct is not None:
            cache[t] = (op, op.inputs[row.direct])
            break
        if op.stream_role is None and _declared(op) == (Carry(Role.SAME),):
            t, = op.inputs
            continue
        weights_logits(t)   # retain the refusal for an exponential row lacking a verified reading
        p = op.param
        zero = p is not None and (p.zero_init if require_plain else provenance.zero_at_init(p))
        i = init_copy(op, zero)
        if i is None:
            break
        t = op.inputs[i]
    binding = cache.get(t)
    cache.update(dict.fromkeys(path, binding))
    if binding is None:
        return None
    row_op, scores = binding
    if require_plain and (_declared(row_op) != (Carry(Role.ROWS),) or weights_logits(row_op.output) is not scores):
        return None
    return scores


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


def _collision(op: Op) -> Collision | None:
    """The chance two of lookup ``op``'s uses in an example hold one id (`LookupLaw.collision`; None: undetermined)."""
    ids = op.inputs[0]
    return LOOKUP_ENCODINGS[ids.encoding].collision(lookup_ids(ids), sequence_uses(op))


def _fixed(t: Tensor) -> bool:
    """Whether ``t`` is a dense graph input of fixed size."""
    return t.producer is None and t.encoding == DENSE and not any(t.size.get(axis) > 0 for axis in t.size.axes)


_LETTERS = {Role.SAME: "S", Role.LOOKUP: "L", Role.ROWS: "R", Role.WEIGHTS: "W", Role.VALUES: "V", Role.SUM: "A",
            Role.NORM: "N", Role.QUERIES: "Q", Role.KEYS: "K", Role.MAP: "M"}


def _token(carry: Carry | None) -> str:
    """One input's declared carry (`Core/CertData.lean`'s `roleOf`; `_`: undeclared)."""
    if carry is None:
        return "_"
    letter, axes = _LETTERS[carry.role], ",".join(map(str, carry.axes)) or "-"
    if carry.role is Role.MAP:
        return f"{letter}:{axes}:{','.join('_' if k is None else str(k) for k in carry.kept) or '-'}"
    return f"{letter}:{axes}" if carry.role in (Role.NORM, Role.QUERIES, Role.KEYS) else letter


def fields(op: Op, enc=None, bounded: bool = False) -> dict[str, str]:
    """The overlap data of ``op``'s certificate line (`Core/Overlap.lean`'s `Data`): ``ov`` each input's carry, a
    lookup's undeclared where its collision is undetermined; ``ovc`` a lookup's collision exponent (`_`: never);
    ``ovf`` the inputs that are dense graph inputs of fixed size; ``ovs`` the sizes of the dims the carry's axes index:
    a norm's output dims, a pairwise contraction's first operand's, or an average's counts. ``bounded``: a lookup's
    collision at its premise-free bound, Theta(1) (`premises`)."""
    from .primitives import of
    from .rulecheck_fields import mono, opt
    carries = [of(op).overlap_carry(op, i) for i in range(len(op.inputs))]
    lookup = carries[:1] == [Carry(Role.LOOKUP)]
    collision = _collision(op) if lookup else None
    if lookup and collision is None:
        carries[0] = None
    elif lookup and bounded:
        collision = Collision(ONE)
    roles = {c.role for c in carries if c is not None}
    fixed = [_fixed(t) for t in op.inputs]
    dims = op.inputs[0].dims if Role.QUERIES in roles else op.output.dims
    sizes = [mono(d.size, enc) for d in dims] if {Role.NORM, Role.QUERIES} & roles else \
        [mono(n, enc) for c in carries if c is not None for n in c.counts]
    # Without a bound score operand neither the overlap query nor certificate replay may refine this average.
    if Role.WEIGHTS in roles and (not core.available() or of(op).dependence(op).logits is None):
        carries = [None if c is not None and c.role is Role.WEIGHTS else c for c in carries]
    return {"ov": ";".join(map(_token, carries)) or "-",
            "ovc": opt(collision.exponent, enc) if collision is not None else "_",
            "ovf": ";".join("1" if f else "0" for f in fixed) if any(fixed) else "-",
            "ovs": ";".join(sizes) if sizes else "-"}


def decide(graph, zero: frozenset[str]) -> dict[str, tuple[Mono | None, Mono | None]]:
    """The core's decision (`Core/Overlap.lean`) per op of ``graph``, whose parameters ``zero`` are zero at init: for an
    average reading its score-value covariance the exponent of the structural contribution to P^1/2 (None: not
    derived; the noise term covers the finite-count diagonal) and the shared lookup's collision floor; for a pairwise
    contraction the exponent of P^1/2 of its first operand's Gram, no floor. An undecided op has no entry."""
    from . import certificate
    return core.overlaps("\n".join(certificate.overlap_lines(graph, zero)))


def premises(graph, zero: frozenset[str]) -> dict[str, tuple[Stated, ...]]:
    """Per op `decide` decides, the laws of the lookups its decision rests on (`Collision.stated`): those whose
    collision, at its premise-free bound Theta(1) (a chance is at most 1; the premised one is its least), the core
    decides otherwise. Its value and floor grow with each collision (`Overlap.lean`'s `lookupGram`, `maxCollision`), so
    a decision both ends leave alone holds whatever the law."""
    from . import certificate
    decided = decide(graph, zero)
    found: dict[str, tuple[Stated, ...]] = {}
    for op in graph.ops:
        if _declared(op) != (Carry(Role.LOOKUP),) or (collision := _collision(op)) is None or not collision.stated:
            continue
        without = core.overlaps("\n".join(certificate.overlap_lines(graph, zero, frozenset({op.output.name}))))
        for name in decided:
            if without.get(name) != decided[name]:
                found[name] = tuple(dict.fromkeys(found.get(name, ()) + collision.stated))
    return found

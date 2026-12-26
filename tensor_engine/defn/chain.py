"""A recurrence read as a chain (`Proofs/ChainBound.lean`): next = A(state) + W, A a product of factors linear in the
state (a gate, a rank-one erasure), W free of it. Its effective count min(count, 1 / gap) is the verified core's
(`Core/Memory.lean`)."""
from dataclasses import dataclass, replace

from .. import claims as claim_registry, core
from ..exponents import ONE, Mono, Scale, mono_max
from . import term


@dataclass(frozen=True)
class Gate:
    """x -> g x, g free of the state (per channel or per head)."""
    value: term.Term


@dataclass(frozen=True)
class Erase:
    """x -> x - w (k . x): rank one, by the write strength times the key."""
    strength: term.Term
    key: term.Term
    read: term.Term


@dataclass(frozen=True)
class Split:
    factors: tuple[Gate | Erase, ...]    # outermost first
    write: term.Term


def _free(t: term.Rec, x: term.Term) -> bool:
    return all(y is not t.state for y in term.walk(x))


def split(t: term.Rec) -> Split | None:
    """``t.next`` as A(state) + W, None where it is not affine in the state through gates and rank-one erasures."""
    match t.next:
        case term.Co(fn="add", args=(carried, write)) if _free(t, write):
            pass
        case _:
            return None
    factors = []
    while carried is not t.state:
        match carried:
            case term.Co(fn="mul", args=(gate, inner)) if _free(t, gate):
                factors.append(Gate(gate))
                carried = inner
            case term.Co(fn="sub", args=(base, term.Co(fn="mul", args=(w, term.Ein(args=(key, prev)) as read)))) if (
                    prev is base and _free(t, w) and _free(t, key)):
                factors.append(Erase(w, key, read))
                carried = base
            case _:
                return None
    return Split(tuple(factors), t.next.args[1])


def gap(kind: type, key: Mono) -> Mono:
    """A factor kind's gap exponent: a gate's fixed gap (`DELTA_RULE_DECAY_WEIGHTS`' horizon Theta(1)), a rank-one
    erasure's averaged gap 1 / dk over the state's key directions (`DELTA_RULE_STATE_CAP`'s horizon)."""
    if kind is Gate:
        return -mono_max(claim_registry.DELTA_RULE_DECAY_WEIGHTS.exponent(horizon=ONE))
    return -mono_max(claim_registry.DELTA_RULE_STATE_CAP.exponent(key=key))


def memory(count: Mono, kinds, key: Mono) -> Scale:
    """The effective count of a chain with factors of ``kinds``: min(count, 1 / gap); without the core the count (no
    gap read)."""
    if not core.available():
        return count
    return core.chain_memory(count, [gap(kind, key) for kind in kinds])


def prefix_sum(t: term.Rec) -> bool:
    """Whether ``t`` sums its one operand along the positions: no transition factor, the operand the write, and the
    output the next state."""
    parts = split(t)
    return (len(t.args) == 1 and not t.reverse and parts is not None and not parts.factors
            and parts.write is t.at[0] and split(replace(t, next=t.out)) == parts)

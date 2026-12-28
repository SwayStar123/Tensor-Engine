"""A recurrence read as a chain (`Proofs/ChainBound.lean`): next = A(state) + W, A a product of factors linear in the
state (a gate, a rank-one erasure), W free of it. Its effective count min(count, 1 / gap) is the verified core's
(`Core/Memory.lean`)."""
from dataclasses import dataclass, replace

from .. import claims as claim_registry, core
from ..errors import DerivationError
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


def factor(kind: type, key: Mono) -> tuple[str, Mono]:
    """A factor kind's premised contraction: a gate's fixed gap (`EFFECTIVE_MEMORY`, `DELTA_RULE_DECAY_WEIGHTS`'
    horizon Theta(1)); a rank-one erasure's averaged horizon dk over the state's key directions, its norm being 1
    (`EFFECTIVE_MEMORY`, `DELTA_RULE_STATE_CAP`)."""
    if kind is Gate:
        return "gap", -mono_max(claim_registry.DELTA_RULE_DECAY_WEIGHTS.exponent(horizon=ONE))
    if kind is Erase:
        return "horizon", mono_max(claim_registry.DELTA_RULE_STATE_CAP.exponent(key=key))
    raise DerivationError(f"{kind!r} is not a chain factor kind (Gate, Erase): no premised contraction")


def memory(count: Mono, kinds, key: Mono) -> Scale:
    """The effective count of a chain with factors of ``kinds`` (`Gate`, `Erase`): min(count, their horizons); refused
    without the core, and where the core refuses (a shrinking count)."""
    if not core.available():
        raise DerivationError(f"{core.UNAVAILABLE.name}: a chain's effective count is the core's")
    factors = [factor(kind, key) for kind in kinds]
    try:
        return core.chain_memory(count, factors)
    except core.CoreError as error:
        raise DerivationError(f"a chain's effective count: {error}") from error


def prefix_sum(t: term.Rec) -> bool:
    """Whether ``t`` sums its one operand along its first positions over a fixed count: no transition factor, the
    operand the write, the output the next state, both with the operand's labels."""
    parts = split(t)
    position = next((lab for lab in t.labels if lab.sort == term.POSITION), None)
    return (position is not None and len(t.args) == 1 and not t.reverse and parts is not None and not parts.factors
            and parts.write is t.at[0] and split(replace(t, next=t.out)) == parts and t.labels == t.args[0].labels
            and t.state.labels == t.at[0].labels == tuple(lab for lab in t.labels if lab is not position)
            and t.memory == ONE)

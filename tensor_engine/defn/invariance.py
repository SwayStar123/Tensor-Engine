"""Which changes of each operand change a primitive's output only by one of the output's invariances
(`Primitive.invariance`), decided in the verified core (`Core/Invariance.lean`, `invariance`) from the term sent here.
Without the core: an ignored output's operands are ignored, nothing else (`passes`)."""
from __future__ import annotations

from .. import core
from ..activations import ACTIVATIONS
from ..graph import Op
from ..primitives.base import ALL, ANY, FEATURES, KEYS, LOCAL, PARAM, POSITION, SCALE, passes
from . import term
from .memo import dependent

KINDS = (POSITION, FEATURES, KEYS, SCALE)       # the core's kinds after any change, in its order
LETTERS = dict(zip("PFKS", KINDS))


def _unit(lab: term.Label) -> bool:
    """One entry at every size: no change varies along it."""
    return lab.extent == 1 or (lab.extent == "infer" and lab.count is None and lab.dim is not None
                               and lab.dim.extent == 1)


def _zero(t: term.Const) -> bool:
    if callable(t.value):
        return False
    import torch
    return not bool(torch.as_tensor(t.value, dtype=torch.float64).any())


def _fill(ix) -> bool:
    """Whether some output entry of a window map reads its fill (padding, not a crop)."""
    return ix.mode == "zeros" and any(not isinstance(v, int) or v > 0 for frame in ix.frames() for v in frame[:2])


def _encode(op: Op, defn: term.Defn) -> str:
    labels: dict[term.Label, int] = {}
    nodes = term.walk(defn.out)
    ids = {id(t): k for k, t in enumerate(nodes)}

    def ls(labs) -> str:
        labs = [u for lab in labs for u in lab.packed or (lab,)]
        return " ".join([str(len(labs)), *(str(labels.setdefault(lab, len(labels))) for lab in labs)])

    def ns(ts) -> str:
        return " ".join([str(len(ts)), *(str(ids[id(t)]) for t in ts)])

    def move(t) -> str:
        ix = t.ix
        if isinstance(ix, (term.Bc, term.Drop)):
            return f"keep {ns(t.args)} 0"
        if isinstance(ix, term.Cat):
            return f"cat {ns(t.args)} {ls((ix.out, *ix.axes))}"
        fill = isinstance(ix, term.Aff) and _fill(ix)
        acts = ix.axes if isinstance(ix, term.Radix) else (ix.axis,)
        return f"map {int(fill)} {int(fill and ix.fill == 0)} {ns(t.args)} {ls(acts)}"

    def node(t) -> str:
        own = ls(t.labels)
        if isinstance(t, term.Input):
            return f"in {t.index} {own}"
        if isinstance(t, term.Param):
            return f"param {own}"
        if isinstance(t, term.Const):
            return f"{'zero' if _zero(t) else 'const'} {own}"
        if isinstance(t, (term.Buf, term.Fac, term.Pred, term.Draw, term.Slot)):
            return f"leaf {own}"
        if isinstance(t, term.Co):
            fn = "identity" if t.fn in ACTIVATIONS and ACTIVATIONS[t.fn].preserves_values else t.fn
            return f"co {core._name(fn)} {own} {ns(t.args)}"
        if isinstance(t, term.Ein):
            return f"ein {own} {ns(t.args)}"
        if isinstance(t, (term.Stop, term.Fold)):
            return f"pass {own} {ids[id(t.operands[0])]}"
        if isinstance(t, term.Red):
            return f"red {t.how} {own} {ls(t.over)} {ids[id(t.arg)]}"
        if isinstance(t, term.Sel):
            one = term._extent_law(t.executed_k) == (term.ONE, 1)
            return f"sel {own} {labels.setdefault(t.along, len(labels))} {int(one)} {ids[id(t.arg)]}"
        if isinstance(t, term.Move):
            return f"move {own} {move(t)}"
        if isinstance(t, term.Rec):
            return f"rec {own} {ns(t.args)}"
        raise TypeError(f"{op.kind}: no invariance encoding of {type(t).__name__}")

    body = [node(t) for t in nodes]
    sorts = [f"{int(lab.sort == term.FEATURE)} {int(lab.sort == term.KEY)} {int(_unit(lab))}" for lab in labels]
    return " ".join(["invariance", str(len(op.inputs)), str(int(op.param is not None)), str(len(labels)), *sorts,
                     str(len(body)), *body, str(ids[id(defn.out)])])


def _undecided(op: Op, defn: term.Defn) -> None:
    return None


@core.verified(_undecided)
@dependent
def readings(op: Op, defn: term.Defn) -> tuple[tuple[str, ...], ...] | None:
    """Per slot (the inputs, then the parameter), the core's reading of the output's change under each kind of change
    (any, then `KINDS`): `e` none at all, else the letters of the output kinds it is (`LETTERS`), `~` premised, `l`
    for small changes only; `-` none. None without the core."""
    return tuple(tuple(slot.split()) for slot in core.ask(_encode(op, defn)).split(";"))


def operand_kinds(op: Op, defn: term.Defn, out: frozenset, stated) -> list[frozenset]:
    """`Primitive.invariance` from the term: a kind each of whose changes is none at all, or one of ``out``'s (a premised
    reading only on a slot `Rescaling.stated` covers); `ALL` (with `LOCAL` where only small changes are) where every
    change is none."""
    slots = [*range(len(op.inputs)), *([PARAM] if op.param is not None else [])]
    found = readings(op, defn)
    if found is None or ANY in out:
        return [passes(out)] * len(slots)

    def holds(reading: str, slot, local=False) -> bool:
        return ("~" not in reading or slot in stated) and (local or "l" not in reading)

    kinds = []
    for slot, (every, *rest) in zip(slots, found, strict=True):
        if every.startswith("e") and holds(every, slot, local=True):
            kinds.append(ALL | ({LOCAL} if "l" in every else set()))
            continue
        kinds.append(frozenset(kind for kind, reading in zip(KINDS, rest, strict=True) if holds(reading, slot) and (
            reading.startswith("e") or any(LETTERS.get(c) in out for c in reading))))
    return kinds

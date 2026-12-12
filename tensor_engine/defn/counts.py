"""What a primitive's term says of its sums (D2): each named contraction, reduction and recurrence adds its summed
labels' terms per output entry (`Primitive.forward_sums`). A label a `Sel` masks counts its selected entries; a
one-hot operand's label selects one term, no sum. A summed feature label anchors its coordinate at the first input or
parameter slot it names (`ForwardSum.axes`; its physical axis where an executed axis names it and the layout leaves
its slot unproven), unless a `Sel` keeps fewer than all its entries at some size; one kept whole is the declared count
of its selection's size (`ForwardSum.count_alias`)."""
from __future__ import annotations

from dataclasses import replace

from ..exponents import ONE
from ..graph import Dim, Op
from ..primitives.base import ForwardSum, feature_sum_axis
from . import reads, term


def _support(t: term.Term, known: dict) -> dict:
    """The labels along which ``t`` is nonzero at a `Sel`'s entries only (each its `Sel`): a product with the mask, a
    quotient of one."""
    if isinstance(t, term.Sel):
        return {t.along: t}
    if isinstance(t, term.Co) and t.fn == "mul":
        return {lab: k for a in t.args for lab, k in known[a].items()}
    if isinstance(t, term.Co) and t.fn == "div":
        return known[t.args[0]]
    return {}


def _anchor(op: Op, slot: tuple, axis: int | None):
    """``slot``, or, where an executed ``axis`` names it and the input's layout does not prove which dim that is, the
    physical axis."""
    if axis is None:
        return slot
    x = op.inputs[slot[1]]
    return feature_sum_axis(slot[1], x.physical_layout or ("batch", "positions", *x.dims), x.dims, axis,
                            x.dims[slot[2]])


def forward_sums(op: Op, defn: term.Defn, counts: tuple[Dim, ...]) -> tuple[ForwardSum, ...]:
    named = {lab: [s for s in found if s[0] != "out"] for lab, found in reads.slots(op, defn).items()}

    known = {}

    def total(what: str, labels, operands, at: dict) -> ForwardSum:
        supports = {lab: k for a in operands for lab, k in known[a].items()}
        length = sum((supports[lab].k if lab in supports else lab.terms for lab in labels), ONE)
        kept = [lab for lab in labels if lab.sort == term.FEATURE and (lab not in supports or supports[lab].every)]
        if unnamed := [lab.name for lab in kept if not named.get(lab)]:
            raise ValueError(f"{op.kind}: summed labels {unnamed} name no input or parameter slot")

        def anchor(lab):
            axis = at.get(lab)
            slot = named[lab][0] if axis is None else next(s for s in named[lab] if s[0] == "in")
            return _anchor(op, slot, axis)
        axes = tuple(map(anchor, kept)) or None
        whole = [supports[lab].k for lab in kept if lab in supports]
        alias = next((d.name for d in counts if len(kept) == 1 and whole and d.size == whole[0]), None)
        return ForwardSum(what, length, False, axes, count_alias=alias)

    sums = []
    nodes = term.walk(defn.out)
    normal = reads.normalizers(op, defn, nodes) if any(isinstance(t, term.Co) and t.fn == "exp" for t in nodes) else {}
    for t in nodes:
        known[t] = _support(t, known)
        if not isinstance(t, (term.Ein, term.Red, term.Rec, term.Fold)) or t.name is None:
            continue
        if isinstance(t, term.Ein):
            summed = tuple(dict.fromkeys(lab for a in t.args for lab in a.labels if lab not in t.labels))
            if not any(isinstance(a, term.Input) and a.one_hot and set(summed) & set(a.labels) for a in t.args):
                sums.append(total(t.name, summed, t.args, {}))
        elif isinstance(t, term.Red):
            s = total(t.name, t.over, (t.arg,), dict(zip(t.over, t.axes)))
            sums.append(replace(s, bounded=True, fixed_sums_of=normal[t]) if t in normal else s)
        elif isinstance(t, term.Fold):
            sums.append(ForwardSum(t.name, t.count, False, axes=None))
        else:
            sums.append(ForwardSum(t.name, t.memory, False, axes=None))
    unique = []
    for s in sums:
        if s not in unique:
            unique.append(s)
    return tuple(unique)

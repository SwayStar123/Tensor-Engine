"""What a primitive's term says of its sums: each contraction, additive reduction and recurrence adds its summed
labels' terms per output entry (`Primitive.forward_sums`). A label a `Sel` masks counts its selected entries; a
one-hot operand's label selects one term, no sum. A summed feature label anchors its coordinate at the first input or
parameter slot it names (`ForwardSum.axes`; its physical axis where an executed axis names it and the layout leaves
its slot unproven), unless a `Sel` keeps fewer than all its entries at some size; one kept whole is the declared count
of its selection's size (`ForwardSum.count_alias`)."""
from __future__ import annotations

from ..errors import DerivationError
from ..exponents import ONE, Mono
from ..graph import Dim, Op
from ..param_geometry import is_lookup_input
from ..primitives.base import ForwardSum, Sums, feature_sum_axis
from . import contractions, layout, reads, term


def _support(t: term.Term, known: dict) -> dict:
    """The labels along which ``t`` is nonzero at a `Sel`'s entries only (each its `Sel`): a product with the mask, a
    quotient of one."""
    if isinstance(t, term.Sel):
        return {t.along: t}
    if isinstance(t, term.Co) and t.fn == "mul":
        return {lab: k for a in t.args for lab, k in known[a].items()}
    if isinstance(t, term.Stop) or isinstance(t, term.Co) and t.fn in ("div", "neg"):
        return known[t.operands[0]]
    return {}


def _anchor(op: Op, slot: tuple, axis: int | None):
    """``slot``, or, where an executed ``axis`` names it and the input's layout does not prove which dim that is, the
    physical axis."""
    if axis is None:
        return slot
    x = op.inputs[slot[1]]
    return feature_sum_axis(slot[1], x.physical_layout or ("batch", "positions", *x.dims), x.dims, axis,
                            x.dims[slot[2]])


def _pick(mask, lab):
    """For fixed free coordinates the predicate holds at most once along lab."""
    if isinstance(mask, term.Pred) and mask.pred[0] == "=":
        _, a, b = mask.pred
        return (a == lab and lab not in term.pred(("coord", b)).labels
                or b == lab and lab not in term.pred(("coord", a)).labels)
    if isinstance(mask, term.Co) and mask.fn == "where":
        cond, yes, no = mask.args
        return lab not in cond.labels and _pick(yes, lab) and _pick(no, lab)
    return False


def _lookup(op, t, operand, lab):
    if isinstance(operand, term.Input):
        features = [l for l in operand.labels if l.sort == term.FEATURE]
        return (isinstance(t, term.Ein) and len(t.args) > 1 and features == [lab]
                and is_lookup_input(op.inputs[operand.index]))
    if isinstance(operand, term.Co) and operand.fn == "where":
        mask, _, fill = operand.args
        return (isinstance(fill, term.Const) and not fill.labels and isinstance(fill.value, (int, float))
                and fill.value == 0 and _pick(mask, lab))
    return _pick(operand, lab)


def _masked_average(t, nodes):
    """Both the sum of valid entries and the number of such entries belong to the same average."""
    for node in nodes:
        if not isinstance(node, term.Co) or node.fn != "div" or t not in node.args:
            continue
        num, den = node.args
        if not (isinstance(num, term.Red) and isinstance(den, term.Red)
                and num.how == den.how == "sum" and num.over == den.over):
            continue
        if isinstance(num.arg, term.Co) and num.arg.fn == "where":
            mask, _, fill = num.arg.args
            if (mask is den.arg and isinstance(mask, term.Pred) and isinstance(fill, term.Const)
                    and not fill.labels and fill.value == 0):
                return True
    return False


def _fixed_coordinate(op, nodes, t, lab):
    """Literal window taps, or an average over a physically fixed position axis."""
    if lab.dim is not None or lab.count not in (None, ONE):
        return False
    if lab.sort != term.POSITION:
        return any(isinstance(a, term.Move) and isinstance(a.ix, term.Aff) and a.ix.tap == lab
                   and isinstance(a.ix.kernel, int) for a in nodes)
    sources = [a for a in nodes if isinstance(a, term.Input) and lab in a.labels]
    for a in sources:
        axes = layout.source_axes(op, a)
        if axes is None:
            return False
        axis, = axes[lab]
        if not isinstance(axis, int) and axis != ONE:
            return False
    return bool(sources) and _masked_average(t, nodes)


def additive_axes(op, nodes, t):
    """The axes that actually contribute a sum, excluding single picks and fixed spatial windows."""
    if not (isinstance(t, term.Ein) or isinstance(t, term.Red) and t.how in ("mean", "sum")):
        return ()
    labels = contractions.summed(t)
    if len(labels) == 1 and any(_lookup(op, t, a, labels[0]) for a in t.operands):
        return ()
    return () if all(_fixed_coordinate(op, nodes, t, lab) for lab in labels) else labels


def _terms(lab, masks):
    if lab in masks and masks[lab].k is not None:
        return masks[lab].k
    if lab.count is not None or lab.dim is not None:
        return lab.terms
    if isinstance(lab.extent, Dim):
        return lab.extent.size
    if isinstance(lab.extent, int):
        return ONE
    if isinstance(lab.extent, Mono):
        return lab.extent
    raise DerivationError(f"sum over {lab.name} has no count")


def _masks(t, known):
    return {lab: sel for a in t.operands for lab, sel in known[a].items()}


def selection_masks(t):
    """Selections restricting the support of a summand, not other nodes in its graph."""
    known = {}
    for a in term.walk(t):
        known[a] = _support(a, known)
    return _masks(t, known)


def length(t):
    """Number of terms of a contraction, including a selection carried into an adjoint."""
    masks = selection_masks(t)
    return sum((_terms(l, masks) for l in contractions.summed(t)), ONE)


def has_sums(op, defn):
    """Accumulations in the forward, or in a transpose: shared weights, copies and repeated stream reads."""
    from .pointwise import broadcasts
    if len(op.inputs) > 1 and broadcasts(defn):
        return True
    nodes = term.walk(defn.out)
    for t in nodes:
        if isinstance(t, (term.Param, term.Rec)):
            return True
        if isinstance(t, term.Fold) and t.step is not t.stream and t.stream in term.walk(t.step):
            return True
        if isinstance(t, term.Move) and isinstance(t.ix, term.Bc):
            if t.ix.axis.sort == term.FEATURE and t.ix.extent != 1:
                return True
        if axes := additive_axes(op, nodes, t):
            # A fixed-length prefix: the target enumerates exactly the source coordinates.
            if (isinstance(t, term.Red) and isinstance(t.arg, term.Co) and t.arg.fn == "where"
                    and isinstance(t.arg.args[0], term.Pred) and t.arg.args[0].pred[0] == "<="
                    and all(any(l.extent == a for l in t.labels) and _terms(a, {}) == ONE for a in axes)):
                continue
            return True
    return False


def _display(op, t, fallback, sizes, bounded=False, primitive=None):
    """A display name neither declares nor discharges an accumulation law."""
    from ..primitives import of
    if not bounded and any(not n.le(ONE) for n in sizes) and (primitive or of(op)).sums(op) is Sums.NONE:
        raise DerivationError(f"{op.kind}: a growing {fallback} needs an accumulation law")
    return t.name or fallback


def inventory(op: Op, defn: term.Defn, counts: tuple[Dim, ...], primitive=None):
    """Every accumulation site and its count. Two sites with the same display text remain two sites."""
    named = {lab: [s for s in found if s[0] != "out"] for lab, found in reads.slots(op, defn).items()}
    known = {}
    nodes = term.walk(defn.out)
    normal = reads.normalizers(op, defn, nodes) if any(isinstance(t, term.Co) and t.fn == "exp" for t in nodes) else {}

    def total(t, labels):
        supports = _masks(t, known)
        sizes = tuple(_terms(lab, supports) for lab in labels)
        how = t.how if isinstance(t, term.Red) else "contraction"
        what = _display(op, t, how, sizes, t in normal, primitive)
        kept = [lab for lab in labels if lab.sort == term.FEATURE and (lab not in supports or supports[lab].every)]
        if unnamed := [lab.name for lab in kept if not named.get(lab)]:
            raise ValueError(f"{op.kind}: summed labels {unnamed} name no input or parameter slot")
        at = dict(zip(t.over, t.axes)) if isinstance(t, term.Red) else {}

        def anchor(lab):
            axis = at.get(lab)
            slot = named[lab][0] if axis is None else next(s for s in named[lab] if s[0] == "in")
            return _anchor(op, slot, axis)
        axes = tuple(map(anchor, kept)) or None
        whole = [supports[lab].k for lab in kept if lab in supports]
        alias = next((d.name for d in counts if len(kept) == 1 and whole and d.size == whole[0]), None)
        return ForwardSum(what, sum(sizes, ONE), t in normal, axes, count_alias=alias, fixed_sums_of=normal.get(t))

    for t in nodes:
        known[t] = _support(t, known)
        if isinstance(t, term.Rec):
            yield t, ForwardSum(_display(op, t, "memory", [t.memory], primitive=primitive), t.memory, False, None)
        elif isinstance(t, term.Fold):
            if contractions.fold_sum(t):
                yield t, ForwardSum(_display(op, t, "depth", [t.count], primitive=primitive), t.count, False, None)
        elif labels := additive_axes(op, nodes, t):
            yield t, total(t, labels)


def forward_sums(op: Op, defn: term.Defn, counts: tuple[Dim, ...]) -> tuple[ForwardSum, ...]:
    return tuple(s for _, s in inventory(op, defn, counts))

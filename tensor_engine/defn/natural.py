"""Whether a primitive's term commutes with permuting the slices of a dim (`Primitive.equivariant_at`, `permutes`),
decided in the verified core (`Core/Natural.lean`, `natural`) from the term sent here. Without the core: not natural
(no copies kept, no tie)."""
from __future__ import annotations

from .. import core
from ..graph import Op
from . import term
from .memo import dependent
from .reads import feature_labels

_IX = {term.Bc: "bc", term.Drop: "drop", term.Aff: "aff", term.Mod: "mod", term.Gat: "gat", term.Cat: "cat",
       term.Radix: "radix"}


def _acts(ix) -> tuple[term.Label, ...]:
    """The labels an index map acts on."""
    if isinstance(ix, term.Cat):
        return (ix.out, *ix.axes)
    if isinstance(ix, term.Radix):
        return (*ix.axes, *ix.outs)
    others = {term.Aff: ("window", "tap"), term.Mod: ("out",), term.Gat: ("out",)}.get(type(ix), ())
    return (ix.axis, *(lab for name in others if (lab := getattr(ix, name)) is not None))


def _constant_along(t: term.Const) -> list[bool]:
    """Per label, whether the recorded value is the same along it (broadcast from the trailing axes, as executed)."""
    if t.like is not None and isinstance(t.value, (int, float)):
        return [True] * len(t.labels)
    if callable(t.value):
        return [False] * len(t.labels)
    import torch
    value = torch.as_tensor(t.value, dtype=torch.float64, device="cpu")
    lead = len(t.labels) - value.ndim
    if lead < 0:
        return [False] * len(t.labels)
    return [k < lead or bool((value == value.narrow(k - lead, 0, 1)).all()) for k in range(len(t.labels))]


def _encode(op: Op, defn: term.Defn, dim: str) -> str:
    labels: dict[term.Label, int] = {}

    def unpacked(labs):
        return [u for lab in labs for u in lab.packed or (lab,)]

    def ls(labs) -> str:
        labs = unpacked(labs)
        return " ".join([str(len(labs)), *(str(labels.setdefault(lab, len(labels))) for lab in labs)])

    def flagged(pairs) -> str:
        return " ".join([str(len(pairs)), *(f"{labels.setdefault(lab, len(labels))} {flag}" for lab, flag in pairs)])

    def axes(t, labs) -> str:
        labs = unpacked(labs)
        of_dim = {lab: d.name == dim for d, lab in zip(t.dims, feature_labels(t, labs))}
        return flagged([(lab, int(of_dim.get(lab, False))) for lab in labs])

    def stored(slot) -> str:
        return "_" if slot is None else str(int(getattr(op.param, slot[0])[slot[1]].name == dim))

    def node(t) -> str:
        if isinstance(t, term.Input):
            return f"in {axes(op.inputs[t.index], t.labels)}"
        if isinstance(t, term.Param):
            if any(lab.packed for lab in t.labels):
                raise TypeError(f"{op.kind}: a packed parameter label")
            return f"param {flagged([(lab, stored(slot)) for lab, slot in zip(t.labels, t.slots)])}"
        if isinstance(t, term.Const):
            pairs = zip(t.labels, _constant_along(t))
            return f"table {flagged([(u, int(c)) for lab, c in pairs for u in lab.packed or (lab,)])}"
        if isinstance(t, (term.Buf, term.Fac, term.Draw, term.Pred)):
            return f"table {flagged([(lab, 0) for lab in unpacked(t.labels)])}"
        tag = {term.Ein: "ein", term.Co: "co", term.Stop: "stop", term.Fold: "fold", term.Slot: "slot"}.get(type(t))
        if tag is not None:
            return f"{tag} {ls(t.labels)}"
        if isinstance(t, term.Red):
            return f"red {ls(t.labels)} {ls(t.over)} {int(t.groups != 1)} {int(t.first is not None)}"
        if isinstance(t, term.Sel):
            return f"sel {ls(t.labels)} {labels.setdefault(t.along, len(labels))}"
        if isinstance(t, term.Move):
            return f"move {ls(t.labels)} {_IX[type(t.ix)]} {ls(_acts(t.ix))}"
        if isinstance(t, term.Rec):
            position = next(lab for lab in t.labels if lab.sort == term.POSITION)
            return f"rec {ls(t.labels)} {labels.setdefault(position, len(labels))}"
        raise TypeError(f"{op.kind}: no naturality encoding of {type(t).__name__}")

    nodes = [node(t) for t in term.walk(defn.out)]
    return " ".join(["natural", str(len(nodes)), *nodes, axes(op.output, defn.out.labels)])


def _not_natural(op: Op, defn: term.Defn, dim: str) -> bool:
    return False


@core.verified(_not_natural)
@dependent
def natural(op: Op, defn: term.Defn, dim: str) -> bool:
    """Whether ``op`` commutes with one permutation of the slices of every axis of the dims named ``dim``: its inputs',
    parameter's and output's alike."""
    return core._truth(core.ask(_encode(op, defn, dim)))

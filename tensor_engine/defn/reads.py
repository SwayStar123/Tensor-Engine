"""What a primitive's term says of its reads (D1): per input its `index_maps.Map`, the dims it stays local along
(`Primitive.local_along`), whether it sums its key axis away (`Primitive.key_consumed`), all composed in the verified
core (`Core/Term.lean`, `reads.term`); and which axes index one coordinate space (`Primitive.axis_links`: the slots
one label names). Without the core every read is the top: `index_maps.unknown`, no locality, no key consumed."""
from __future__ import annotations

from dataclasses import dataclass

from .. import core
from ..graph import Op
from ..index_maps import IndexMap, Map, ask, unknown
from . import term

SORTS = {term.BATCH: "b", term.POSITION: "p", term.KEY: "k", term.FEATURE: "f", term.ENTRIES: "e"}
RELATIONS = {"identity": "identity", "pfx": "prefix", "across": "across", "all": "all", "top": "top"}


@dataclass(frozen=True)
class Reads:
    """An op's derived reads: its `IndexMap`, per input its dims' `local_along` verdicts (by dim, then one for a dim it
    lacks) and whether its key axis is summed away."""
    index_map: IndexMap
    local: tuple[tuple[dict, bool | None], ...]
    key_consumed: tuple[int, ...]

    def local_along(self, op: Op, dim, index: int) -> bool | None:
        own, absent = self.local[index]
        return own[dim] if dim in own else absent


def feature_labels(t, labels: tuple) -> list:
    """The labels of ``t``'s dims, in its dims' order (each dim its next unused label of that dim)."""
    left = [u for lab in labels if lab.sort == term.FEATURE for u in lab.packed or (lab,)]
    out = []
    for d in t.dims:
        lab = next(lab for lab in left if lab.dim == d)
        left.remove(lab)
        out.append(lab)
    return out


def _inputs(defn: term.Defn) -> dict[int, term.Input]:
    return {t.index: t for t in term.walk(defn.out) if isinstance(t, term.Input)}


def _encode(op: Op, defn: term.Defn) -> str:
    labels: dict[term.Label, int] = {}
    nodes = term.walk(defn.out)
    ids = {id(t): k for k, t in enumerate(nodes)}

    def ls(labs) -> str:
        return " ".join([str(len(labs)), *(str(labels.setdefault(lab, len(labels))) for lab in labs)])

    def ns(ts) -> str:
        return " ".join([str(len(ts)), *(str(ids[id(t)]) for t in ts)])

    def node(t) -> str:
        own = ls(t.labels)
        if isinstance(t, term.Input):
            return f"in {t.index} {own}"
        if isinstance(t, term.Slot):
            return f"slot {own}"
        if isinstance(t, term.Draw):
            return f"draw {own}"
        if isinstance(t, term.Stop):
            return f"stop {own} {ids[id(t.arg)]}"
        if isinstance(t, term.Fold):
            return f"co {own} 0 {ns(t.operands)}"
        if isinstance(t, (term.Param, term.Fac, term.Const, term.Buf, term.Pred)):
            return f"leaf {own}"
        if isinstance(t, term.Ein):
            return f"ein {own} {ns(t.args)}"
        if isinstance(t, term.Co) and t.fn == "where":
            return f"opaque {own} {ns(t.args)}"
        if isinstance(t, term.Co):
            return f"co {own} {int(t.fn == 'mul')} {ns(t.args)}"
        if isinstance(t, term.Red):
            return f"red {own} {ls(t.over)} {ids[id(t.arg)]}"
        if isinstance(t, term.Sel):
            return f"sel {own} {labels.setdefault(t.along, len(labels))} {ids[id(t.arg)]}"
        if isinstance(t, term.Move):
            ix = t.ix
            if isinstance(ix, term.Aff) and ix.axis.sort == term.POSITION:
                frames = ix.frames()
                if all(type(v) is int for frame in frames for v in frame):
                    data = " ".join(str(v) for frame in frames for v in frame)
                    return f"aff {own} {labels[ix.axis]} {labels[ix.window]} {len(frames)} {data} {ids[id(t.args[0])]}"
            return f"opaque {own} {ns(t.args)}"
        if isinstance(t, term.Rec):
            return f"rec {own} {ns(t.args)} {ids[id(t.state)]} {ns(t.at)} {ids[id(t.next)]} {ids[id(t.out)]}"
        raise TypeError(f"{op.kind}: no read encoding of {type(t).__name__}")

    body = [node(t) for t in nodes]
    leaves = _inputs(defn)

    def dims(t, labs) -> str:
        pairs = zip(t.dims, feature_labels(t, labs))
        return " ".join([str(len(t.dims)), *(f"{core._name(d.name)} {labels.setdefault(lab, len(labels))}" for d, lab in pairs)])
    xs = [dims(x, leaves[i].labels) if i in leaves else "0" for i, x in enumerate(op.inputs)]
    y = dims(op.output, defn.out.labels)

    def shown(lab) -> str:
        if lab.shows is None:
            return "-"
        return "all" if lab.shows[0] == "all" else f"w{int(lab.shows[1])}"
    return " ".join(["reads.term", str(len(labels)), *(f"{SORTS[lab.sort]} {shown(lab)}" for lab in labels),
                     str(len(body)), *body, str(ids[id(defn.out)]), str(len(xs)), *xs, y])


def _verdict(token: str) -> bool | None:
    return None if token == "_" else token == "1"


def _top(op: Op, defn: term.Defn) -> Reads:
    return Reads(unknown(op), tuple(({}, None) for _ in op.inputs), ())


@core.verified(_top)
def reads(op: Op, defn: term.Defn) -> Reads:
    tokens = iter(ask(_encode(op, defn)).split())
    maps, local, consumed = [], [], []
    for i in range(int(next(tokens))):
        rel = next(tokens)
        positions = ("window", next(tokens) == "1") if rel == "window" else RELATIONS[rel]
        if next(tokens) != "0":
            raise core.CoreError("a term's map relates no feature")
        passes, detached, lag, unsure = next(tokens) == "1", next(tokens) == "1", int(next(tokens)), next(tokens) == "1"
        keys = next(tokens)
        maps.append(Map(positions, keys, passes=passes, detached=detached, lag=lag, unsure=unsure))
        if next(tokens) == "1":
            consumed.append(i)
        absent = _verdict(next(tokens))
        verdicts = [_verdict(next(tokens)) for _ in range(int(next(tokens)))]
        local.append((dict(zip(op.inputs[i].dims, verdicts)), absent))
    rows = next(tokens)
    return Reads(IndexMap(tuple(maps), None if rows == "_" else int(rows)), tuple(local), tuple(consumed))


def slots(op: Op, defn: term.Defn) -> dict[term.Label, list]:
    """The slots each label names: the output's and inputs' feature axes, the parameter's."""
    groups: dict[term.Label, list] = {}
    for k, lab in enumerate(feature_labels(op.output, defn.out.labels)):
        groups.setdefault(lab, []).append(("out", k))
    for i, leaf in sorted(_inputs(defn).items()):
        for k, lab in enumerate(feature_labels(op.inputs[i], leaf.labels)):
            groups.setdefault(lab, []).append(("in", i, k))
    for t in term.walk(defn.out):
        if isinstance(t, term.Param):
            for lab, slot in zip(t.labels, t.slots):
                if slot is not None:
                    groups.setdefault(lab, []).append(("param", *slot))
    for t in term.walk(defn.out):
        for lab in t.labels:
            if lab.attr:
                attrs = (lab.attr,) if isinstance(lab.attr[0], str) else lab.attr
                for item in attrs:
                    slot = ("attr", *item)
                    if slot not in groups.setdefault(lab, []):
                        groups[lab].insert(0, slot)
            if isinstance(lab.extent, term.Label) and lab.sort == term.FEATURE and lab.extent.dim == lab.dim:
                slots = groups.setdefault(lab.extent, [])
                slots.extend(groups.pop(lab, []))
    return groups


def axis_links(op: Op, defn: term.Defn) -> list[list]:
    """The slots one label names, where it names more than one."""
    return [g for g in slots(op, defn).values() if len(g) > 1]

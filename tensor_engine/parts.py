"""Each disjoint row slice of a parameter's output (a fused projection chunked into q, k, v) held to the maximality it
would have as its own parameter: one rule is maximal once one slice binds, so `check` reports the slices it leaves below
their own bound (`NotMaximal`), and states the sliced parameters it cannot split."""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction

from . import solve
from .assumptions import Assumptions, NotDerived, NotMaximal, Stated
from .graph import Graph, Op, Tensor
from .primitives import of
from .provenance import init_provenance


@dataclass(frozen=True)
class Part:
    param: str      # the parameter it is a part of
    reader: str     # the slice reading its rows


@dataclass(frozen=True)
class Sliced:
    param: str
    root: int                   # index in the graph's ops of its use
    reason: str | None = None   # why it cannot be split (None: it can)


def check(d) -> tuple[list[NotMaximal | NotDerived], tuple[Stated, ...]]:
    """The issues of ``d``'s slices below their own maximum and the statement of the sliced parameters not checked.
    Unchecked is stated, not an issue: the rule stays maximal for its binding slice, only the others' bounds are
    unverified."""
    found = sliced(d.graph)
    unchecked = [s for s in found if s.reason is not None]
    stated = (Stated("slice maximality unchecked", "Each row slice of " + "; ".join(
        f"{s.param} ({s.reason})" for s in unchecked) + " is read as maximal under the parameter's one rule; "
        "only its binding slice is known to be."),) if unchecked else ()
    try:
        below = below_maximum(d, found)
    except solve.Infeasible as error:
        names = tuple(dict.fromkeys(s.param for s in found if s.reason is None))
        return [NotDerived(f"maximality check failed for the slices of {', '.join(names)}: {error}", names)], stated
    by_param: dict[str, list[str]] = {}
    for (part, kind, axis), (at, alone) in below.items():
        to = "without bound" if alone is None else f"to {axis}^{alone}"
        by_param.setdefault(part.param, []).append(
            f"the slice {part.reader} could raise its {'init' if kind == 'sigma' else 'update'} scale from "
            f"{axis}^{at} {to}")
    return [NotMaximal(f"{name}'s one rule binds only some of its row slices: {'; '.join(items)} (the rest held: "
                       "what it would take as its own parameter)", (name,))
            for name, items in by_param.items()], stated


def below_maximum(d, found: list[Sliced]) -> dict[tuple[Part, str, str], tuple[Fraction, Fraction | None]]:
    """(slice, "sigma" or "mu", axis) -> (its exponent in ``d``, its maximum alone; None: unbounded), for the slices of
    the splittable ``found`` (`sliced`) that could grow alone. Raises `solve.Infeasible` if ``d``'s point is not."""
    splittable = [s for s in found if s.reason is None]
    if not splittable:
        return {}
    g, parts, copies = split(d.graph, splittable)
    out = {}
    for (v, axis), alone in solve.maxima_alone(d, g, _aliased(d.assumptions, copies), copies, set(parts)).items():
        at = getattr(d.scales[parts[v.owner].param], v.kind).get(axis)
        if alone is None or alone > at:
            out[parts[v.owner], v.kind, axis] = (at, alone)
    return out


def sliced(graph: Graph) -> list[Sliced]:
    """The parameters whose uses' outputs reach two or more feature slices carrying their rows, each with why it
    cannot be split by them (`split`), if it cannot. Structural; lineage only for those that pass the rest."""
    readers, kept = _readers(graph), _kept(graph)
    uses = Counter(op.param.name for op in graph.ops if op.param is not None)
    roots: dict[str, list[int]] = {}         # each parameter's uses, by index in the ops, most upstream first
    index = {id(op): i for i, op in enumerate(graph.ops)}
    for op in graph.canonical_ops():
        if op.param is not None:
            roots.setdefault(op.param.name, []).append(index[id(op)])
    candidates = {}         # name -> its uses' indices, for those reaching two or more slices
    for name, at in roots.items():
        if len({t for i in at for t in _reached(readers, kept, graph.ops[i].output)}) >= 2:
            candidates[name] = at
    # a use on another's path to the slices (the bias after a projection) is split with it, not on its own
    on_path = {id(op) for at in candidates.values() for path in (_paths(readers, kept, graph.ops[at[0]].output) or ())
               for op in path[:-1]}
    found, pending = [], []
    for name, at in candidates.items():
        root = graph.ops[at[0]]
        if id(root) in on_path:
            continue
        if uses[name] > 1:
            found.append(Sliced(name, at[0], f"shared by {uses[name]} uses"))
        elif root.param.out_dims != root.output.dims:
            found.append(Sliced(name, at[0], "its output's features are not its rows"))
        elif _paths(readers, kept, root.output) is None:
            found.append(Sliced(name, at[0], "a reader on the way to its slices mixes rows or reads another input"))
        else:
            pending.append(Sliced(name, at[0]))
    if pending:
        lineage = init_provenance(graph).lineage
        for s in pending:
            paths = _paths(readers, kept, graph.ops[s.root].output)
            disjoint = _disjoint([lineage[path[-1].output.name].get(s.param) for path in paths])
            found.append(s if disjoint else replace(s, reason="its slices' rows are not known to be disjoint"))
    return found


def split(graph: Graph, splittable: list[Sliced]) -> tuple[Graph, dict[str, Part], dict[str, list[str]]]:
    """A copy of ``graph`` where each slice of each ``splittable`` parameter has its own parameter ``param@slice``,
    copied with the ops between (``tensor@slice``); also each split name's copies (parameters and tensors)."""
    g = copy.deepcopy(graph)
    parts: dict[str, Part] = {}
    copies: dict[str, list[str]] = {}       # a parameter's copies and a tensor's (an op output may share its name)
    for root in [g.ops[s.root] for s in splittable]:        # resolved before any op list changes
        paths = _paths(_readers(g), _kept(g), root.output)
        tree = list(dict.fromkeys([root, *(op for path in paths for op in path[:-1])]))
        made: dict[tuple[int, int], Op] = {}                 # (id of a tree op, path index) -> its copy
        for i, path in enumerate(paths):
            previous, reader = None, path[-1].output.name
            for op in [root, *path[:-1]]:
                if (id(op), i) not in made:
                    made[id(op), i] = _copy(g, op, previous, reader)
                    if op.param is not None:
                        new = made[id(op), i].param = replace(op.param, name=f"{op.param.name}@{reader}")
                        g.params[new.name] = new
                        parts[new.name] = Part(op.param.name, reader)
                        copies.setdefault(op.param.name, []).append(new.name)
                    if made[id(op), i].output.name not in copies.get(op.output.name, ()):
                        copies.setdefault(op.output.name, []).append(made[id(op), i].output.name)
                previous = made[id(op), i].output
            path[-1].inputs = (previous,)                    # the slice reads its own copy
        for op in tree:
            if op.param is not None:
                del g.params[op.param.name]
            del g.tensors[op.output.name]
        g.ops = [new for op in g.ops for new in ([made[k] for k in made if k[0] == id(op)] if op in tree else [op])]
    g.depth_tied |= {c for name in g.depth_tied for c in copies.get(name, ())}
    return g, parts, copies


def _readers(g: Graph) -> dict[str, list[Op]]:
    readers: dict[str, list[Op]] = {}
    for op in g.ops:
        for t in op.inputs:
            readers.setdefault(t.name, []).append(op)
    return readers


def _kept(g: Graph) -> set[str]:
    """Tensors read whole outside the ops (the loss, returned and unit tensors)."""
    return {t.name for t in g.loss_inputs + g.return_inputs + g.unit_tensors}


def _feature_slice(op: Op) -> bool:
    return bool(op.attrs.get("slice")) and "position_index" not in op.attrs


def _reached(readers: dict[str, list[Op]], kept: set[str], t: Tensor) -> set[str]:
    """The feature slices ``t`` reaches through ops carrying its feature coordinates (`Primitive.carried`)."""
    found, todo, seen = set(), [t], set()
    while todo:
        x = todo.pop()
        if x.name in seen or x.name in kept:
            continue
        seen.add(x.name)
        for op in readers.get(x.name, ()):
            if _feature_slice(op):
                found.add(op.output.name)
            elif x in of(op).carried(op):
                todo.append(op.output)
    return found


def _paths(readers: dict[str, list[Op]], kept: set[str], t: Tensor) -> list[list[Op]] | None:
    """The op paths from ``t`` to the feature slices reading it, through entry-preserving single-input ops whose
    parameter (if any) is indexed by their output's features; None if anything else reads it (or it is ``kept``)."""
    if t.name in kept:
        return None
    paths = []
    for op in readers.get(t.name, ()):
        if _feature_slice(op):
            paths.append([op])
            continue
        preserving = of(op).elementwise or of(op).keeps_entries(op)
        if not preserving or op.inputs != (t,) or (op.param is not None and op.param.out_dims != op.output.dims):
            return None
        below = _paths(readers, kept, op.output)
        if below is None:
            return None
        paths += [[op, *path] for path in below]
    return paths or None


def _disjoint(lineages: list) -> bool:
    """Whether the slices read disjoint boxes of the root's source (its rows); unknown (another frame) is not."""
    if any(pieces is None for pieces in lineages):
        return False
    for i, a in enumerate(lineages):
        for b in lineages[i + 1:]:
            if any(p.frame != q.frame or all(max(p0, q0) < min(p1, q1) for (p0, p1), (q0, q1) in zip(p.image, q.image))
                   for p in a for q in b):
                return False
    return True


def _copy(g: Graph, op: Op, source: Tensor | None, reader: str) -> Op:
    """``op`` copied for the path to ``reader``, reading ``source`` (the previous copy; None: its own inputs)."""
    out = Tensor(f"{op.output.name}@{reader}", op.output.dims, None, op.output.encoding, op.output.layout)
    out.source = op.output.source               # a structural copy: the same random source
    made = Op(op.kind, op.inputs if source is None else (source,), out, op.param, dict(op.attrs), op.own_pairs)
    out.producer = made
    g.tensors[out.name] = out
    return made


# `Assumptions` fields by what they hold: parameter or tensor names, (name, setting) pairs, or neither (the
# init-coherent tensors are matched by random source, which a copy shares: `_copy`)
NAMES = ("coherent_averages", "depth_tied", "copy_common", "grown_starts")
PAIRS = ("structures", "update_ranks", "broadcast_means")
UNNAMED = ("update_alignment", "activation_alignment", "gradient_scale", "value_independence", "capture_joint_law",
           "init_coherent", "sinkhorn_defect_decay", "desiderata")


def _aliased(assumptions: Assumptions, copies: dict[str, list[str]]) -> Assumptions:
    """``assumptions`` with each name it holds (`NAMES`, `PAIRS`, the propagation's uses) followed by its copies'."""
    def pairs(value):
        return value + tuple((c, setting) for name, setting in value for c in copies.get(name, ()))

    changed = {f: pairs(getattr(assumptions, f)) for f in PAIRS if getattr(assumptions, f) is not None}
    changed |= {f: value + tuple(c for name in value for c in copies.get(name, ()))
                for f in NAMES if (value := getattr(assumptions, f)) is not None}
    if assumptions.propagation is not None:
        changed["propagation"] = replace(assumptions.propagation, shares=pairs(assumptions.propagation.shares))
    changed = {f: value for f, value in changed.items() if value != getattr(assumptions, f)}
    return replace(assumptions, **changed) if changed else assumptions

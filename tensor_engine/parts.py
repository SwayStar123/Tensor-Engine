"""A parameter's parts: the disjoint row slices of a parameter's output that reach the loss on their own paths (a fused
projection chunked into q, k, v). The derivation gives a parameter one rule, and maximising it stops
at the first binding part: the others can be left below their own bound with nothing reporting it. `starved` checks
every part's maximality: in a copy of the graph where each part is its own parameter (`split`), held at the derived
rules, a part whose init or update scale could grow alone within stability is starved by the shared rule. Where an
exchange symmetry lets one rule meet every part (q against k through their product, v against the output projection)
every part binds and nothing is reported."""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from fractions import Fraction

from . import solve
from .assumptions import Assumptions, NotDerived
from .exponents import Var
from .graph import Graph, Op, Tensor
from .primitives import of
from .provenance import init_provenance


@dataclass(frozen=True)
class Part:
    param: str      # the parameter it is a part of
    reader: str     # the slice reading its rows


def split(graph: Graph) -> tuple[Graph, dict[str, Part], dict[str, list[str]]]:
    """A copy of ``graph`` where each part is its own parameter ``param@slice``: a parameter's use whose output reaches
    only feature slices of disjoint rows, through entry-preserving single-input ops (a bias, an activation, a regroup),
    is copied per slice with those ops (``tensor@slice``). A shared parameter is not split by its uses: a step taken in
    the max of its uses' norms (`overdrive`) sizes each use's update by the governing one, which a copy would not keep.
    Also returns each split name's copies (parameters and tensors)."""
    g = copy.deepcopy(graph)
    parts: dict[str, Part] = {}
    copies: dict[str, list[str]] = {}       # a parameter's copies, and a tensor's (an op output may share its name)

    def alias(name: str, made: str) -> None:
        if made not in copies.setdefault(name, []):
            copies[name].append(made)

    def own(op: Op, original: str, reader: str) -> None:
        op.param = replace(op.param, name=f"{original}@{reader}")
        g.params[op.param.name] = op.param
        parts[op.param.name] = Part(original, reader)
        alias(original, op.param.name)

    uses: dict[str, int] = {}
    for op in g.ops:
        if op.param is not None:
            uses[op.param.name] = uses.get(op.param.name, 0) + 1
    lineage = init_provenance(graph).lineage
    kept = {t.name for t in g.loss_inputs + g.return_inputs + g.unit_tensors}      # read whole outside the ops
    for root in list(g.ops):
        if root not in g.ops or root.param is None or root.param.out_dims != root.output.dims:
            continue
        paths = _paths(_readers(g), kept, root.output)
        if paths is None or len(paths) < 2 or not _disjoint(
                [lineage[path[-1].output.name].get(root.param.name) for path in paths]):
            continue
        tree = list(dict.fromkeys([root, *(op for path in paths for op in path[:-1])]))
        if any(uses[op.param.name] > 1 for op in tree if op.param is not None):
            continue
        made: dict[tuple[int, int], Op] = {}
        for i, path in enumerate(paths):
            previous = None
            for op in [root, *path[:-1]]:
                if (id(op), i) not in made:
                    made[id(op), i] = _copy(g, op, previous, path[-1].output.name)
                    if op.param is not None:
                        own(made[id(op), i], op.param.name, path[-1].output.name)
                    alias(op.output.name, made[id(op), i].output.name)
                previous = made[id(op), i].output
            path[-1].inputs = (previous,)
        for name in dict.fromkeys(op.param.name for op in tree if op.param is not None):
            del g.params[name]
        g.ops = [new for op in g.ops for new in ([made[key] for key in made if key[0] == id(op)] if op in tree
                                                 else [op])]
        for op in tree:
            del g.tensors[op.output.name]
    g.depth_tied |= {c for name in g.depth_tied for c in copies.get(name, ())}
    return g, parts, copies


def _readers(g: Graph) -> dict[str, list[Op]]:
    readers: dict[str, list[Op]] = {}
    for op in g.ops:
        for t in op.inputs:
            readers.setdefault(t.name, []).append(op)
    return readers


def _paths(readers: dict[str, list[Op]], kept: set[str], t: Tensor) -> list[list[Op]] | None:
    """The op paths from ``t`` to the feature slices reading it, through entry-preserving single-input ops whose
    parameter (if any) is indexed by their output's features; None if anything else reads it (or it is ``kept``)."""
    if t.name in kept:
        return None
    paths = []
    for op in readers.get(t.name, ()):
        if op.attrs.get("slice") and "position_index" not in op.attrs:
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


def _copy(g: Graph, op: Op, source: Tensor | None, slice_: str) -> Op:
    """``op`` copied for the path to ``slice_``, reading ``source`` (the previous copy; None: its own inputs)."""
    out = Tensor(f"{op.output.name}@{slice_}", op.output.dims, None, op.output.encoding, op.output.layout)
    out.source = op.output.source               # a structural copy: the same random source
    made = Op(op.kind, op.inputs if source is None else (source,), out, op.param, dict(op.attrs), op.own_pairs)
    out.producer = made
    g.tensors[out.name] = out
    return made


def _aliased(a: Assumptions, copies: dict[str, list[str]]) -> Assumptions:
    """``a`` with every entry naming a split parameter or tensor also given to its copies."""
    def pairs(items):
        return tuple(items) + tuple((c, value) for name, value in items for c in copies.get(name, ()))

    def names(items):
        return None if items is None else tuple(items) + tuple(c for name in items for c in copies.get(name, ()))
    propagation = a.propagation and replace(a.propagation, shares=pairs(a.propagation.shares))
    return replace(a, structures=pairs(a.structures), update_ranks=pairs(a.update_ranks), propagation=propagation,
                   broadcast_means=None if a.broadcast_means is None else pairs(a.broadcast_means),
                   coherent_averages=names(a.coherent_averages), depth_tied=names(a.depth_tied),
                   copy_common=names(a.copy_common), grown_starts=names(a.grown_starts))


@dataclass(frozen=True)
class Starved:
    """A part whose ``kind`` ("sigma": init, "mu": update) scale could grow alone along ``axis`` from ``at`` to ``alone``
    (None: without bound)."""
    part: Part
    kind: str
    axis: str
    at: Fraction
    alone: Fraction | None


def starved(d) -> list[Starved]:
    """The parts of ``d``'s parameters whose init or update exponent could grow alone, every other exponent held at
    ``d``'s rules, within stability: one variable maximised on the LP of `split`'s graph, per scaling axis."""
    g, parts, copies = split(d.graph)
    if not parts:
        return []

    def original(name: str) -> str:
        return parts[name].param if name in parts else name
    a = _aliased(d.assumptions, copies)
    known = solve._known(d.graph, d)
    known.update({c: known[name] for name, cs in copies.items() if name in known for c in cs})
    init_independent_of, init = d.derived_with
    zero = {name for name, p in g.params.items() if p.zero_init or init.get(original(name)) == "zero"}
    grown = {name: scale for name, (_, scale) in d.pretraining.items()}
    grown.update({c: grown[name] for name, cs in copies.items() if name in grown for c in cs})
    built = solve._built(g, a, known, zero, grown, structure=solve._init_structure(g, zero))
    rows, stability = built.rows, built.stability
    variables = sorted({v for expr in [*(e for e, _ in rows), *(x for s in stability for x in s.alternatives)]
                        for v, _ in expr.coeffs}, key=lambda v: (v.kind, v.owner))
    order = solve._objective_order(g, zero)

    def value(v: Var, axis: str) -> Fraction:
        if v.kind == "alpha":
            return d.evaluated_factors[v.owner].get(axis)
        return getattr(d.scales[original(v.owner)], v.kind).get(axis)

    found = []
    for axis in sorted({ax for expr, _ in rows for ax in expr.const.axes}):
        at = {v: value(v, axis) for v in order if v.kind in ("sigma", "mu", "alpha")}
        required = stability + tuple(item for axes, item in built.imposed if axis in axes)
        for v in at:
            # a part's init held by the caller (``init``, ``init_independent_of``) is not the derivation's to raise
            if v.owner not in parts or v.kind == "sigma" and (original(v.owner) in init or axis in init_independent_of):
                continue
            try:
                alone = solve._solve_axis(rows, variables, [v], axis, {u: x for u, x in at.items() if u != v},
                                          required)[v]
            except solve.Unbounded:
                alone = None
            if alone is None or alone > at[v]:
                found.append(Starved(parts[v.owner], v.kind, axis, at[v], alone))
    return found


def issues(d) -> list[NotDerived]:
    """One `NotDerived` per parameter with a starved part (`starved`), naming the fix: one parameter per part."""
    by_param: dict[str, list[str]] = {}
    for s in starved(d):
        what = "init" if s.kind == "sigma" else "update"
        to = "without bound" if s.alone is None else f"to {s.axis}^{s.alone}"
        by_param.setdefault(s.part.param, []).append(
            f"the part read by {s.part.reader} could raise its {what} scale from {s.axis}^{s.at} {to}")
    return [NotDerived(f"coefficients not maximal: {name}'s parts reach the loss on their own paths and its one rule "
                       f"binds only some of them: {'; '.join(items)}; split it into one parameter per part (separate "
                       "modules) to derive each part's rule", (name,))
            for name, items in by_param.items()]

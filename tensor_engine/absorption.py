"""Absorbed changes: parts of an operand's per-step change an op ignores, read forward from the ops' own invariances
(`Primitive.derived_invariance`; e.g. a key bias's change moves the scores by a shift along the keys, which the softmax
ignores). Each source of a tensor's change (a trained parameter, or a stream's change over its blocks) is followed
separately with the kinds all of its contribution is proved to belong to (the exact shifts, `SHIFTS`: the ops'
invariances hold at every operand value, so the contributions telescope), and those some part of it may belong to
(`TRACKED`: besides, any an affine op passes on, a shift along the features where a broadcast creates one, and a
rescaling where such a shift is a factor of a product; elsewhere a part is generic, as onset reads sums). An op absorbs a proved contribution exactly; where it may absorb a
part (a rescaling a norm ignores while its eps is negligible, a shift along the features a LayerNorm centres away), its
attained change and its read of that operand are not known attained. `solve` reads the marks `refresh` sets."""
from __future__ import annotations

from typing import NamedTuple

from . import provenance
from .graph import Graph, Op
from .primitives import of
from .primitives.base import ANY, FEATURES, LOCAL, PARAM, SCALE, SHIFTS
from .rules import operands


TRACKED = SHIFTS | {SCALE, FEATURES}


class Kinds(NamedTuple):
    """The shift kinds all of a source's contribution to a tensor's change is proved to belong to, and those a part of
    it may belong to."""
    proved: frozenset
    part: frozenset


def _ignores(kinds: frozenset, invariant: frozenset) -> bool:
    """Whether a change of one of ``kinds`` to an operand changes the output only within ``invariant``'s class: an exact
    invariance, not one of small changes only (`LOCAL`)."""
    return LOCAL not in invariant and (ANY in invariant or bool(kinds & invariant))


def _read(op: Op) -> bool:
    """Whether ``op``'s own rules are read: not a stream op (it carries the stream's change from every block) nor a
    ranked op (it reads a tensor beyond its inputs, `rules.operands`)."""
    return of(op).stream_role is None and tuple(operands(op)) == tuple(op.inputs)


def _invariant(op: Op, kind: str | None) -> list[frozenset]:
    """Per operand (the parameter last), the changes that change ``op``'s output only by a ``kind`` change (None: not
    at all), at no copy axes."""
    return of(op).derived_invariance(op, frozenset({kind} if kind else ()), [frozenset()] * len(op.inputs))


def contributions(graph: Graph) -> dict[str, dict[str, Kinds]]:
    """Per tensor, each source of its change with its `Kinds`; a source absent from a tensor does not reach it or is
    absorbed on the way. A stream's change may hold the shifts some part of its writes may (to a fixed point)."""
    streams: dict[str, frozenset] = {}
    while True:
        found: dict[str, dict[str, Kinds]] = {t.name: {} for t in graph.tensors.values()}
        for op in graph.ops:
            found[op.output.name] = _through(op, [found[t.name] for t in op.inputs], streams)
        written = dict(streams)
        for op in graph.ops:
            if of(op).stream_role == "update":
                name = Graph.stream_of(op.output).name
                parts = [k.part for t in op.inputs for k in found[t.name].values()]
                written[name] = written.get(name, frozenset()).union(*parts)
        if written == streams:
            return found
        streams = written


def _through(op: Op, ins: list[dict[str, Kinds]], streams: dict[str, frozenset]) -> dict[str, Kinds]:
    own = op.param.name if op.param is not None and op.param.trainable else None
    sources = {s for c in ins for s in c} | ({own} if own else set())
    if not _read(op):
        out = {s: Kinds(frozenset(), frozenset().union(*(c[s].part for c in ins if s in c))) for s in sources}
        if of(op).stream_role is not None:
            stream = Graph.stream_of(op.output).name
            out[f"stream {stream}"] = Kinds(frozenset(), streams.get(stream, frozenset()))
        return out
    invariant = {kind: _invariant(op, kind) for kind in (None, *TRACKED)}
    affine = of(op).affine(op)
    # a broadcast's copies, or a parameter broadcast over some output dims, change alike along those features
    # a parameter multiplying the input, broadcast over some output dims, rescales it alike along them
    spread = own and not _covers(op)
    broadcast = (frozenset({FEATURES}) if of(op).copy_axes(op, repeated=True) else frozenset(),
                 (frozenset({FEATURES}) if spread and affine else frozenset())
                 | (frozenset({SCALE}) if spread and of(op).parameter_multiplied_inputs(op) else frozenset()))

    def proved(s, slots) -> bool:
        return (all(_ignores(c[s].proved, slots[i]) for i, c in enumerate(ins) if s in c)
                and (s != own or _ignores(frozenset({ANY}), slots[-1])))

    # a factor operand's change constant along the features multiplies its value by one number per position: a
    # rescaling (a `PARAM` factor is no operand)
    factors = {j for _, j in of(op).multiplicative_inputs(op) if j != PARAM}

    def part(s, kind) -> bool:
        slots = invariant[kind]
        return (any(_ignores(c[s].part, slots[i]) or affine and kind in c[s].part
                    or kind == SCALE and i in factors and FEATURES in c[s].part for i, c in enumerate(ins) if s in c)
                or s == own and _ignores(frozenset({ANY}), slots[-1]))
    return {s: Kinds(frozenset(k for k in SHIFTS if proved(s, invariant[k])),
                     frozenset(k for k in TRACKED if part(s, k)) | broadcast[0] | (broadcast[1] if s == own else frozenset()))
            for s in sources if not proved(s, invariant[None])}


def _covers(op: Op) -> bool:
    """Whether ``op``'s parameter has every dim of its output."""
    return {d.name for d in op.output.dims} <= {d.name for d in (*op.param.out_dims, *op.param.in_dims)}


def refresh(graph: Graph) -> None:
    """Mark each op that absorbs, or may absorb, part of an operand's change: ``absorbed`` maps the operand's name to
    whether all of its change is absorbed; ``silent``: none of the output changes although an operand or the
    parameter does (`solve._delta_terms` gives it no change; elsewhere the op's attained change and its reads of those
    operands count none of their change)."""
    found = contributions(graph)
    with provenance.refreshing(graph, ("absorbed", "silent")):
        for op in graph.ops:
            op.attrs.pop("absorbed", None)
            op.attrs.pop("silent", None)
            if not _read(op):
                continue
            out, nothing = found[op.output.name], _invariant(op, None)
            absorbed = {t.name: not (found[t.name].keys() & out.keys()) for i, t in enumerate(op.inputs)
                        if any(s not in out or _ignores(k.part, nothing[i]) for s, k in found[t.name].items())}
            if absorbed:
                op.attrs["absorbed"] = absorbed
            if not out and (absorbed or op.param is not None and op.param.trainable):
                op.attrs["silent"] = True

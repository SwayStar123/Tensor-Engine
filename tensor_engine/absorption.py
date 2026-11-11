"""Absorbed changes: parts of an operand's per-step change an op ignores, read forward from the ops' own invariances
(`Primitive.invariance`; e.g. a key bias's change moves the scores by a shift along the keys, which the softmax
ignores). Each source of a tensor's change (a trained parameter, or a stream's change over its blocks) is followed
separately with the shift kinds (`SHIFTS`) all of its contribution is proved to belong to (the ops' invariances hold at
every operand value, so the contributions telescope), and those some part of it may belong to (besides, any an affine
op passes on; elsewhere a part is generic, as onset reads sums). An op absorbs a proved contribution exactly; where it
may absorb a part, its attained change and its read of that operand are unknown. `solve` reads the marks `refresh`
sets."""
from __future__ import annotations

from typing import NamedTuple

from .graph import Graph, Op
from .primitives import of
from .primitives.base import ANY, LOCAL, SHIFTS
from .rules import operands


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
    return of(op).invariance(op, frozenset({kind} if kind else ()), [frozenset()] * len(op.inputs))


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
    invariant = {kind: _invariant(op, kind) for kind in (None, *SHIFTS)}
    affine = of(op).affine

    def proved(s, slots) -> bool:
        return (all(_ignores(c[s].proved, slots[i]) for i, c in enumerate(ins) if s in c)
                and (s != own or _ignores(frozenset({ANY}), slots[-1])))

    def part(s, kind) -> bool:
        slots = invariant[kind]
        return (any(_ignores(c[s].part, slots[i]) or affine and kind in c[s].part for i, c in enumerate(ins) if s in c)
                or s == own and _ignores(frozenset({ANY}), slots[-1]))
    return {s: Kinds(frozenset(k for k in SHIFTS if proved(s, invariant[k])), frozenset(k for k in SHIFTS if part(s, k)))
            for s in sources if not proved(s, invariant[None])}


def refresh(graph: Graph) -> None:
    """Mark each op that absorbs, or may absorb, part of an operand's change: ``absorbed`` maps the operand's name to
    whether all of its change is absorbed; ``silent``: none of the output changes although an operand or the
    parameter does (`solve._delta_terms` gives it no change; elsewhere the op's attained change and its reads of those
    operands count none of their change)."""
    found = contributions(graph)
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

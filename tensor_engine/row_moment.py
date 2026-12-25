"""Row-moment certificates at init: per row (a tensor's entries over trailing dims) its kind, which the verified core
bounds (`Core/RowMoment.lean`, `Proofs/Core/RowMoment.lean`: `sound`, `read_sound`). Only the kinds are read here
(each op's law, trusted like its node line); freshness, flips and the bounds are the core's."""
from __future__ import annotations

from fractions import Fraction

from . import core, measurable, provenance
from .graph import Tensor


def _kind(d, t: Tensor, over: tuple, zeros) -> tuple[str, list[tuple[Tensor, tuple]]] | None:
    """The kind of ``t``'s rows over ``over`` and the rows it reads (None: no kind)."""
    from .defn import laws, structure
    from .defn.init import _projection_shape, passed_row
    from .defn.memo import term_for
    from .primitives import of
    from .primitives.base import unknown_value
    op = t.producer
    if op is None or not over or t.dims[-len(over):] != over:
        return None
    if zeros[t.name]:
        return "zero", []
    rule = of(op)
    definition = term_for(rule, op)
    if definition is None:
        return None
    y = definition.out
    if (x := passed_row(op, y, over)) is not None:
        return "radial", [x]
    if p := laws.matrix(op, y):
        if not _projection_shape(op, p, over, measurable.rows(d).facts):
            return None
        return ("draw", []) if p.lookup else ("linear", [(op.inputs[0], p.fan)])
    if (slots := structure.summed_inputs(y)) is not None:
        return "sum", [(op.inputs[i], over) for i in slots]
    known_gain = op.param is None or unknown_value(op) is None
    if (x := statistic_row(op, over)) is not None and known_gain and rule.row_multiple(op, over):
        return "radial", [x]
    return None


def bounds(d, asked: list[tuple[Tensor, tuple]]) -> list[Fraction | None]:
    """Per asked row, q with (E m^2)^1/2 <= q E m at init, E m > 0 (None: not derived, or no core)."""
    if not core.available():
        return [None] * len(asked)
    from . import certificate, onset
    init = provenance.zero_set(d)
    lines: list[str] = []
    index: dict[tuple, int | None] = {}
    with provenance.scoped(init):
        zero = provenance.zero_params(d.graph, init)
        zeros = onset.zero_at_init(d.graph, zero)[1]

        def row(t: Tensor, over: tuple) -> int | None:
            key = (t.name, tuple(over))
            if key not in index:
                index[key] = None       # a row reading itself has no kind
                found = _kind(d, t, key[1], zeros)
                reads = None if found is None else [row(x, o) for x, o in found[1]]
                if reads is not None and None not in reads:
                    counted = [str(len(reads))] if found[0] == "sum" else []
                    lines.append(" ".join(["moment-row", certificate.token(t.name), found[0], *counted,
                                           *map(str, reads)]))
                    index[key] = len(lines) - 1
            return index[key]

        rows = [row(t, over) for t, over in asked]
        graph = certificate.overlap_lines(d.graph, zero)
    asks = [f"moment-ask {i}" for i in rows if i is not None]
    replies = iter(core.ask("\n".join(["row-moment", *graph, *lines, *asks])).splitlines() if asks else [])
    found = []
    for i in rows:
        reply = None if i is None else next(replies)
        found.append(None if reply in (None, "_") else Fraction(*map(int, reply.split())))
    return found


def statistic_row(op, over: tuple) -> tuple[Tensor, tuple] | None:
    """The input row whose uncentred mean square (or sum of squares) is ``op``'s floored statistic over ``over``."""
    from .defn import laws
    from .defn.memo import term_for
    from .primitives import of
    definition = term_for(of(op), op)
    r = None if definition is None else laws.radial(definition.out)
    if r is None or r.centred or of(op).floor_rows(op) != over:
        return None
    return op.inputs[r.source.index], over


def floors(d) -> dict:
    """Per floored op, by output name, the bound of its statistic's row (`statistic_row`) where derived."""
    from .primitives import of
    asked = [(op, x) for op in d.graph.ops if (over := of(op).floor_rows(op)) and (x := statistic_row(op, over))]
    return {op.output.name: q for (op, _), q in zip(asked, bounds(d, [x for _, x in asked])) if q is not None}

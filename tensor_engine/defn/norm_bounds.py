"""Render Core.NormBounds lines over Bound DAGs. No feature or key-axis inference:
an accepted rule reads and returns the maximum over *all* entries."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from .. import core
from ..errors import DerivationError
from ..graph import Dim
from ..lipschitz import Bound, Measured, OpBound, UNIT_BOUND, ZERO, const, factor, no_rule
from ..param_geometry import use_norm
from . import term
from .memo import term_for
from .reads import valued
from .structure import parameter


@dataclass(frozen=True)
class Result:
    bound: OpBound
    layouts: bool  # only this result is placement independent; not evidence for layout_of


def _extra(node, ctx):
    match node:
        case term.Sel():
            return f"k {node.resolve(ctx)} {int(node.finite)}"
        case term.Red(first=first) if first is not None:
            return "first"
        case term.Param(differential=delta) if delta is not None:
            return "differential"
        case term.Buf(moving=True):
            return "moving"
        case term.Co(attr=attr) if attr is not None:
            return "attribute"
        case term.Const(labels=(), value=value) if callable(value):
            v = node.resolve(ctx)
            if isinstance(v, (int, float, Fraction)) and math.isfinite(v):
                return f"c {core._fraction(Fraction(v))}"
    return "_"


def _extent(label, ctx):
    x = label.dim if label.extent == "infer" else label.extent
    if isinstance(x, Dim):
        return ctx.size(x)
    return x if isinstance(x, int) else 0


def _wire(op, definition, ctx):
    from ..primitives.base import visible_keys
    body, labels = valued(op, definition, "norm.bounds")
    nodes = term.walk(definition.out)
    geometry = "_ 0 0 0"
    if op.param is not None:
        norm = use_norm(op)
        crop = parameter(definition.out).crop
        geometry = f"{norm.kind} {int(norm.slice is not None)} {int(crop is not None)} {ctx.numel(op.param.shape)}"
    masks = (str(int(visible_keys(t) is not None)) for t in op.inputs)
    return " ".join((body, geometry, *masks, str(len(labels)), *(str(_extent(l, ctx)) for l in labels),
                     *(_extra(node, ctx) for node in nodes))), len(nodes)


def _line(words, values, sources, op, ctx):
    """The magnitude and weighted incoming edges of Line.eval. Relative intermediates'
    magnitude fields are never read by an absolute bound."""
    cmd, *args = words
    unknown = f"{op.output.name}: growth of the norm witness not derived"
    match cmd, list(map(int, args)):
        case "c", [num, den]:
            return const(abs(num / den), unknown), ()
        case "f", []:
            return factor(ctx, op), ()
        case "i", [port, k]:
            scale = UNIT_BOUND if k == 1 and port < len(op.inputs) else const(k, unknown)
            return sources[port] * scale, ((~port, scale),)
        case "=", [a]:
            return values[a], ((a, UNIT_BOUND),)
        case "s", [a, k]:
            scale = const(k, unknown)
            return values[a] * scale, ((a, scale),)
        case "*", [a, b, k]:
            scale = const(k, unknown)
            return values[a] * values[b] * scale, ((a, values[b] * scale), (b, values[a] * scale))
        case "u", [a, b]:
            return UNIT_BOUND, ((a, UNIT_BOUND), (b, UNIT_BOUND))
        case "+", [a, b]:
            return values[a] + values[b], ((a, UNIT_BOUND), (b, UNIT_BOUND))
        case "j", refs:
            return sum((values[a] for a in refs), ZERO), tuple((a, UNIT_BOUND) for a in refs)
    raise core.CoreError("malformed norm line")


def _render(reply, count, op, xs, weight, ctx):
    lines = reply.split(";")
    if len(lines) != count:
        raise core.CoreError("norm program length does not match the term")
    sizes = [x.size_in("max") for x in xs]
    if op.param is not None:
        sizes.append(weight)
    values, edges = [], []
    for line in lines:
        size, local = _line(line.split(), values, sizes, op, ctx)
        values.append(size)
        edges.append(local)
    # Transpose the linear part once, even for an aliased input or a shared denominator.
    adj = [ZERO] * count
    adj[-1] = UNIT_BOUND
    change = [ZERO] * len(sizes)
    for i in reversed(range(count)):
        for a, scale in edges[i]:
            if a < 0:
                change[~a] += adj[i] * scale
            else:
                adj[a] += adj[i] * scale
    return OpBound(("max",) * len(xs), tuple(change[:len(xs)]), values[-1], "max",
                   None if op.param is None else change[-1])


def read(primitive, op, xs: list[Measured], weight: Bound | None, ctx, query: Callable[[str], str]) -> Result:
    """The standalone parser is injected until the query is registered."""
    def unknown(reason):
        return Result(no_rule(op, reason), False)

    if not core.available():
        return unknown(core.UNAVAILABLE.name)
    try:
        definition = term_for(primitive, op)
        if definition is None:
            return unknown("no term")
        wire, count = _wire(op, definition, ctx)
    except (DerivationError, ValueError) as error:
        return unknown(f"no norm observation: {error}")
    reply = query(wire)
    if reply == "?":
        return unknown("unsupported norm program")
    return Result(_render(reply, count, op, xs, weight, ctx), True)

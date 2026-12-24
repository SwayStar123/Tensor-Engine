"""Where an executed scalar function is not smooth, against its declared kinks (`Primitive.kinked`).

Float64 values and autograd derivatives on a grid of step 2 SPAN / (POINTS - 1) over [-SPAN, SPAN] and SPAN past each
declared point. An interval jumps where phi' at an inner point (SPLIT of the way, not a dyadic point) leaves the line
through its ends' by more than BAND of a jump at that split, or phi's change leaves the trapezoid's by more than BAND
(both against max(1, |values|); a smooth piece's shrink with the width squared, a jump's do not); its jumping parts
are split again, all at once, down to WIDTH. Seen: a jump of phi or phi' above BAND, a non-finite phi' inside phi's
domain (finite phi). A declared kink needs finite phi and phi' on both sides. Not seen: jumps below BAND (absolute
where values are under 1), two jumps cancelling within one interval, anything past the span or within two grid steps
of the domain's edge (a pole on a grid point is an edge). A smooth piece with |phi'''| above ~BAND / WIDTH^2 reads as
a jump; a fast-oscillating one (sin(500 x): seconds) is slow."""
from __future__ import annotations

import math
from collections.abc import Callable

import torch

from .checks import Guarded, guard

BAND = 1e-3
WIDTH = 1e-9
SPAN = 32.0
POINTS = 64001
SPLIT = math.sqrt(2) - 1

Point = tuple[float, float, float]       # (x, phi(x), phi'(x))
Span = tuple[Point, Point, Point]        # an interval's ends and inner point


def _evaluate(fn: Callable, xs) -> list[Point]:
    """One executed call of ``fn`` (entrywise) on the float64 vector of ``xs``; phi' = 0 through a detached output."""
    with torch.enable_grad():
        t = torch.tensor(list(xs), dtype=torch.float64, requires_grad=True)
        out = fn(t)
        dy = torch.autograd.grad(out.sum(), t, allow_unused=True)[0] if out.requires_grad else None
    slopes = [0.0] * len(t) if dy is None else dy.tolist()
    return list(zip(t.tolist(), out.detach().tolist(), slopes))


def _finite(*points: Point) -> bool:
    return all(math.isfinite(v) for p in points for v in p)


def _scale(*values: float) -> float:
    return max(1.0, *map(abs, values))


@guard(Guarded.COEFFICIENT)
def _step(a: Point, b: Point) -> str | None:
    """What jumps from ``a`` to ``b`` beyond the band: phi' (its change), phi (its change past the trapezoid's)."""
    (xa, va, da), (xb, vb, db) = a, b
    if abs(db - da) > BAND * _scale(da, db):
        return "phi'"
    if abs(vb - va - (xb - xa) * (da + db) / 2) > BAND * _scale(va, vb):
        return "phi"
    return None


@guard(Guarded.COEFFICIENT)
def _jumps(span: Span) -> str | None:
    """What jumps in the interval beyond the band: phi' (off the line through its ends'), phi (past the trapezoid)."""
    (xa, va, da), (xm, _, dm), (xb, vb, db) = span
    w = (xm - xa) / (xb - xa)
    if abs(dm - (1 - w) * da - w * db) > min(w, 1 - w) * BAND * _scale(da, dm, db):
        return "phi'"
    if abs(vb - va - (xb - xa) * (da + db) / 2) > BAND * _scale(va, vb):
        return "phi"
    return None


def _inner(a: float, b: float) -> float:
    return a + SPLIT * (b - a)


def _bisected(fn: Callable, spans: list[Span]) -> list[str]:
    """Each jump, or non-finite point, within the jumping ``spans``: their jumping parts, level by level."""
    found = []
    spans = [s for s in spans if _jumps(s)]
    while spans:
        found += [f"{_jumps(s)} jumps at {s[1][0]:.6g}" for s in spans if s[2][0] - s[0][0] <= WIDTH]
        spans = [s for s in spans if s[2][0] - s[0][0] > WIDTH]
        inner = _evaluate(fn, [_inner(*x) for s in spans for x in ((s[0][0], s[1][0]), (s[1][0], s[2][0]))])
        parts = [p for s, q1, q2 in zip(spans, inner[::2], inner[1::2]) for p in ((s[0], q1, s[1]), (s[1], q2, s[2]))]
        found += [f"phi' not finite at {p[1][0]:.6g}, inside phi's domain" for p in parts if not _finite(p[1])]
        spans = [p for p in parts if _finite(p[1]) and _jumps(p)]
    return found


def _grid(declared: tuple[float, ...]) -> list[float]:
    low = min((-SPAN, *(x - SPAN for x in declared)))
    high = max((SPAN, *(x + SPAN for x in declared)))
    step = (high - low) / (POINTS - 1)
    grid = {x for x in (low + k * step for k in range(POINTS)) if all(abs(x - d) >= 2 * WIDTH for d in declared)}
    return sorted(grid | {d + s * WIDTH for d in declared for s in (-1, 1)})


def _spans(fn: Callable, declared: tuple[float, ...]) -> tuple[list[Span], list[str]]:
    """The grid's intervals inside phi's domain, off its edges and the declared kinks; and its non-finite phi'."""
    xs = _grid(declared)
    points = _evaluate(fn, [x for pair in zip(xs, [_inner(a, b) for a, b in zip(xs, xs[1:])] + [xs[-1]]) for x in pair])
    ends, mids = points[::2], points[1::2]
    inside = [math.isfinite(p[1]) for p in ends]
    if not any(inside):
        return [], ["no scanned point in phi's domain"]
    edge = [k > 0 and not inside[k - 1] or k + 1 < len(ends) and not inside[k + 1] for k in range(len(ends))]
    found = [f"phi' not finite at {x:.6g}, inside phi's domain" for k, (x, _, d) in enumerate(ends)
             if inside[k] and not edge[k] and not math.isfinite(d)]
    across = {(d - WIDTH, d + WIDTH) for d in declared}
    spans = [(a, m, b) for k, (a, m, b) in enumerate(zip(ends, mids, ends[1:]))
             if _finite(a, m, b) and not (edge[k] or edge[k + 1]) and (a[0], b[0]) not in across]
    return spans, found


@guard(Guarded.COEFFICIENT)
def check_kinks(fn: Callable, declared: tuple[float, ...]) -> list[str]:
    """Each undeclared jump or non-finite phi' of the executed ``fn`` (entrywise on a float64 vector), and each declared
    kink where nothing jumps or phi is not finite."""
    spans, found = _spans(fn, declared)
    found += [f"{jump}, not declared" for jump in dict.fromkeys(_bisected(fn, spans))]
    at = _evaluate(fn, [d + s * WIDTH for d in declared for s in (-1, 1)]) if declared else []
    for d, a, b in zip(declared, at[::2], at[1::2]):
        if not _finite(a, b):
            found.append(f"declared kink at {d:g}: phi or phi' not finite there")
        elif not _step(a, b):
            found.append(f"declared kink at {d:g}: nothing jumps")
    return found


def null_residual(fn: Callable, declared: tuple[float, ...]) -> float:
    """The largest relative quantity `_jumps` compares with BAND, on a `WIDTH` interval at each scanned interval's
    start (where jumps are reported): the band's null."""
    spans, _ = _spans(fn, declared)
    xs = [x for a, _, _ in spans for x in (a[0], _inner(a[0], a[0] + WIDTH), a[0] + WIDTH)]
    points = _evaluate(fn, xs)
    worst = 0.0
    for (xa, va, da), (xm, vm, dm), (xb, vb, db) in zip(points[::3], points[1::3], points[2::3]):
        if all(map(math.isfinite, (va, vm, vb, da, dm, db))):
            w = (xm - xa) / (xb - xa)
            worst = max(worst, abs(dm - (1 - w) * da - w * db) / min(w, 1 - w) / _scale(da, dm, db),
                        abs(vb - va - (xb - xa) * (da + db) / 2) / _scale(va, vb))
    return worst

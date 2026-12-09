"""Where an executed scalar function is not smooth, against its declared kinks (`Primitive.kinked`).

Float64 values and autograd derivatives on a grid of step 2 SPAN / (POINTS - 1) over [-SPAN, SPAN] and SPAN past each
declared point, bisected to WIDTH. Seen: a jump of phi or phi' above BAND (relative), a non-finite phi' inside phi's
domain (finite values). Not seen: smaller jumps, two jumps cancelling within one grid step, anything past the span or
at the domain's edge. A smooth piece with |phi''| above BAND / WIDTH reads as a jump."""
from __future__ import annotations

import math
from collections.abc import Callable

import torch

BAND = 1e-3
WIDTH = 1e-9
SPAN = 32.0
POINTS = 64001

Point = tuple[float, float, float]       # (x, phi(x), phi'(x))


def _evaluate(fn: Callable, xs) -> list[Point]:
    """One executed call of ``fn`` (entrywise) on the float64 vector of ``xs``; phi' = 0 through a detached output."""
    with torch.enable_grad():
        t = torch.tensor(list(xs), dtype=torch.float64, requires_grad=True)
        out = fn(t)
        dy = torch.autograd.grad(out.sum(), t, allow_unused=True)[0] if out.requires_grad else None
    slopes = [0.0] * len(t) if dy is None else dy.tolist()
    return list(zip(t.tolist(), out.detach().tolist(), slopes))


def _scale(*values: float) -> float:
    return max(1.0, *map(abs, values))


def _jump(a: Point, b: Point) -> str | None:
    """What jumps between ``a`` and ``b`` beyond the band: phi' (its change), phi (its change past the trapezoid's)."""
    (xa, va, da), (xb, vb, db) = a, b
    if abs(db - da) > BAND * _scale(da, db):
        return "phi'"
    if abs(vb - va - (xb - xa) * (da + db) / 2) > BAND * _scale(va, vb):
        return "phi"
    return None


def _jumps_between(fn: Callable, a: Point, b: Point) -> list[str]:
    """Each jump, or non-finite phi', in (a, b): bisect every half that jumps."""
    found = _jump(a, b)
    if found is None:
        return []
    if b[0] - a[0] <= WIDTH:
        return [f"{found} jumps at {(a[0] + b[0]) / 2:.6g}"]
    (mid,) = _evaluate(fn, ((a[0] + b[0]) / 2,))
    if not math.isfinite(mid[1] + mid[2]):
        return [f"phi or phi' not finite at {mid[0]:.6g}, inside phi's domain"]
    return _jumps_between(fn, a, mid) + _jumps_between(fn, mid, b)


def _grid(declared: tuple[float, ...]) -> list[float]:
    low = min((-SPAN, *(x - SPAN for x in declared)))
    high = max((SPAN, *(x + SPAN for x in declared)))
    step = (high - low) / (POINTS - 1)
    grid = {x for x in (low + k * step for k in range(POINTS)) if all(abs(x - d) >= 2 * WIDTH for d in declared)}
    return sorted(grid | {d + s * WIDTH for d in declared for s in (-1, 1)})


def check_kinks(fn: Callable, declared: tuple[float, ...]) -> list[str]:
    """Each undeclared jump or non-finite phi' of the executed ``fn`` (entrywise on a float64 vector), and each declared
    kink where nothing jumps."""
    points = _evaluate(fn, _grid(declared))
    inside = [math.isfinite(v) for _, v, _ in points]
    if not any(inside):
        return ["no scanned point in phi's domain"]
    edge = [k > 0 and not inside[k - 1] or k + 1 < len(points) and not inside[k + 1] for k in range(len(points))]
    found = [f"phi' not finite at {x:.6g}, inside phi's domain" for k, (x, _, d) in enumerate(points)
             if inside[k] and not edge[k] and not math.isfinite(d)]
    across = {(x - WIDTH, x + WIDTH) for x in declared}
    for a, b in zip(points, points[1:]):
        if (a[0], b[0]) not in across and all(map(math.isfinite, a + b)):
            found += [f"{jump}, not declared" for jump in _jumps_between(fn, a, b)]
    pairs = _evaluate(fn, [x + s * WIDTH for x in declared for s in (-1, 1)]) if declared else []
    found += [f"declared kink at {x:g}: nothing jumps" for x, a, b in zip(declared, pairs[::2], pairs[1::2])
              if all(map(math.isfinite, a + b)) and _jump(a, b) is None]
    return found


def null_residual(fn: Callable, declared: tuple[float, ...]) -> float:
    """The largest relative change `_jump` reads over one `WIDTH` step of the grid off the declared kinks (each
    criterion's quantity over its scale): the band's null."""
    xs = [x for x in _grid(declared) if not any(x <= d <= x + WIDTH for d in declared)]
    points = _evaluate(fn, [y for x in xs for y in (x, x + WIDTH)])
    worst = 0.0
    for (xa, va, da), (xb, vb, db) in zip(points[::2], points[1::2]):
        if all(map(math.isfinite, (va, vb, da, db))):
            worst = max(worst, abs(db - da) / _scale(da, db),
                        abs(vb - va - (xb - xa) * (da + db) / 2) / _scale(va, vb))
    return worst

"""Where an executed scalar function's derivative jumps, checked against its declared kinks (`Primitive.kinked`): one-
sided derivatives from float64 autograd, a dense scan between the declared points, bisection down to `WIDTH`."""
from __future__ import annotations

from collections.abc import Callable

import torch

BAND = 1e-3         # a jump: |phi'(b+) - phi'(b-)| > BAND max(1, |phi'|) at width WIDTH
WIDTH = 1e-9        # a smooth piece moves its derivative by ~ WIDTH |phi''| there (`null_residual`)
SPAN = 8.0          # scanned: [-SPAN, SPAN] and SPAN past every declared point
POINTS = 2001


def _derivatives(fn: Callable, xs) -> list[float]:
    """phi'(x) for each x, through one executed call on the float64 vector of them (``fn`` maps entrywise)."""
    with torch.enable_grad():
        t = torch.tensor(list(xs), dtype=torch.float64, requires_grad=True)
        out = fn(t).sum()
        if not out.requires_grad:
            return [0.0] * len(t)        # a detached output: phi' = 0
        (dy,) = torch.autograd.grad(out, t, allow_unused=True)
    return [0.0] * len(t) if dy is None else dy.tolist()


def _relative(da: float, db: float) -> float | None:
    """|db - da| relative to max(1, |phi'|); None off phi's domain (a non-finite derivative)."""
    if not (abs(da) < float("inf") and abs(db) < float("inf")):
        return None
    return abs(db - da) / max(1.0, abs(da), abs(db))


def _jumps_between(fn: Callable, a: float, b: float, da: float, db: float) -> list[float]:
    """Points in (a, b) where phi' jumps: bisect every half whose ends differ by more than the band."""
    found = _relative(da, db)
    if found is None or found <= BAND:
        return []
    if b - a <= WIDTH:
        return [(a + b) / 2]
    m = (a + b) / 2
    (dm,) = _derivatives(fn, (m,))
    return _jumps_between(fn, a, m, da, dm) + _jumps_between(fn, m, b, dm, db)


def _scanned(declared: tuple[float, ...]) -> list[float]:
    low = min((-SPAN, *(x - SPAN for x in declared)))
    high = max((SPAN, *(x + SPAN for x in declared)))
    step = (high - low) / (POINTS - 1)
    return sorted({low + k * step for k in range(POINTS)} | set(declared))


def check_kinks(fn: Callable, declared: tuple[float, ...]) -> list[str]:
    """Each undeclared point where the executed ``fn``'s derivative jumps, and each declared kink where it does not
    (``fn`` maps a float64 vector entrywise)."""
    points = _scanned(declared)
    ends = [(a + WIDTH * (a in declared), b - WIDTH * (b in declared)) for a, b in zip(points, points[1:])]
    slopes = _derivatives(fn, [x for end in ends for x in end])
    found = [f"phi' jumps at {x:.6g}, not declared" for k, (a, b) in enumerate(ends)
             for x in _jumps_between(fn, a, b, slopes[2 * k], slopes[2 * k + 1])]
    at = _derivatives(fn, [x + side * WIDTH for x in declared for side in (-1, 1)]) if declared else []
    for k, x in enumerate(declared):
        jump = _relative(at[2 * k], at[2 * k + 1])
        if jump is not None and jump <= BAND:
            found.append(f"declared kink at {x:g}: phi' does not jump")
    return found


def null_residual(fn: Callable, declared: tuple[float, ...]) -> float:
    """The largest relative derivative change over a `WIDTH` step of the scanned grid off the declared kinks: the
    band's null."""
    xs = [x for x in _scanned(()) if not any(x <= d <= x + WIDTH for d in declared)]
    slopes = _derivatives(fn, [y for x in xs for y in (x, x + WIDTH)])
    found = (_relative(slopes[2 * k], slopes[2 * k + 1]) for k in range(len(xs)))
    return max((j for j in found if j is not None), default=0.0)

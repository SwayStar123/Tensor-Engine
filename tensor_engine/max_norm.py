"""DUAL's step in the max of a parameter's use norms (`param_geometry.ParamNorm.uses`: a tied lookup and head, a packed
bias's slices), each a `UnitBall` on the use's part of the (rows, cols) view.

On each group of uses with overlapping parts, the use that governs it along the scaling axes (`ParamNorm.governs`) has
C = max_j sup_D n_j(D) / n_k(D) (`bound`) at the executed sizes. The step is its own step rescaled into every ball
(`rescaled`): for an exact own step within max(1, C) of steepest descent, and steepest when C <= 1 (claim
`max_norm_step` (g)). The executed own step is damped and, for an operator norm, Newton-Schulz's, so the guarantee is
for that idealisation (tested only at a 2 x 5 tied view, against Newton-Schulz's band). The exact norms cost an
eigendecomposition of the Gram matrix per operator use. ``solve`` (`Dual.solve`): where C > 1, an ADMM solve stopped at
a certified gap (`certified`); where C <= 1, the own step.
"""
from __future__ import annotations

import math
from functools import cache

from .claims import MAX_NORM_STEP
from .errors import DerivationError
from .param_geometry import slice_bounds
from .unit_ball import UnitBall

ITERATIONS = 20000          # the ADMM solve's cap; checked every `CHECK` iterations
CHECK = 10
TOLERANCE = 1e-12           # a log bound counted as <= 0 at executed sizes (rounding of equal scales)


def bound(j: UnitBall, k: UnitBall, view_j, view_k):
    """log of an upper bound on sup_D n_j(D) / n_k(D) over D on use j's (rows, cols) part (sizes as logs: floats or
    exponents; ``view_k``: use k's own part, which sets its scale), attained in every case (claim `max_norm_step`
    (a)-(e))."""
    rows, cols = view_j
    ratio = j.scale(*view_j) - k.scale(*view_k)
    if j.blocks == "entries" or k.blocks == "matrix" or j.blocks == k.blocks:
        return ratio
    if j.axis is not None:
        count = view_j[j.axis]                 # its length: against the largest entry or line across it
    elif k.axis is not None:
        count = view_j[1 - k.axis]             # the number of lines: the operator norm against the largest one
    else:
        count = rows + cols                    # the operator norm against the largest entry
    return ratio + count * MAX_NORM_STEP.coef(0, "size")


def _groups(parts) -> list[list[int]]:
    """The uses' indices grouped by overlapping (lo, hi) parts, in order of their starts."""
    groups, end = [], None
    for i in sorted(range(len(parts)), key=lambda i: parts[i]):
        if groups and parts[i][0] < end:
            groups[-1].append(i)
            end = max(end, parts[i][1])
        else:
            groups.append([i])
            end = parts[i][1]
    return groups


def _logs(balls, views, parts, k, group):
    """log bounds on n_j / n_k for j in the group (on j's view); None if some j's part is not inside k's."""
    if any(parts[j][0] < parts[k][0] or parts[k][1] < parts[j][1] for j in group):
        return None
    return [bound(balls[j], balls[k], views[j], views[k]) for j in group]


def governing(balls, views, parts, at_most_one) -> list[tuple[list[int], int | None]]:
    """Per group of overlapping parts: (its uses, the first one whose norm bounds every other one's there, or None).
    ``views``: each use's (rows, cols) logs; ``at_most_one``: whether a log bound is <= 0."""
    out = []
    for group in _groups(parts):
        logs = {k: _logs(balls, views, parts, k, group) for k in group}
        out.append((group, next((k for k in group if logs[k] is not None and all(map(at_most_one, logs[k]))), None)))
    return out


@cache
def plan(uses, rows: int, cols: int) -> tuple:
    """Per group of overlapping parts on an executed (rows, cols) view: ((lo, hi), its uses as (ball, part within it),
    the governing use (`ParamNorm.governs`, the derived one at every size), log C)."""
    parts = [slice_bounds(use.slice, cols) for use in uses]
    views = [(math.log(rows), math.log(hi - lo)) for lo, hi in parts]
    balls = [UnitBall.of(use.kind, use.flipped) for use in uses]
    out = []
    for group in _groups(parts):
        leads = [k for k in group if uses[k].governs]
        logs = _logs(balls, views, parts, leads[0], group) if len(leads) == 1 else None
        if logs is None:
            raise DerivationError(f"dual: uses {[uses[k].reason for k in group]} have no single governing use whose "
                                  "part holds the others' (`ParamNorm.governs`, set by `param_geometry`)")
        lead = leads[0]
        lo, hi = min(parts[i][0] for i in group), max(parts[i][1] for i in group)
        local = tuple((balls[i], (parts[i][0] - lo, parts[i][1] - lo)) for i in group)
        out.append(((lo, hi), local, uses[lead], max(logs)))
    return tuple(out)


def solves(uses, rows: int, cols: int) -> bool:
    """Whether the ADMM solve applies at these sizes: some group's governing use has C > 1."""
    return any(span > TOLERANCE for *_, span in plan(uses, rows, cols))


def step(uses, u, own, eps: float, solve: bool, gap: float):
    """The step of the gradient ``u`` (a (rows, cols) view): per group, the governing use's own step (``own(use, g)``,
    damped by eps) `rescaled`; with ``solve``, where C > 1 `certified` times one factor `_damping`."""
    import torch
    pieces, at = [], 0
    for (lo, hi), local, lead, span in plan(uses, *u.shape):
        g = u[:, lo:hi]
        if solve and span > TOLERANCE:
            damping = _damping(UnitBall.of(lead.kind, lead.flipped), g, eps)
            piece = certified(local, _unit_frobenius(g), gap).to(u.dtype) * damping
        else:
            piece = rescaled(local, own(lead, g))
        pieces += [torch.zeros_like(u[:, at:lo]), piece]
        at = hi
    return torch.cat(pieces + [torch.zeros_like(u[:, at:])], dim=1)


def within_uses(uses, a):
    """The tangent step ``a`` of the governing use's ball divided by max(1, max_j n_j(a)): still tangent, in every
    use's ball, with claim `max_norm_step` (g)'s guarantee (`rescaled`, P the tangent space). ``a`` without ``uses``."""
    if not uses:
        return a
    groups = plan(uses, *a.shape)
    if len(groups) != 1:
        raise ValueError(f"{MAX_NORM_STEP.name} (g): one governing use's step is rescaled, not {len(groups)} "
                         "groups' (disjoint slices)")
    return rescaled(groups[0][1], a)


def rescaled(local, d):
    """d / max(1, max_j n_j(d)): in every use's ball exactly (to rounding; operator norms in float64, the others in
    at least float32); d itself if it already is. Claim `max_norm_step` (g) for ``d`` the governing use's step."""
    import torch
    if not local:
        raise ValueError(f"{MAX_NORM_STEP.name} (g): a rescaling needs the governing use's ball")
    x = d.to(torch.promote_types(d.dtype, torch.float32))
    size = torch.stack([ball.norm(x[:, lo:hi]) for ball, (lo, hi) in local]).max()
    return (x / size.clamp_min(1.0)).to(d.dtype)


def _damping(ball: UnitBall, g, eps: float) -> float:
    """m / (m + eps), m ||g||_F (an operator norm) or the largest line's norm; 1 for the undamped sign. One factor on
    the whole solved step: the own step damps each line by its own norm and Newton-Schulz takes g / (||g||_F + eps), so
    the two differ where eps is comparable to ||g|| (a stated deviation of the solve)."""
    if ball.blocks == "entries":
        return 1.0
    m = (g.norm() if ball.blocks == "matrix" else g.norm(dim=ball.axis).max()).item()
    return m / (m + eps) if m > 0 else 0.0           # a zero gradient: a zero step


def _unit_frobenius(g):
    """g / ||g||_F in float64: the solve then runs the same for every positive multiple of g (degree 0)."""
    g = g.double()
    size = g.norm()
    return g / size if size > 0 else g


def certified(local, g, gap: float):
    """The steepest step of ``g`` (float64) in the max of the ``local`` (ball, (lo, hi)) norms by ADMM on the
    projections onto each ball (one SVD per operator use per iteration): a D with every use's norm <= 1 and <g, D> >=
    (1 - gap) sum_k ||G_k||_k* for a decomposition g = sum_k G_k, which bounds the optimum; raises if not reached."""
    import torch

    def on(k, x):
        lo, hi = local[k][1]
        return x[:, lo:hi]

    def put(k, x, into):              # ``into`` with use k's part replaced by x
        out = into.clone()
        lo, hi = local[k][1]
        out[:, lo:hi] = x
        return out

    def upper(parts):
        return sum(ball.dual(on(k, x)) for k, ((ball, _), x) in enumerate(zip(local, parts)))

    def covered(residual):            # each column of the residual to the first use whose part holds it
        parts, taken = [], torch.zeros(g.shape[1], dtype=torch.bool, device=g.device)
        for _, (lo, hi) in local:
            mine = torch.zeros_like(taken)
            mine[lo:hi] = True
            mine &= ~taken
            taken |= mine
            parts.append(residual * mine)
        return parts

    count = len(local)
    candidates = [rescaled(local, put(k, ball.lmo(on(k, g)), torch.zeros_like(g)))
                  for k, (ball, _) in enumerate(local)]
    best = max(candidates, key=lambda d: (g * d).sum())
    low = (g * best).sum()
    high = upper(covered(g))
    if high - low <= gap * high:
        return best
    rho = (g.norm() / best.norm()).item()
    z, w = [best.clone() for _ in range(count)], [torch.zeros_like(g) for _ in range(count)]
    for iteration in range(1, ITERATIONS + 1):
        d = (sum(zk - wk for zk, wk in zip(z, w)) + g / rho) / count
        previous = z
        z = [put(k, ball.project(on(k, d + wk)), d + wk) for k, ((ball, _), wk) in enumerate(zip(local, w))]
        w = [wk + d - zk for wk, zk in zip(w, z)]
        candidate = rescaled(local, d)
        if (g * candidate).sum() > low:
            best, low = candidate, (g * candidate).sum()
        if iteration % CHECK:
            continue
        multipliers = [rho * wk for wk in w]       # zero off each use's part: its projection is the identity there
        high = min(high, upper([m + r for m, r in zip(multipliers, covered(g - sum(multipliers)))]))
        if high - low <= gap * high:
            return best
        primal = math.sqrt(sum(((d - zk) ** 2).sum().item() for zk in z))
        dual = rho * math.sqrt(sum(((zk - pk) ** 2).sum().item() for zk, pk in zip(z, previous)))
        if primal > 10 * dual or dual > 10 * primal:     # residual balancing (Boyd et al. 2011, 3.4.1)
            factor = 2.0 if primal > dual else 0.5
            rho *= factor
            w = [wk / factor for wk in w]
    raise RuntimeError(f"dual: the max-norm solve reached a relative gap of {(high - low) / high:.3g}, not "
                       f"{gap:g}, in {ITERATIONS} iterations ({MAX_NORM_STEP.name} (f)'s certificate)")

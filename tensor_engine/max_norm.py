"""Steepest descent in the max of a parameter's use norms (`param_geometry.ParamNorm.uses`): a tied parameter read as a
lookup and as an operator, a packed one whose sliced uses each read their own part.

On the parameter's (rows, cols) view (a sliced use: its part of the columns of a one-row view) each use's norm is a
scale times one of three forms (`Atom`): the operator norm, the largest l2 line along an axis (columns: axis 0, rows:
axis 1), the largest entry. The step maximises <G, D> over D in every use's unit ball; any decomposition
G = sum_k G_k bounds its value by sum_k ||G_k||_k* (weak duality, claim `max_norm_step`), with equality at the optimum.

* Closed form. sup_D n_j(D) / n_k(D) is the scales' ratio times at most one square root of a count (`bound`; tight,
  claim `max_norm_step`). On a group of uses with overlapping parts, where one use's norm bounds every other one's the
  max is that norm and the step is that use's own; groups on disjoint parts dualise apart (`governing`).
* Otherwise a convex solve (`_certified`): ADMM over the Euclidean projections onto the uses' balls (each in closed
  form); each iterate, rescaled into every ball, is a feasible step, and the decomposition read off the multipliers
  bounds the optimum. It stops at a relative gap and raises if it does not reach it in `ITERATIONS`. An iteration
  takes an SVD per operator use: it is for small sizes (a tied d x vocab is closed form once sqrt(vocab) <= d).

The same test on exponents (`param_geometry`) picks the use whose norm the max is up to a Θ(1) factor along the
scaling axes: the max-norm step is within that factor of the use's own step in descent and inside its unit ball, so it
has that use's exponent rules (`dual.Dual`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .param_geometry import slice_bounds

ITERATIONS = 20000          # the solve's cap; checked every `CHECK` iterations
CHECK = 10
TOLERANCE = 1e-12           # a log bound counted as <= 0 at executed sizes (rounding of equal scales)


@dataclass(frozen=True)
class Atom:
    """A use's norm on a view: ``scale`` (its log: a float, or an exponent) times the operator norm ("op"), the largest
    l2 line along ``axis`` ("line") or the largest entry ("entry")."""
    form: str
    axis: int | None
    scale: object


def atom(norm, rows, cols) -> Atom:
    """``norm`` (a `ParamNorm`'s ``kind`` and ``flipped``) on a (rows, cols) view of its part; sizes as logs."""
    out, inn = (cols, rows) if norm.flipped else (rows, cols)
    if norm.kind == "spectral":
        return Atom("op", None, (inn - out) / 2)               # sqrt(fan_in / fan_out) ||W||_op
    if norm.kind == "columns":
        return Atom("line", int(norm.flipped), -out / 2)       # the largest out vector's RMS
    if norm.kind == "rows":
        return Atom("line", int(not norm.flipped), inn / 2)    # the largest sqrt(fan_in) ||in vector||
    return Atom("entry", None, rows * 0)


def bound(j: Atom, k: Atom, rows, cols):
    """log sup_D n_j(D) / n_k(D) over D on a (rows, cols) part both norms read (tight; claim `max_norm_step`)."""
    from .claims import MAX_NORM_STEP
    sizes = (rows, cols)
    if j.form == "entry" or k.form == "op" or (j.form == k.form == "line" and j.axis == k.axis):
        return j.scale - k.scale
    if j.form == "line":
        count = sizes[j.axis]                  # its length: against the largest entry or line across it
    elif k.form == "line":
        count = sizes[1 - k.axis]              # the number of lines: the operator norm against the largest one
    else:
        count = rows + cols                    # the operator norm against the largest entry
    return j.scale - k.scale + count * MAX_NORM_STEP.coef(0, "size")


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


def governing(atoms, views, parts, at_most_one) -> list[tuple[list[int], int | None]]:
    """Per group of overlapping parts: (its uses, the first one whose part holds every other one's and whose norm bounds
    theirs there, or None). ``views``: each use's (rows, cols) logs; ``at_most_one``: whether a log bound is <= 0."""
    def bounds(k, group):
        return all(parts[k][0] <= parts[j][0] and parts[j][1] <= parts[k][1]
                   and at_most_one(bound(atoms[j], atoms[k], *views[j])) for j in group)
    return [(group, next((k for k in group if bounds(k, group)), None)) for group in _groups(parts)]


def _layout(uses, rows: int, cols: int):
    """Each use's (atom, (rows, cols) logs, (lo, hi) columns) on an executed (rows, cols) view."""
    parts = [slice_bounds(use, cols) for use in uses]
    views = [(math.log(rows), math.log(hi - lo)) for lo, hi in parts]
    return [atom(use, *view) for use, view in zip(uses, views)], views, parts


def plan(uses, rows: int, cols: int) -> list[tuple[tuple[int, int], list, object]]:
    """Per group of overlapping parts at these sizes: ((lo, hi), its uses as (atom, part within it), the use whose norm
    the max is there, or None)."""
    atoms, views, parts = _layout(uses, rows, cols)
    out = []
    for group, k in governing(atoms, views, parts, lambda x: x <= TOLERANCE):
        lo, hi = min(parts[i][0] for i in group), max(parts[i][1] for i in group)
        local = [(atoms[i], (parts[i][0] - lo, parts[i][1] - lo)) for i in group]
        out.append(((lo, hi), local, None if k is None else uses[k]))
    return out


def step(uses, u, own, damped, gap: float):
    """The unit step of the gradient ``u`` (a (rows, cols) view) in the max of ``uses``' norms: on each group the
    governing use's own step (``own(use, g)``), else `_certified` scaled by ``damped(g)``."""
    import torch
    pieces, at = [], 0
    for (lo, hi), local, lead in plan(uses, *u.shape):
        g = u[:, lo:hi]
        if lead is None:
            piece = _certified(local, _unit_frobenius(g), gap).to(u.dtype) * damped(g)
        else:
            piece = own(lead, g)
        pieces += [torch.zeros_like(u[:, at:lo]), piece]
        at = hi
    return torch.cat(pieces + [torch.zeros_like(u[:, at:])], dim=1)


def _unit_frobenius(g):
    """g / ||g||_F in float64: the solve then runs the same for every positive multiple of g (the step is degree 0)."""
    g = g.double()
    size = g.norm()
    return g / size if size > 0 else g


def _value(a: Atom, x):
    import torch
    if a.form == "op":
        return math.exp(a.scale) * torch.linalg.matrix_norm(x, ord=2)
    if a.form == "line":
        return math.exp(a.scale) * x.norm(dim=a.axis).max()
    return x.abs().max()


def _dual(a: Atom, x):
    """||x||_* in the atom's norm: the scaled nuclear norm, sum of lines' norms or of |entries|."""
    import torch
    if a.form == "op":
        return torch.linalg.svdvals(x).sum() / math.exp(a.scale)
    if a.form == "line":
        return x.norm(dim=a.axis).sum() / math.exp(a.scale)
    return x.abs().sum()


def _project(a: Atom, x):
    """The Euclidean projection onto the atom's unit ball: singular values, lines' norms or entries clipped."""
    import torch
    radius = math.exp(-a.scale)
    if a.form == "op":
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        return (u * s.clamp(max=radius)) @ vh
    if a.form == "line":
        return x * (radius / x.norm(dim=a.axis, keepdim=True).clamp_min(1e-300)).clamp(max=1)
    return x.clamp(-1, 1)


def _unit(a: Atom, x):
    """The atom's own unit step of x (claim `dual_step`): the scaled polar factor, normalised lines, the sign."""
    import torch
    if a.form == "op":
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        r = int((s > s[0] * 1e-12).sum()) if s.numel() and s[0] > 0 else 0
        return u[:, :r] @ vh[:r] * math.exp(-a.scale)
    if a.form == "line":
        norms = x.norm(dim=a.axis, keepdim=True)
        return torch.where(norms > 0, x / norms.clamp_min(1e-300), 0.0) * math.exp(-a.scale)
    return torch.sign(x)


def _certified(local, g, gap: float):
    """The steepest step of ``g`` (float64) in the max of the ``local`` (atom, (lo, hi)) norms: a D with every use's
    norm <= 1 and <g, D> >= (1 - gap) sum_k ||G_k||_k* for a decomposition g = sum_k G_k, which bounds the optimum."""
    import torch

    def on(k, x):
        lo, hi = local[k][1]
        return x[:, lo:hi]

    def put(k, x, into):              # ``into`` with use k's part replaced by x
        out = into.clone()
        lo, hi = local[k][1]
        out[:, lo:hi] = x
        return out

    def feasible(x):
        size = max(_value(a, on(k, x)) for k, (a, _) in enumerate(local))
        return x / size if size > 0 else x

    def upper(parts):
        return sum(_dual(a, on(k, x)) for k, ((a, _), x) in enumerate(zip(local, parts)))

    def covered(residual):            # each column of the residual to the first use whose part holds it
        parts, taken = [], torch.zeros(g.shape[1], dtype=torch.bool)
        for _, (lo, hi) in local:
            mine = torch.zeros_like(taken)
            mine[lo:hi] = True
            mine &= ~taken
            taken |= mine
            parts.append(residual * mine)
        return parts

    count = len(local)
    candidates = [feasible(put(k, _unit(a, on(k, g)), torch.zeros_like(g))) for k, (a, _) in enumerate(local)]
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
        z = [put(k, _project(a, on(k, d + wk)), d + wk) for k, ((a, _), wk) in enumerate(zip(local, w))]
        w = [wk + d - zk for wk, zk in zip(w, z)]
        candidate = feasible(d)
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
    raise RuntimeError(f"dual: the max-norm step reached a relative gap of {(high - low) / high:.3g}, not {gap:g}, "
                       f"in {ITERATIONS} iterations")

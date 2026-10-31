"""Steepest descent in the max of a parameter's use norms (`param_geometry.ParamNorm.uses`: a tied lookup and head, a
packed bias's slices).

On the parameter's (rows, cols) view each use's norm is a scale times the operator norm, the largest l2 line along an
axis or the largest entry (`Atom`; a sliced use: its part of a one-row view). On each group of uses with overlapping
parts the use that governs it along the scaling axes (`ParamNorm.governs`) has C = max_j sup_D n_j(D) / n_k(D)
(`bound`) at the executed sizes. The step is its own step rescaled into every ball (`rescaled`). For an exact own step
that is within max(1, C) of steepest descent and steepest descent when C <= 1 (claim `max_norm_step` (g)); the executed
own step is Newton-Schulz's for an operator norm and damped, so the guarantee is for that idealisation (tested only at
a 2 x 5 tied view against Newton-Schulz's band). Its exact norms cost an eigendecomposition of the Gram matrix per
operator use (`operator_norm`). ``exact``: an ADMM solve where C > 1, stopped at a certified gap (`certified`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

from .claims import MAX_NORM_STEP
from .errors import DerivationError
from .param_geometry import slice_bounds

ITERATIONS = 20000          # the exact solve's cap; checked every `CHECK` iterations
CHECK = 10
TOLERANCE = 1e-12           # a log bound counted as <= 0 at executed sizes (rounding of equal scales)


@dataclass(frozen=True)
class Atom:
    """A use's norm on a view: ``scale`` (its log: a float, or an exponent) times the operator norm ("op"), the largest
    l2 line along ``axis`` ("line": 0 columns, 1 rows) or the largest entry ("entry")."""
    form: str
    axis: int | None
    scale: object


def shape(norm) -> tuple[str, int | None]:
    """(form, line axis) of a `ParamNorm`'s kind on its view."""
    if norm.kind == "spectral":
        return "op", None
    if norm.kind == "columns":
        return "line", int(norm.flipped)
    if norm.kind == "rows":
        return "line", int(not norm.flipped)
    return "entry", None


def atom(norm, rows, cols) -> Atom:
    """``norm`` (a `ParamNorm`) on a (rows, cols) view of its part; sizes as logs (floats or exponents)."""
    out, inn = (cols, rows) if norm.flipped else (rows, cols)
    scale = {"spectral": (inn - out) / 2, "columns": -out / 2, "rows": inn / 2}.get(norm.kind, rows * 0)
    return Atom(*shape(norm), scale)


def bound(j: Atom, k: Atom, rows, cols):
    """log of an upper bound on sup_D n_j(D) / n_k(D) over D on a (rows, cols) part both read, attained in every
    case (claim `max_norm_step` (a)-(e))."""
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


def _logs(atoms, views, parts, k, group):
    """log bounds on n_j / n_k for j in the group (on j's view); None if some j's part is not inside k's."""
    if any(parts[j][0] < parts[k][0] or parts[k][1] < parts[j][1] for j in group):
        return None
    return [bound(atoms[j], atoms[k], *views[j]) for j in group]


def governing(atoms, views, parts, at_most_one) -> list[tuple[list[int], int | None]]:
    """Per group of overlapping parts: (its uses, the first one whose norm bounds every other one's there, or None).
    ``views``: each use's (rows, cols) logs; ``at_most_one``: whether a log bound is <= 0."""
    out = []
    for group in _groups(parts):
        logs = {k: _logs(atoms, views, parts, k, group) for k in group}
        out.append((group, next((k for k in group if logs[k] is not None and all(map(at_most_one, logs[k]))), None)))
    return out


@cache
def plan(uses, rows: int, cols: int) -> tuple:
    """Per group of overlapping parts on an executed (rows, cols) view: ((lo, hi), its uses as (atom, part within it),
    the governing use (`ParamNorm.governs`, the derived one at every size), log C)."""
    parts = [slice_bounds(use.slice, cols) for use in uses]
    views = [(math.log(rows), math.log(hi - lo)) for lo, hi in parts]
    atoms = [atom(use, *view) for use, view in zip(uses, views)]
    out = []
    for group in _groups(parts):
        leads = [k for k in group if uses[k].governs]
        logs = _logs(atoms, views, parts, leads[0], group) if len(leads) == 1 else None
        if logs is None:
            raise DerivationError(f"dual: uses {[uses[k].reason for k in group]} have no single governing use whose "
                                  "part holds the others' (`ParamNorm.governs`, set by `param_geometry`)")
        lead = leads[0]
        lo, hi = min(parts[i][0] for i in group), max(parts[i][1] for i in group)
        local = tuple((atoms[i], (parts[i][0] - lo, parts[i][1] - lo)) for i in group)
        out.append(((lo, hi), local, uses[lead], max(logs)))
    return tuple(out)


def solves(uses, rows: int, cols: int) -> bool:
    """Whether the exact step solves at these sizes: some group's governing use has C > 1."""
    return any(span > TOLERANCE for *_, span in plan(uses, rows, cols))


def step(uses, u, own, eps: float, exact: bool, gap: float):
    """The step of the gradient ``u`` (a (rows, cols) view): per group, the governing use's own step (``own(use, g)``,
    damped by eps) `rescaled`; with ``exact``, `certified` where C > 1 times one factor `_damping`."""
    import torch
    pieces, at = [], 0
    for (lo, hi), local, lead, span in plan(uses, *u.shape):
        g = u[:, lo:hi]
        if exact and span > TOLERANCE:
            damping = _damping(*shape(lead), g, eps)
            piece = certified(local, _unit_frobenius(g), gap).to(u.dtype) * damping
        else:
            piece = rescaled(local, own(lead, g))
        pieces += [torch.zeros_like(u[:, at:lo]), piece]
        at = hi
    return torch.cat(pieces + [torch.zeros_like(u[:, at:])], dim=1)


def rescaled(local, d):
    """d / max(1, max_j n_j(d)): in every use's ball exactly (to rounding; operator norms in float64, the others in
    at least float32); d itself if it already is. Claim `max_norm_step` (g) for ``d`` the governing use's step."""
    import torch
    if not local:
        raise ValueError(f"{MAX_NORM_STEP.name} (g): a rescaling needs the governing use's ball")
    x = d.to(torch.promote_types(d.dtype, torch.float32))
    size = torch.stack([_value(a, x[:, lo:hi]) for a, (lo, hi) in local]).max()
    return (x / size.clamp_min(1.0)).to(d.dtype)


def _damping(form: str, axis: int | None, g, eps: float) -> float:
    """m / (m + eps), m ||g||_F (an operator norm) or the largest line's norm; 1 for the undamped sign. One factor on
    the whole solved step: the own step damps each line by its own norm and Newton-Schulz takes g / (||g||_F + eps), so
    the two differ where eps is comparable to ||g|| (a stated deviation of the exact option)."""
    if form == "entry":
        return 1.0
    m = (g.norm() if form == "op" else g.norm(dim=axis).max()).item()
    return m / (m + eps) if m > 0 else 0.0           # a zero gradient: a zero step


def _unit_frobenius(g):
    """g / ||g||_F in float64: the solve then runs the same for every positive multiple of g (degree 0)."""
    g = g.double()
    size = g.norm()
    return g / size if size > 0 else g


def operator_norm(x):
    """The top singular value of the matrix ``x``, in float64: the root of its Gram matrix's top eigenvalue on the
    smaller side (exact to rounding, relative to itself), x first scaled by its largest entry where that lies outside
    [1e-100, 1e100] (the squares would leave float64's range). No host sync: it runs under vmap."""
    import torch
    x = x.double()
    peak = torch.maximum(x.max(), -x.min())
    scale = torch.where((peak >= 1e-100) & (peak <= 1e100) | (peak == 0), torch.ones_like(peak), peak)
    x = x / scale
    gram = x @ x.T if x.shape[0] <= x.shape[1] else x.T @ x
    return torch.linalg.eigvalsh(gram)[-1].clamp_min(0).sqrt() * scale


def _value(a: Atom, x):
    import torch
    if a.form == "op":
        return math.exp(a.scale) * operator_norm(x)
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


def unit(a: Atom, x):
    """The atom's exact unit step of x (claim `dual_step`): the scaled polar factor, normalised lines, the sign."""
    import torch
    if a.form == "op":
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        r = int((s > s[0] * 1e-12).sum()) if s.numel() and s[0] > 0 else 0
        return u[:, :r] @ vh[:r] * math.exp(-a.scale)
    if a.form == "line":
        norms = x.norm(dim=a.axis, keepdim=True)
        return torch.where(norms > 0, x / norms.clamp_min(1e-300), 0.0) * math.exp(-a.scale)
    return torch.sign(x)


def certified(local, g, gap: float):
    """The steepest step of ``g`` (float64) in the max of the ``local`` (atom, (lo, hi)) norms by ADMM on the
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
        return sum(_dual(a, on(k, x)) for k, ((a, _), x) in enumerate(zip(local, parts)))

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
    candidates = [rescaled(local, put(k, unit(a, on(k, g)), torch.zeros_like(g))) for k, (a, _) in enumerate(local)]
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
    raise RuntimeError(f"dual: the exact max-norm step reached a relative gap of {(high - low) / high:.3g}, not "
                       f"{gap:g}, in {ITERATIONS} iterations ({MAX_NORM_STEP.name} (f)'s certificate)")

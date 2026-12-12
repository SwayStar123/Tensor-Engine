"""DUAL's step in the max of a parameter's use norms (`param_geometry.ParamNorm.uses`: a tied lookup and head, a packed
bias's slices), each a `UnitBall` on its use's part of the (rows, cols) view.

The use governing a group of overlapping uses along the scaling axes (`ParamNorm.governs`) has its own step rescaled
into every ball (`rescaled`): for an own step that is a (1 - γ)-maximiser in its ball, within max(1, C) / (1 - γ) of
steepest descent, with C = max_j sup n_j / n_k (`bound`; claim `max_norm_step` (g)). γ: eps Sum_i N_i / (N_i +
eps) / Sum_i N_i over the line norms N_i for a damped line step ((h)), 0 for the sign, the certified gap for a
tangent step; an operator use's Newton-Schulz step is not covered.
``solve``: where C > 1, an ADMM solve to a certified gap (`certified`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from .core import sign_of_product
from .claims import MAX_NORM_STEP
from .damped import consumed
from .errors import DerivationError, UnsupportedMeasurementError
from .param_geometry import slice_bounds
from .grades import Formed
from .unit_ball import UnitBall
from .working_precision import working_dtype

ITERATIONS = 20000          # the ADMM solve's cap; checked every `CHECK` iterations
CHECK = 10


@dataclass(frozen=True)
class Log:
    """The log of a product of powers n^q of positive integers (a size's log, scaled and summed by `bound`), kept as
    its terms so that its sign is decided exactly (`core.sign_of_product`)."""
    terms: tuple[tuple[int, Fraction], ...] = ()

    @staticmethod
    def of(n: int) -> "Log":
        if n < 1:
            raise ValueError(f"the log of the size {n} is not defined")
        return Log(((n, Fraction(1)),) if n > 1 else ())

    def _combined(self, other: "Log", sign: int) -> "Log":
        powers = dict(self.terms)
        for n, q in other.terms:
            powers[n] = powers.get(n, Fraction(0)) + sign * q
        return Log(tuple(sorted((n, q) for n, q in powers.items() if q)))

    def __add__(self, other: "Log") -> "Log":
        return self._combined(other, 1)

    def __sub__(self, other: "Log") -> "Log":
        return self._combined(other, -1)

    def __neg__(self) -> "Log":
        return Log(()) - self

    def __mul__(self, k) -> "Log":
        k = Fraction(k)
        return Log(tuple((n, q * k) for n, q in self.terms) if k else ())

    def sign(self) -> int:
        return sign_of_product([(Fraction(n), q) for n, q in self.terms])

    def __float__(self) -> float:
        """Its value, for reports (decisions read `sign`)."""
        return math.fsum(float(q) * math.log(n) for n, q in self.terms)

    def __lt__(self, other: "Log") -> bool:
        return (self - other).sign() < 0

    def __gt__(self, other: "Log") -> bool:
        return (self - other).sign() > 0


def bound(j: UnitBall, k: UnitBall, view_j, view_k):
    """log of an upper bound on sup_D n_j(D) / n_k(D) over D on use j's (rows, cols) part (sizes as `Log`s or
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
    views = [(Log.of(rows), Log.of(hi - lo)) for lo, hi in parts]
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
    return any(span.sign() > 0 for *_, span in plan(uses, rows, cols))


def step(uses, u, own, eps: float, solve: bool, gap: float, damping):
    """The step of the gradient ``u`` (a (rows, cols) view): per group, the governing use's own step (``own(use, g)``,
    damped by eps) `rescaled`; with ``solve``, where C > 1 `certified` times one factor `_damping`, on the governing
    use's own damped quantity and where it is formed (``damping(use)``: (quantity, `grades.Formed`); None: undamped)."""
    import torch
    pieces, at = [], 0
    for (lo, hi), local, lead, span in plan(uses, *u.shape):
        g = u[:, lo:hi]
        if solve and span.sign() > 0:
            factor = _damping(UnitBall.of(lead.kind, lead.flipped), g, eps, damping(lead))
            # a non-finite gradient (factor NaN) steps NaN, as the own step does; the solve's SVDs would refuse it
            solved = certified(local, _unit_frobenius(g), gap) if factor.isfinite() else torch.full_like(g, math.nan)
            piece = (solved * factor).to(u.dtype)
        else:
            piece = rescaled(local, own(lead, g))
        pieces += [torch.zeros_like(u[:, at:lo]), piece]
        at = hi
    return torch.cat(pieces + [torch.zeros_like(u[:, at:])], dim=1)


def within_uses(uses, a):
    """The tangent step ``a`` of the governing use's ball divided by max(1, max_j n_j(a)): still tangent, in every
    use's ball, with claim `max_norm_step` (g)'s guarantee (`rescaled`, P the tangent space, γ ``a``'s certified gap).
    ``a`` without ``uses``."""
    if not uses:
        return a
    groups = plan(uses, *a.shape)
    if len(groups) != 1:
        raise UnsupportedMeasurementError(f"{MAX_NORM_STEP.name} (g): one governing use's step is rescaled, not "
                                          f"{len(groups)} groups' (disjoint slices)")
    return rescaled(groups[0][1], a)


def rescaled(local, d):
    """d / max(1, max_j n_j(d)): in every use's ball exactly (to rounding; operator norms in float64, the others in
    at least float32); d itself if it already is. Claim `max_norm_step` (g) for ``d`` the governing use's step."""
    import torch
    if not local:
        raise ValueError(f"{MAX_NORM_STEP.name} (g): a rescaling needs the governing use's ball")
    x = d.to(working_dtype(Formed.FLOAT32, d.dtype))
    size = torch.stack([ball.norm(x[:, lo:hi]) for ball, (lo, hi) in local]).max()
    return (x / size.clamp_min(1.0)).to(d.dtype)


def _damping(ball: UnitBall, g, eps: float, own: tuple | None):
    """m / (m + eps), m ||g||_F (an operator norm) or the largest line's norm, in the dtype the governing use's own step
    forms its one damped quantity in (``own``: (quantity, `grades.Formed`)), so the solve's eps is added where the own
    step's is, consumed on that quantity (`damped.consumed`). For an undamped own step (``own`` None: the sign, the
    exact polar) 1. A zero gradient gives 0 (a zero step), a NaN
    one NaN, as through the own step. One factor on the whole solved step: the own step damps each line by its own norm
    and Newton-Schulz takes g / (||g||_F + eps), so the two differ where eps is comparable to ||g|| (a stated deviation
    of the solve)."""
    import torch
    if own is None:
        m = g.abs().amax()
        return torch.where(m == 0, torch.zeros_like(m), m / m)
    quantity, formed = own
    x = g.to(working_dtype(formed, g.dtype))
    m = x.norm() if ball.blocks == "matrix" else x.norm(dim=ball.axis).max()
    return torch.where(m == 0, torch.zeros_like(m), m / (m + consumed(eps, quantity, m)))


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
    raise UnsupportedMeasurementError(f"dual: the max-norm solve reached a relative gap of {(high - low) / high:.3g}, "
                                      f"not {gap:g}, in {ITERATIONS} iterations ({MAX_NORM_STEP.name} (f)'s "
                                      "certificate)")

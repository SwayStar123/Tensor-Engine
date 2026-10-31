"""Steepest descent on a constraint's tangent space (`calculus.ManifoldStep.TANGENT`): the step maximises <G, A> over
tangent A at W with ||A|| <= 1 in the transform's norm (`calculus.Transform.unit_ball`), from first principles.

Weak duality (claim `tangent_duality`): the normal space N at W (Stiefel: {W S, S symmetric}; a sphere: multiples of
each unit vector) is orthogonal to every tangent A, so <G, A> <= <X, lmo(X)> = ||X||_* for X in G + N. ADMM on A = Z,
A tangent, Z in the ball (dual descent stalls where the optimum is no extreme point) gives the primal and, from its
multiplier U, X = P_T G + P_N(rho U). It iterates in float32 (float64 for a float64 parameter) from the previous U;
the primal, projection and certificate are float64. The step is tangent to float64 rounding (amplified by cond(W^T W)
on Stiefel), of unit norm and within the relative gap ``gap`` of optimal, else it raises.

Rounding floor (modelled, conservative, not derived): P_N g is taken to be off by at most `Normal.rounding` ||g||. A
tangent share at or below it takes a zero step (ADMM would chase noise). The gradient's own dtype rounding is not
covered: a float32 g in the normal space takes a unit step along its eps32 tangent part.

In a max of uses' norms (`max_norm`) the step is the governing use's divided by max(1, max_j n_j) of it
(`max_norm.within_uses`; claim `max_norm_step` (g), times (1 - ``gap``)). Cost, machine-dependent: about 15x a raw
Newton-Schulz step square, 10^2x rectangular, 10^5x a sign step for the l-inf ball (sublinear).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from .claims import TANGENT_DUALITY
from .unit_ball import UnitBall


@dataclass(frozen=True)
class Normal:
    """P_N as a function (``project``) with ``rounding``, the modelled relative bound on the executed projection's
    error."""
    project: Callable
    rounding: float

    def __call__(self, a):
        return self.project(a)


def normal(w, constraint: str | None, per: str, side: str) -> Normal:
    """P_N, the Frobenius projection onto the normal space at w (claim `tangent_duality`). Stiefel (tall, else
    its transpose): a -> W S, S symmetric solving W^T W S + S W^T W = W^T a + a^T W in W^T W's eigenbasis (the claim's
    solve conjunct); it raises if W^T W's conditioning leaves no tangent part determined (`Normal.rounding` >= 1,
    including rank deficiency). A per-vector sphere: each row's multiple <w_i, a_i> / |w_i|^2 of w_i; per-column and
    per-matrix cases are this for the transpose or the flattened matrix (one row). ``rounding`` models the executed
    error: (m + k) eps cond(W^T W) on Stiefel, (2n + 3) eps on a sphere (two dot products and a division)."""
    import torch

    eps = torch.finfo(w.dtype).eps
    if constraint == "stiefel" and w.shape[0] < w.shape[1] or constraint is None and per == "row" and side == "out":
        inner = normal(w.T, constraint, per, "in")
        return Normal(lambda a: inner(a.T).T, inner.rounding)
    if constraint == "stiefel":
        d, v = torch.linalg.eigh(w.T @ w)
        # eigh's backward error p eps d_max, p modelled as m + k; sqrt(d_i) / (d_i + d_j) <= 1 / (2 sqrt(d_min))
        rounding = sum(w.shape) * eps * (d.max() / d.min()).item() if d.min() > 0 else math.inf
        if rounding >= 1:
            raise ValueError(f"a tangent step on a Stiefel manifold needs W^T W well conditioned (eigenvalues "
                             f"{d.min().item():.3g} .. {d.max().item():.3g}, rank deficient or the projection's "
                             f"modelled rounding bound (m + k) eps cond = {rounding:.3g} >= 1 in {w.dtype}: no tangent "
                             "part is determined)")
        scale = d[:, None] + d[None, :]
        return Normal(lambda a: w @ (v @ ((v.T @ (w.T @ a + a.T @ w) @ v) / scale) @ v.T), rounding)
    if per == "matrix":
        inner = normal(w.reshape(1, -1), None, "row", "in")
        return Normal(lambda a: inner(a.reshape(1, -1)).reshape(a.shape), inner.rounding)
    squares = (w * w).sum(1, keepdim=True)
    if not (squares > 0).all():
        raise ValueError("a tangent step on a per-vector sphere needs every vector nonzero (a zero one has no sphere)")
    return Normal(lambda a: w * ((w * a).sum(1, keepdim=True) / squares), (2 * w.shape[1] + 3) * eps)


def _checked(k: int) -> bool:
    """Whether iteration k (1-based) checks the gap: 1, 2, 4, 8, then every 16th (a check costs about two
    iterations: the primal's norm and the dual's LMO)."""
    return k & (k - 1) == 0 if k < 16 else k % 16 == 0


def steepest(g, w, ball: UnitBall, constraint: str | None, per: str, side: str, gap: float, iterations: int,
             state: dict):
    """The tangent step at w for the (filtered) gradient g, tangent to float64 rounding (amplified by cond(W^T W) on a
    Stiefel manifold; the caller casts it to the parameter's dtype after), of unit norm in ``ball``, with
    certified relative gap (||X||_* - <g, A>) / ||X||_* <= ``gap``. ADMM starts from the cold iterate lmo(P_T g) and
    the previous step's multiplier (``state``'s ``tangent_u``); ``state`` records the gap reached, the iterations
    taken, the share ||P_T g||_F / ||g||_F of g's tangent part and the projection's ``tangent_rounding`` (`Normal`).
    Zero when the share is at most that: g's tangent part is then not determined by float64 (exactly zero, every
    feasible A gives 0)."""
    import torch

    if iterations < 1:
        raise ValueError(f"tangent step: iterations {iterations} must be at least 1")
    g64 = g.double()
    exact = normal(w.double(), constraint, per, side)
    tangent_g = g64 - exact(g64)
    state["tangent_share"] = (tangent_g.norm() / g64.norm()).item() if g.any() else 0.0
    state["tangent_rounding"] = exact.rounding
    if state["tangent_share"] <= exact.rounding:
        state.update(tangent_gap=0.0, tangent_iterations=0)
        return torch.zeros_like(tangent_g)
    dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
    work = exact if dtype == torch.float64 else normal(w.to(dtype), constraint, per, side)
    tangent_work = tangent_g.to(dtype)
    first = ball.lmo(tangent_work)
    rho = (tangent_work * first).sum() / (first * first).sum()      # the scale of g per unit step

    def advance(z, u):
        a = z - u
        a = a - work(a) + tangent_work / rho
        z = ball.project(a + u)
        return a, z, u + a - z

    primal, best, dual = -math.inf, None, math.inf

    def record(a, u) -> None:
        """Add the bounds at (a, u): the primal a made tangent, of unit norm (if it ascends); the dual at u."""
        nonlocal primal, best, dual
        step = a.double() - exact(a.double())
        if (tangent_g * step).sum() > 0:
            step = step / ball.norm(step)
            value = (tangent_g * step).sum().item()
            if value > primal:
                primal, best = value, step
        x = tangent_g + exact(rho.double() * u.double())
        dual = min(dual, (x * ball.lmo(x)).sum().item())

    z, k = first, 0
    u = state["tangent_u"].to(dtype) if "tangent_u" in state else torch.zeros_like(first)
    while best is None or dual - primal > gap * dual:
        if k >= iterations:
            reached = (dual - primal) / dual
            state.update(tangent_u=u, tangent_gap=reached, tangent_iterations=k)
            raise RuntimeError(f"tangent step: relative gap {reached:.3g} above {gap} after {k} iterations "
                               f"({TANGENT_DUALITY.name}'s certificate); raise tangent_iterations or tangent_gap")
        k += 1
        a, z, u = advance(z, u)
        if _checked(k) or k == iterations:
            record(a, u)
    state.update(tangent_u=u, tangent_gap=(dual - primal) / dual, tangent_iterations=k)
    return best

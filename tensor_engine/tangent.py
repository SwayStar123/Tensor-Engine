"""Steepest descent on a constraint set's tangent space (`calculus.ManifoldStep.TANGENT`): the step maximises <G, A>
over the tangent vectors A at W with ||A|| <= 1 in the transform's norm (`calculus.Transform.unit_ball`). Derived here
from first principles (claim `tangent_duality`).

Duality: the normal space N at W (Stiefel: {W S, S symmetric}; a sphere: multiples of each unit vector) is orthogonal
to every tangent A, so for every X in G + N, <G, A> = <X, A> <= ||X||_* (the dual norm, <X, lmo(X)>); the minimum
over X equals the maximum over A (a linear objective over a compact convex set with interior point 0). Dual descent
on ||X||_* alone does not recover A where the optimum is not an extreme point of the ball (the ℓ∞ ball's linear
program; a rank-deficient spectral optimum, e.g. a 40 x 30 Stiefel matrix), so the step is found by ADMM on A = Z, A
tangent, Z in the ball (the ball's projection): its scaled multiplier U gives the dual point X = P_T G + P_N(rho U),
its tangent iterate rescaled into the ball the primal, so every iterate carries a certified gap ||X||_* - <G, A>. The
executed step is exactly tangent (P_T in float64 at the actual W) and in the ball; only its optimality is
approximate, to the relative gap ``gap``; not reaching it in ``iterations`` raises.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .claims import TANGENT_DUALITY

BLOCKS = ("matrix", "columns", "rows", "entries")


@dataclass(frozen=True)
class UnitBall:
    """{A : ||A|| <= 1}, ||A|| = max over blocks of a block's spectral norm / r: the whole matrix ("matrix"), its
    columns or rows (Euclidean norms), or its entries (absolute values); r = rows^a cols^b, ``radius`` = (a, b)."""
    blocks: str
    radius: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        if self.blocks not in BLOCKS:
            raise ValueError(f"unit ball blocks {self.blocks!r}: one of {BLOCKS}")

    def _r(self, x) -> float:
        rows, cols = x.shape
        return rows ** self.radius[0] * cols ** self.radius[1]

    def _vector_norms(self, x):
        return x.norm(dim=0 if self.blocks == "columns" else 1, keepdim=True)

    def lmo(self, x):
        """A maximiser of <x, A> over the ball, so <x, lmo(x)> is the dual norm (blocks of x that vanish contribute 0
        with any choice: claim `tangent_duality`'s bounds, and `dual_step` (c) for the matrix)."""
        import torch

        r = self._r(x)
        if self.blocks == "matrix":
            u, _, vh = torch.linalg.svd(x, full_matrices=False)
            return r * (u @ vh)
        if self.blocks == "entries":
            return r * torch.sign(x)
        norms = self._vector_norms(x)
        return r * x / torch.where(norms > 0, norms, 1)

    def project(self, y):
        """The Frobenius-nearest point of the ball: each block's singular values (norm, absolute value) clipped at r."""
        import torch

        r = self._r(y)
        if self.blocks == "matrix":
            u, s, vh = torch.linalg.svd(y, full_matrices=False)
            return (u * s.clamp(max=r)) @ vh
        if self.blocks == "entries":
            return y.clamp(-r, r)
        return y * (r / self._vector_norms(y).clamp_min(r))

    def norm(self, a) -> float:
        import torch

        if self.blocks == "matrix":
            top = torch.linalg.matrix_norm(a, ord=2)
        elif self.blocks == "entries":
            top = a.abs().max()
        else:
            top = self._vector_norms(a).max()
        return top.item() / self._r(a)


def normal(w, constraint: str | None, per: str, side: str):
    """P_N: the Frobenius projection onto the normal space at w (claim `tangent_duality`), as a function. Stiefel
    (tall): a -> W S, S symmetric solving W^T W S + S W^T W = W^T a + a^T W (a Lyapunov equation in W^T W's
    eigenbasis, exact off the manifold too); a per-vector sphere: each row's multiple <w_i, a_i> / |w_i|^2 of w_i; the
    wide Stiefel, per-column and per-matrix cases are these for the transpose or the flattened matrix (one row)."""
    import torch

    if constraint == "stiefel" and w.shape[0] < w.shape[1] or constraint is None and per == "row" and side == "out":
        project = normal(w.T, constraint, per, "in")
        return lambda a: project(a.T).T
    if constraint == "stiefel":
        d, v = torch.linalg.eigh(w.T @ w)
        scale = d[:, None] + d[None, :]
        return lambda a: w @ (v @ ((v.T @ (w.T @ a + a.T @ w) @ v) / scale) @ v.T)
    if per == "matrix":
        project = normal(w.reshape(1, -1), None, "row", "in")
        return lambda a: project(a.reshape(1, -1)).reshape(a.shape)
    squares = (w * w).sum(1, keepdim=True)
    if not (squares > 0).all():
        raise ValueError("a tangent step on a per-vector sphere needs every vector nonzero (a zero one has no sphere)")
    return lambda a: w * ((w * a).sum(1, keepdim=True) / squares)


def steepest(g, w, ball: UnitBall, constraint: str | None, per: str, side: str, gap: float, iterations: int):
    """The tangent step at w for the (filtered) gradient g: tangent, in ``ball``, with certified relative gap
    (||X||_* - <g, A>) / ||X||_* <= ``gap``. Zero when g's tangent part is exactly zero (every feasible A then gives 0);
    undamped, so a tangent part at roundoff takes a unit step, like every undamped scale-invariant step."""
    import torch

    g, w = g.double(), w.double()
    project_normal = normal(w, constraint, per, side)
    tangent_g = g - project_normal(g)
    if not tangent_g.any():
        return torch.zeros_like(g)
    z = ball.lmo(tangent_g)
    rho = (tangent_g * z).sum() / (z * z).sum()      # the scale of g per unit step
    u = torch.zeros_like(g)
    primal, dual, best = -math.inf, math.inf, None
    for _ in range(iterations):
        a = z - u
        a = a - project_normal(a) + tangent_g / rho
        z = ball.project(a + u)
        u += a - z
        step = a / max(1.0, ball.norm(a))
        value = (g * step).sum().item()
        if value > primal:
            primal, best = value, step
        x = tangent_g + project_normal(rho * u)
        dual = min(dual, (x * ball.lmo(x)).sum().item())
        if dual - primal <= gap * dual:
            return best
    raise RuntimeError(f"tangent step: relative gap {(dual - primal) / dual:.3g} above {gap} after {iterations} "
                       f"iterations ({TANGENT_DUALITY.name}'s certificate); raise tangent_iterations or tangent_gap")

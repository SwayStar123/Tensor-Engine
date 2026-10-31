"""Steepest descent on a constraint set's tangent space (`calculus.ManifoldStep.TANGENT`): the step maximises <G, A>
over tangent A at W with ||A|| <= 1 in the transform's norm (`calculus.Transform.unit_ball`); derived here from first
principles.

Certificate (weak duality, claim `tangent_duality`): the normal space N at W (Stiefel: {W S, S symmetric}; a sphere:
multiples of each unit vector) is orthogonal to every tangent A, so <G, A> = <X, A> <= ||X||_* = <X, lmo(X)> for every
X in G + N. The step is found by ADMM on A = Z, A tangent, Z in the ball (plain dual descent stalls where the optimum
is no extreme point of the ball: the ℓ∞ ball's linear program, a rank-deficient spectral optimum): its scaled
multiplier U gives the dual point X = P_T G + P_N(rho U), its tangent iterate the primal, normalised to unit norm.
ADMM iterates in float32 (float64 for a float64 parameter) from the previous step's U; the primal, its projection
and the certificate are float64, so the step is tangent to float64 rounding (amplified by cond(W^T W) on a Stiefel
manifold) with unit norm and optimal to the relative gap ``gap``. Not reaching it in ``iterations`` raises.

Rounding: the executed P_N g is off by a normal vector, so a tangent part below that error is not determined by
float64 and ADMM would chase noise. The error is at most `Normal.rounding` ||g||. Stiefel: the solve in W^T W's
eigenbasis is exact for W^T W + E, ||E|| <= p eps d_max (eigh's backward error, p modelled as m + k for W's m x k), and
sqrt(d_i) / (d_i + d_j) <= 1 / (2 sqrt(d_min)) gives (m + k) eps cond(W^T W); at 1 or more nothing is determined and
`normal` raises. A vector sphere: two length-n dot products and a division, (2n + 3) eps. A share at or below it takes
a zero step. The gradient's own dtype rounding is not covered: a float32 g in the normal space keeps its (eps32)
tangent part and takes a unit step in its direction.

In a max of uses' norms (`max_norm`) the step is that of the governing use's ball, divided by s = max(1, max_j n_j) of
its step (`UnitBall.within_uses`): tangent, in every use's ball (norm 1/s in the governing one), with the guarantee of
claim `max_norm_step` (g), P the tangent space, times (1 - ``gap``).

Cost per step, machine-dependent: about 15x a raw Newton-Schulz step for a square matrix, 10^2x for a rectangular one
and 10^5x a sign step for the ℓ∞ ball (Lion, DUAL's sign), which converges sublinearly (seconds at 512 x 256).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from . import max_norm
from .claims import MAX_NORM_STEP, TANGENT_DUALITY

BLOCKS = ("matrix", "columns", "rows", "entries")


@dataclass(frozen=True)
class UnitBall:
    """{A : ||A|| <= 1}, ||A|| = max over blocks of a block's spectral norm / r: the whole matrix ("matrix"), its
    columns or rows (Euclidean norms), or its entries (absolute values); r = rows^a cols^b, ``radius`` = (a, b).
    ``uses``: in a max of uses' norms (`max_norm`), the uses (`param_geometry.ParamNorm`) whose balls `within_uses`
    rescales a step of this one (the governing use's) into."""
    blocks: str
    radius: tuple[float, float] = (0.0, 0.0)
    uses: tuple = ()

    def __post_init__(self):
        if self.blocks not in BLOCKS:
            raise ValueError(f"unit ball blocks {self.blocks!r}: one of {BLOCKS}")

    def _r(self, x) -> float:
        rows, cols = x.shape
        return rows ** self.radius[0] * cols ** self.radius[1]

    def _vector_norms(self, x):
        return x.norm(dim=0 if self.blocks == "columns" else 1, keepdim=True)

    def lmo(self, x):
        """A maximiser of <x, A> over the ball, so <x, lmo(x)> is the dual norm r Sum |x_block| (blocks of x that vanish
        contribute 0 with any choice; claim `tangent_duality`'s attainment and bounds at radius r)."""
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

    def within_uses(self, a):
        """The tangent step ``a`` of this ball's optimum divided by max(1, max_j n_j(a)): still tangent, in every use's
        ball, with claim `max_norm_step` (g)'s guarantee (`max_norm.rescaled`, P the tangent space), the LMO to
        `steepest`'s gap. ``a`` itself without ``uses``."""
        if not self.uses:
            return a
        groups = max_norm.plan(self.uses, *a.shape)
        if len(groups) != 1:
            raise ValueError(f"{MAX_NORM_STEP.name} (g): one governing use's step is rescaled, not {len(groups)} "
                             "groups' (disjoint slices)")
        return max_norm.rescaled(groups[0][1], a)

    def norm(self, a) -> float:
        import torch

        if self.blocks == "matrix":
            top = max_norm.operator_norm(a)
        elif self.blocks == "entries":
            top = a.abs().max()
        else:
            top = self._vector_norms(a).max()
        return top.item() / self._r(a)


@dataclass(frozen=True)
class Normal:
    """P_N as a function (``project``) with ``rounding``, the relative bound on the executed projection's error."""
    project: Callable
    rounding: float

    def __call__(self, a):
        return self.project(a)


def normal(w, constraint: str | None, per: str, side: str) -> Normal:
    """P_N, the Frobenius projection onto the normal space at w (claim `tangent_duality`). Stiefel (tall, else
    its transpose): a -> W S, S symmetric solving W^T W S + S W^T W = W^T a + a^T W in W^T W's eigenbasis (the claim's
    solve conjunct); it raises if W^T W's conditioning leaves no tangent part determined (`Normal.rounding` >= 1,
    including rank deficiency). A per-vector sphere: each row's multiple <w_i, a_i> / |w_i|^2 of w_i; per-column and
    per-matrix cases are this for the transpose or the flattened matrix (one row)."""
    import torch

    eps = torch.finfo(w.dtype).eps
    if constraint == "stiefel" and w.shape[0] < w.shape[1] or constraint is None and per == "row" and side == "out":
        inner = normal(w.T, constraint, per, "in")
        return Normal(lambda a: inner(a.T).T, inner.rounding)
    if constraint == "stiefel":
        d, v = torch.linalg.eigh(w.T @ w)
        rounding = sum(w.shape) * eps * (d.max() / d.min()).item() if d.min() > 0 else math.inf
        if rounding >= 1:
            raise ValueError(f"a tangent step on a Stiefel manifold needs W^T W well conditioned (eigenvalues "
                             f"{d.min().item():.3g} .. {d.max().item():.3g}, rank deficient or the projection's "
                             f"rounding bound (m + k) eps cond = {rounding:.3g} >= 1 in {w.dtype}: no tangent part is "
                             "determined)")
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

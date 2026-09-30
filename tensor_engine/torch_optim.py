"""Execute an engine optimizer descriptor (Adam, Muon, Sphere(...)) on PyTorch parameters.

Every param group carries, besides ``lr`` (and ``eps``), how its parameter is updated:
``direction`` ("adam" or "muon"), ``sphere`` (kept at its init radius), ``per`` ("matrix" or
"row") and ``step`` ("normalized": the step is rescaled to lr * radius; "raw": the direction's own
step), and ``out_ndim``: how many leading dims are output dims (the rest are the fan-in), so a
(heads, head_dim, d_model) weight is treated as a (heads * head_dim, d_model) matrix; ``side``: for
per="row", which vectors are unit: "in" (fan-in vectors, rows) or "out" (fan-out vectors, columns).
nGPT normalises the vectors along the model (residual stream) dimension, which is the fan-in of
W_q / W_up / the head but the fan-out of W_o / W_down / the input embedding.
`update_config` gives these from the engine descriptor.
"""
from __future__ import annotations

import contextlib
import math

import torch

from .parameterize import Adam, Muon, Optimizer, Sphere


def orthogonalise(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz iteration towards the nearest semi-orthogonal matrix (Muon's quintic)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if transposed else x


def momentum_walk(t: int, beta: float) -> float:
    """RMS displacement, in units of the step size, of t steps of pure noise after an EMA momentum
    filter with coefficient beta: sqrt(sum_ij beta^|i-j|) = sqrt(t tau - 2 beta (1 - beta^t) / (1 - beta)^2),
    tau = (1 + beta) / (1 - beta). ~ t for t << tau (momentum makes short paths coherent), ~ sqrt(tau t)
    for t >> tau; sqrt(t) without momentum."""
    tau = (1 + beta) / (1 - beta)
    return math.sqrt(t * tau - 2 * beta * (1 - beta ** t) / (1 - beta) ** 2)


def _direction(opt: Optimizer, matrix: bool) -> str:
    return "muon" if isinstance(opt, Muon) and matrix else "adam"


def update_config(optimizer: Optimizer, param, matrix: bool, stream_dims=frozenset()) -> dict:
    """How the engine descriptor updates one parameter (``param``: the engine Param; ``stream_dims``:
    the dims of residual streams, which pick the side of per-row spheres)."""
    side = "out" if set(param.out_dims) <= set(stream_dims) and not set(param.in_dims) <= set(stream_dims) else "in"
    if isinstance(optimizer, Sphere):
        inner = optimizer.direction_for(param) if matrix else Adam()
        return {"direction": _direction(inner, matrix), "sphere": matrix and optimizer.on_sphere(param),
                "per": optimizer.per, "step": optimizer.step, "side": side}
    return {"direction": _direction(optimizer, matrix), "sphere": False, "per": "matrix", "step": "raw", "side": side}


class EngineOptimizer(torch.optim.Optimizer):
    """Adam or Muon directions, optionally on a sphere of the parameter's init radius (per matrix or
    per row), with the step either raw or normalised to lr * radius (see module docstring).

    ``schedule_free=True``: schedule-free training (Defazio, Yang, Mehta, Mishchenko, Khaled, Cutkosky
    2024, "The Road Less Scheduled"; references/schedule_free) instead of momentum. Three
    points per parameter: z takes the raw optimizer step (no first moment), x is a running average of
    z weighted by (running max of lr)^2 as in the reference, and the gradient is taken at
    y = (1 - sf_beta) z + sf_beta x, which is what the parameter holds during training; evaluate at x
    (`use_average`). On a sphere, ``sphere_average`` says which points are renormalised to the radius:
    "extrinsic" (default) z, x and y; "euclidean" z and y, the average x keeps its (smaller) Euclidean
    norm; "free" only z.

    ``lr_free=True``: no learning rate. Each group's ``lr`` is read as its engine ratio (build the
    groups with base lr 1) and the optimizer sets one global step angle eta itself, by
    Distance-over-Gradients in angle units: eta_t = max_s theta_s / walk(t), where theta is the RMS
    angle the sphere matrices (their z iterate if schedule-free) have moved from init and walk(t)
    is how far t steps of pure noise move, in step units, after the optimizer's own momentum filter
    (`momentum_walk`; sqrt(t) without momentum). At the best constant angle the path is exactly as
    coherent as momentum alone makes it (docs/findings.md). ``r_eps``: the starting angle (radians;
    insensitive over ~10x); ``measure_every``: steps between angle measurements.
    """

    def __init__(self, groups, betas=(0.9, 0.99), momentum=0.95, eps=1e-12, schedule_free: bool = False,
                 sf_beta: float = 0.9, lr_free: bool = False, r_eps: float = 1e-2, measure_every: int = 1,
                 sphere_average: str = "extrinsic"):
        defaults = dict(betas=betas, momentum=momentum, eps=eps, direction="adam", sphere=False,
                        per="matrix", step="raw", out_ndim=1, side="in")
        super().__init__(groups, defaults)
        self.schedule_free, self.sf_beta = schedule_free, sf_beta
        if sphere_average not in ("extrinsic", "euclidean", "free"):
            raise ValueError(f"unknown sphere_average {sphere_average!r}")
        self.sphere_average = sphere_average
        self.lr_free = lr_free
        if lr_free:
            self.ratios = [g["lr"] for g in self.param_groups]
            self.anchors = [(p, p.detach().clone()) for g in self.param_groups if g["sphere"] for p in g["params"]]
            if not self.anchors:
                raise ValueError("lr_free measures angles on sphere parameters; the optimizer has none")
            muon = any(g["sphere"] and g["direction"] == "muon" for g in self.param_groups)
            self.walk_beta = 0.0 if schedule_free else (momentum if muon else betas[0])
            self.t, self.r_max, self.r_eps, self.measure_every = 0, r_eps, r_eps, measure_every

    @property
    def angle(self) -> float:
        """The step angle the next step will take (lr_free)."""
        return self.r_max / momentum_walk(self.t + 1, self.walk_beta)

    @torch.no_grad()
    def displacement(self) -> float:
        """RMS angle (radians) the sphere matrices have moved from init (z iterate if schedule-free)."""
        now = [self.state[p]["z"].view_as(p) if self.schedule_free and "z" in self.state[p] else p
               for p, _ in self.anchors]
        cos = torch.stack([(q * p0).sum() / (q.norm() * p0.norm()) for q, (_, p0) in zip(now, self.anchors)])
        return torch.arccos(cos.clamp(-1.0, 1.0)).pow(2).mean().sqrt().item()

    @torch.no_grad()
    def step(self):
        if not self.lr_free:
            return self._step()
        eta = self.angle
        for group, ratio in zip(self.param_groups, self.ratios):
            group["lr"] = ratio * eta
        self._step()
        self.t += 1
        if self.t % self.measure_every == 0:
            self.r_max = max(self.r_max, self.displacement())

    @staticmethod
    def _norms(m: torch.Tensor, per: str, side: str) -> torch.Tensor:
        """Norms of a matrix view: of each fan-in vector (row) or fan-out vector (column), or whole."""
        if per != "row":
            return m.norm()
        return m.norm(dim=1 if side == "in" else 0, keepdim=True)

    def _retract(self, m: torch.Tensor, group, state) -> None:
        if group["sphere"]:
            m.mul_(state["radius"] / self._norms(m, group["per"], group["side"]).clamp_min(1e-12))

    @torch.no_grad()
    def _step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                sphere, per, side = group["sphere"], group["per"], group["side"]
                k = group["out_ndim"]
                rows = p.shape[:k].numel() if p.dim() > 1 else 1
                matrix = p.view(rows, -1)
                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    if sphere:
                        state["radius"] = self._norms(matrix, per, side).clone()
                    if self.schedule_free:
                        state["z"] = matrix.detach().clone()
                        state["x"] = matrix.detach().clone()
                        state["lr_sq"] = 0.0
                state["t"] += 1
                g, t = p.grad, state["t"]
                b1, b2 = group["betas"]
                if group["direction"] == "muon":
                    if self.schedule_free:
                        u = orthogonalise(g.reshape(rows, -1))
                    else:
                        state["m"].mul_(group["momentum"]).add_(g)
                        u = orthogonalise((g + group["momentum"] * state["m"]).reshape(rows, -1))    # Nesterov
                else:
                    state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                    denom = (state["v"] / (1 - b2 ** t)).sqrt() + group["eps"]
                    if self.schedule_free:
                        u = g / denom
                    else:
                        state["m"].mul_(b1).add_(g, alpha=1 - b1)
                        u = (state["m"] / (1 - b1 ** t)) / denom
                    u = u.reshape(rows, -1)
                if sphere and group["step"] == "normalized":
                    u = u * state["radius"] / self._norms(u, per, side).clamp_min(1e-12)
                if not self.schedule_free:
                    matrix.sub_(u, alpha=group["lr"])
                    self._retract(matrix, group, state)
                    continue
                z, x = state["z"], state["x"]
                z.sub_(u, alpha=group["lr"])
                self._retract(z, group, state)
                # the reference's weighting: w_t = (running max of lr)^2, so the average turns uniform
                # once the lr stops rising (Defazio et al.; schedulefree/adamw_schedulefree_reference.py)
                state["lr_max"] = max(state.get("lr_max", 0.0), group["lr"])
                state["lr_sq"] += state["lr_max"] ** 2
                c = state["lr_max"] ** 2 / state["lr_sq"] if state["lr_sq"] > 0 else 1.0
                x.mul_(1 - c).add_(z, alpha=c)
                if self.sphere_average == "extrinsic":      # else the average keeps its Euclidean norm
                    self._retract(x, group, state)
                matrix.copy_(z).mul_(1 - self.sf_beta).add_(x, alpha=self.sf_beta)
                if self.sphere_average != "free":
                    self._retract(matrix, group, state)

    @contextlib.contextmanager
    def use_average(self):
        """Temporarily put the averaged point x into the parameters (for evaluation)."""
        if not self.schedule_free:
            yield
            return
        saved = []
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    state = self.state.get(p)
                    if state and "x" in state:
                        saved.append((p, p.detach().clone()))
                        p.view_as(state["x"]).copy_(state["x"])
        try:
            yield
        finally:
            with torch.no_grad():
                for p, y in saved:
                    p.copy_(y)

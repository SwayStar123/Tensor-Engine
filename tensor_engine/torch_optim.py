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
    per row), with the step either raw or normalised to lr * radius (see module docstring)."""

    def __init__(self, groups, betas=(0.9, 0.99), momentum=0.95, eps=1e-12):
        defaults = dict(betas=betas, momentum=momentum, eps=eps, direction="adam", sphere=False,
                        per="matrix", step="raw", out_ndim=1, side="in")
        super().__init__(groups, defaults)

    @staticmethod
    def _norms(m: torch.Tensor, per: str, side: str) -> torch.Tensor:
        """Norms of a matrix view: of each fan-in vector (row) or fan-out vector (column), or whole."""
        if per != "row":
            return m.norm()
        return m.norm(dim=1 if side == "in" else 0, keepdim=True)

    @torch.no_grad()
    def step(self):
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
                state["t"] += 1
                g, t = p.grad, state["t"]
                if group["direction"] == "muon":
                    state["m"].mul_(group["momentum"]).add_(g)
                    u = orthogonalise((g + group["momentum"] * state["m"]).reshape(rows, -1))    # Nesterov
                else:
                    b1, b2 = group["betas"]
                    state["m"].mul_(b1).add_(g, alpha=1 - b1)
                    state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                    u = (state["m"] / (1 - b1 ** t)) / ((state["v"] / (1 - b2 ** t)).sqrt() + group["eps"])
                    u = u.reshape(rows, -1)
                if sphere and group["step"] == "normalized":
                    u = u * state["radius"] / self._norms(u, per, side).clamp_min(1e-12)
                matrix.sub_(u, alpha=group["lr"])
                if sphere:
                    matrix.mul_(state["radius"] / self._norms(matrix, per, side).clamp_min(1e-12))

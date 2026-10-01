"""Run `calculus` optimizers (Lion, Shampoo, SOAP, Adafactor-like) on PyTorch parameters.

Each param group carries ``lr`` (and ``eps``) from the engine's rules for the `Chain` descriptor, a
``kind`` ("sgd", "adam", "lion", "muon", "shampoo", "soap") and ``out_ndim`` (leading output dims, so
a (heads, head_dim, d_model) weight is a (heads * head_dim, d_model) matrix). Vectors always use
their family's vector rule (Adam, or SGD under SGD). Small, readable reference implementations for
validation, not tuned for speed.

* Shampoo: L, R = EMAs of G G^T, G^T G; update L^-e_left M R^-e_right (M: momentum of G), inverse
  roots by eigendecomposition every ``precondition_every`` steps, damping ``eps`` added to L and R.
* SOAP: eigenbases Q_L, Q_R of the same statistics; Adam run on the rotated gradient Q_L^T G Q_R
  (second moment kept in the rotated basis), rotated back.
* Lion: sign(b1 m + (1 - b1) g), then m <- b2 m + (1 - b2) g.
"""
from __future__ import annotations

import torch

from .torch_optim import orthogonalise


def _inverse_root(stat: torch.Tensor, power: float, eps: float) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(stat + eps * torch.eye(stat.shape[0], device=stat.device, dtype=stat.dtype))
    return (vecs * vals.clamp_min(eps).pow(-power)) @ vecs.T


KINDS = ("sgd", "adam", "lion", "muon", "shampoo", "soap")


def chain_direction(kind: str, g: torch.Tensor, state: dict, t: int, betas, eps: float, momentum: float = 0.95,
                    stat_beta: float = 0.99, e_left: float = 0.25, e_right: float = 0.25, every: int = 10) -> torch.Tensor:
    """The update direction (per unit lr) of one calculus transform for matrix gradient g at step t,
    updating ``state`` (m, v, and L, R / eigenbases for shampoo and soap). betas[0] = 0 drops the first
    moment (schedule-free's z step)."""
    b1, b2 = betas
    if "m" not in state:
        state["m"], state["v"] = torch.zeros_like(g), torch.zeros_like(g)
    if kind == "sgd":
        state["m"].mul_(b1).add_(g)
        return state["m"].clone()
    if kind == "adam":
        state["m"].mul_(b1).add_(g, alpha=1 - b1)
        state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
        return (state["m"] / (1 - b1 ** t)) / ((state["v"] / (1 - b2 ** t)).sqrt() + eps)
    if kind == "lion":
        u = torch.sign(state["m"] * b1 + g * (1 - b1))
        state["m"].mul_(b2).add_(g, alpha=1 - b2)
        return u
    if kind == "muon":
        state["m"].mul_(momentum).add_(g)
        return orthogonalise(g + momentum * state["m"])
    if kind not in ("shampoo", "soap"):
        raise ValueError(f"unknown kind {kind!r}")
    if "L" not in state:
        state["L"] = torch.zeros(g.shape[0], g.shape[0], device=g.device, dtype=g.dtype)
        state["R"] = torch.zeros(g.shape[1], g.shape[1], device=g.device, dtype=g.dtype)
    sb = stat_beta
    state["L"].mul_(sb).add_(g @ g.T, alpha=1 - sb)
    state["R"].mul_(sb).add_(g.T @ g, alpha=1 - sb)
    state["m"].mul_(b1).add_(g, alpha=1 - b1)
    refresh = (t - 1) % every == 0
    if kind == "shampoo":
        if refresh:
            correction = 1 - sb ** t
            state["PL"] = _inverse_root(state["L"] / correction, e_left, eps)
            state["PR"] = _inverse_root(state["R"] / correction, e_right, eps)
        return state["PL"] @ (state["m"] / (1 - b1 ** t)) @ state["PR"]
    # SOAP: Adam in the eigenbasis of L and R
    if refresh:
        state["QL"] = torch.linalg.eigh(state["L"] + eps * torch.eye(g.shape[0], device=g.device, dtype=g.dtype))[1]
        state["QR"] = torch.linalg.eigh(state["R"] + eps * torch.eye(g.shape[1], device=g.device, dtype=g.dtype))[1]
    QL, QR = state["QL"], state["QR"]
    rotated = QL.T @ g @ QR
    state["v"].mul_(b2).addcmul_(rotated, rotated, value=1 - b2)
    m_rot = QL.T @ (state["m"] / (1 - b1 ** t)) @ QR
    return QL @ (m_rot / ((state["v"] / (1 - b2 ** t)).sqrt() + eps)) @ QR.T


class ChainOptimizer(torch.optim.Optimizer):
    def __init__(self, groups, betas=(0.9, 0.99), stat_beta: float = 0.99, momentum: float = 0.95,
                 e_left: float = 0.25, e_right: float = 0.25, precondition_every: int = 10):
        defaults = dict(betas=betas, eps=1e-8, kind="adam", out_ndim=1)
        super().__init__(groups, defaults)
        self.stat_beta, self.momentum = stat_beta, momentum
        self.e_left, self.e_right, self.every = e_left, e_right, precondition_every

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                # vectors follow the chain's vector rule: SGD under SGD, sign under Lion, else Adam
                kind = group["kind"] if p.dim() > 1 else (group["kind"] if group["kind"] in ("sgd", "lion") else "adam")
                rows = p.shape[:group["out_ndim"]].numel() if p.dim() > 1 else 1
                g = p.grad.reshape(rows, -1)
                state = self.state[p]
                state["t"] = state.get("t", 0) + 1
                u = chain_direction(kind, g, state, state["t"], group["betas"], group["eps"], self.momentum,
                                    self.stat_beta, self.e_left, self.e_right, self.every)
                p.view(rows, -1).sub_(u, alpha=group["lr"])

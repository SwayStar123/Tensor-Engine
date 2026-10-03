"""The torch code of the calculus transforms' update directions (`calculus.Transform.execute` calls it).

Each ``_<name>(g, state, t, ...)`` is the update direction per unit lr of one transform for the (rows, cols)
gradient g at step t (1-based), updating ``state`` (its own keys, created on first use). ``schedule_free``: no
first moment (schedule-free's z step). The state is shared with the optimizer's own keys: directions use only m, v,
L, R, PL, PR, QL, QR (`torch_optim.EngineOptimizer` uses t, radius, z, x, lr_sq, lr_max, grown). Matrices are
(fan_out, fan_in) views. Small, readable reference implementations for validation, not tuned for speed.

* Shampoo: L, R = EMAs of G G^T, G^T G; update L^-e_left M R^-e_right (M: momentum of G), inverse
  roots by eigendecomposition every ``every`` steps, damping ``eps`` added to L and R.
* SOAP: eigenbases Q_L, Q_R of the same statistics; Adam run on the rotated gradient Q_L^T G Q_R
  (second moment kept in the rotated basis), rotated back.
* Lion: sign(b1 m + (1 - b1) g), then m <- b2 m + (1 - b2) g.
* Muon: Nesterov momentum, then Newton-Schulz orthogonalisation (`newton_schulz.orthogonalise`).
* Balanced (DeepSeek-V4.1-Flash's Sinkhorn-balanced update): Nesterov EMA momentum, then `balance`.

Also `ChainOptimizer` and the by-name entry points kept for compatibility (``KINDS``, `chain_direction`,
re-exported `calculus.transform_named` / `group_transform`), and `TransformGroups`, which keeps the transforms in
param groups out of `state_dict` (plain data, loadable with ``torch.load(weights_only=True)``).
"""
from __future__ import annotations

import torch

from .calculus import (LEGACY_DIRECTION, executed_transforms, group_transform,  # noqa: F401  (re-exported)
                       transform_named)
from .newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, orthogonalise  # noqa: F401  (re-exported)

KINDS = tuple(t.name for t in executed_transforms())


def _inverse_root(stat: torch.Tensor, power: float, eps: float) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(stat + eps * torch.eye(stat.shape[0], device=stat.device, dtype=stat.dtype))
    return (vecs * vals.clamp_min(eps).pow(-power)) @ vecs.T


def _moments(state: dict, g: torch.Tensor) -> None:
    if "m" not in state:
        state["m"], state["v"] = torch.zeros_like(g), torch.zeros_like(g)


def _sgd(g, state, t, betas, schedule_free):
    b1 = 0.0 if schedule_free else betas[0]
    _moments(state, g)
    state["m"].mul_(b1).add_(g)
    return state["m"].clone()


def _adam(g, state, t, betas, eps, schedule_free):
    b1, b2 = (0.0 if schedule_free else betas[0]), betas[1]
    _moments(state, g)
    state["m"].mul_(b1).add_(g, alpha=1 - b1)
    state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
    return (state["m"] / (1 - b1 ** t)) / ((state["v"] / (1 - b2 ** t)).sqrt() + eps)


def _lion(g, state, t, betas, schedule_free):
    b1, b2 = (0.0 if schedule_free else betas[0]), betas[1]
    _moments(state, g)
    u = torch.sign(state["m"] * b1 + g * (1 - b1))
    state["m"].mul_(b2).add_(g, alpha=1 - b2)
    return u


def _muon(g, state, t, eps, momentum, schedule_free):
    if schedule_free:
        return orthogonalise(g, eps=eps)
    _moments(state, g)
    state["m"].mul_(momentum).add_(g)
    return orthogonalise(g + momentum * state["m"], eps=eps)        # Nesterov


def balance(g, tau: float = 1e-3, iterations: int = 11, side: str = "in"):
    """The Sinkhorn balancing of a 2-d tensor (`update_norms.Balanced`): rows with l2 norm <= tau x the mean row norm
    zeroed, then ``iterations`` (odd) alternating l2 normalisations of the rows and the columns, rows first and last,
    times sqrt(row length): unit-RMS rows. ``side="out"``: the same on the transpose (unit-RMS columns). A zero row or
    column stays zero (its norm is clamped at 1e-30, as Lean's x / 0 = 0 in `claims.BALANCED_*`). Stateless and
    vmappable (the confinement null measures its correlation map, `sampled_map`)."""
    if side == "out":
        return balance(g.T, tau, iterations, "in").T
    rho = g.norm(dim=1, keepdim=True)
    u = g * (rho > tau * rho.mean())
    for k in range(iterations):
        u = u / u.norm(dim=1 - k % 2, keepdim=True).clamp_min(1e-30)
    return u * u.shape[1] ** 0.5


def _balanced(g, state, schedule_free, momentum, tau, iterations, side):
    """M <- b M + (1 - b) G, then `balance` of b M + (1 - b) G (Nesterov); schedule-free: of G."""
    if schedule_free:
        return balance(g, tau, iterations, side)
    if "m" not in state:
        state["m"] = torch.zeros_like(g)
    state["m"].mul_(momentum).add_(g, alpha=1 - momentum)
    return balance(state["m"] * momentum + g * (1 - momentum), tau, iterations, side)


def _statistics(g, state, b1, stat_beta) -> None:
    """EMAs of G G^T and G^T G, and the first moment (Shampoo, SOAP)."""
    _moments(state, g)
    if "L" not in state:
        state["L"] = torch.zeros(g.shape[0], g.shape[0], device=g.device, dtype=g.dtype)
        state["R"] = torch.zeros(g.shape[1], g.shape[1], device=g.device, dtype=g.dtype)
    sb = stat_beta
    state["L"].mul_(sb).add_(g @ g.T, alpha=1 - sb)
    state["R"].mul_(sb).add_(g.T @ g, alpha=1 - sb)
    state["m"].mul_(b1).add_(g, alpha=1 - b1)


def _shampoo(g, state, t, betas, eps, schedule_free, e_left, e_right, stat_beta, every):
    b1 = 0.0 if schedule_free else betas[0]
    _statistics(g, state, b1, stat_beta)
    if (t - 1) % every == 0:
        correction = 1 - stat_beta ** t
        state["PL"] = _inverse_root(state["L"] / correction, e_left, eps)
        state["PR"] = _inverse_root(state["R"] / correction, e_right, eps)
    return state["PL"] @ (state["m"] / (1 - b1 ** t)) @ state["PR"]


def _soap(g, state, t, betas, eps, schedule_free, stat_beta, every):
    b1, b2 = (0.0 if schedule_free else betas[0]), betas[1]
    _statistics(g, state, b1, stat_beta)
    if (t - 1) % every == 0:
        state["QL"] = torch.linalg.eigh(state["L"] + eps * torch.eye(g.shape[0], device=g.device, dtype=g.dtype))[1]
        state["QR"] = torch.linalg.eigh(state["R"] + eps * torch.eye(g.shape[1], device=g.device, dtype=g.dtype))[1]
    QL, QR = state["QL"], state["QR"]
    rotated = QL.T @ g @ QR
    state["v"].mul_(b2).addcmul_(rotated, rotated, value=1 - b2)
    m_rot = QL.T @ (state["m"] / (1 - b1 ** t)) @ QR
    return QL @ (m_rot / ((state["v"] / (1 - b2 ** t)).sqrt() + eps)) @ QR.T


# ----- optimizers ---------------------------------------------------------------------------------------------

class TransformGroups:
    """Keeps param groups' transforms (objects) out of `state_dict`, so it is plain data, and puts them back on
    `load_state_dict` (a loaded state keeps this optimizer's transforms, as for any other construction setting)."""

    def state_dict(self):
        state = super().state_dict()
        for group in state["param_groups"]:
            group.pop("transform", None)
        return state

    def load_state_dict(self, state_dict):
        transforms = [group.get("transform") for group in self.param_groups]
        super().load_state_dict(state_dict)
        for group, transform in zip(self.param_groups, transforms):
            if transform is not None:
                group["transform"] = transform


def chain_direction(kind: str, g: torch.Tensor, state: dict, t: int, betas, eps: float, momentum: float = 0.95,
                    stat_beta: float = 0.99, e_left: float = 0.25, e_right: float = 0.25, every: int = 10,
                    schedule_free: bool = False) -> torch.Tensor:
    """The update direction (per unit lr) of the transform named ``kind`` for matrix gradient g at step t,
    updating ``state``; the keyword settings apply to the transforms that have them (`calculus.with_settings`).
    ``schedule_free`` drops the first moment of every kind (Muon's momentum included): schedule-free's z step,
    as `torch_optim.EngineOptimizer` runs it."""
    transform = transform_named(kind, momentum=momentum, stat_beta=stat_beta, e_left=e_left, e_right=e_right,
                                every=every)
    return transform.execute(g, state, t, betas, eps, schedule_free)


class ChainOptimizer(TransformGroups, torch.optim.Optimizer):
    """Runs one transform per group (``transform``, or ``kind``: its name, with this optimizer's keyword settings,
    `calculus.with_settings`), with its own hyperparameters; vectors run the transform's vector rule."""

    def __init__(self, groups, betas=(0.9, 0.99), stat_beta: float = 0.99, momentum: float = 0.95,
                 e_left: float = 0.25, e_right: float = 0.25, precondition_every: int = 10):
        self.settings = dict(stat_beta=stat_beta, momentum=momentum, e_left=e_left, e_right=e_right,
                             every=precondition_every)
        super().__init__(groups, dict(betas=betas, eps=1e-8, out_ndim=1))

    def add_param_group(self, group: dict) -> None:
        super().add_param_group(group)
        group = self.param_groups[-1]
        if "transform" not in group:
            group["transform"] = transform_named(group["kind"], **self.settings)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                transform = group["transform"] if p.dim() > 1 else group["transform"].vectors()
                rows = p.shape[:group["out_ndim"]].numel() if p.dim() > 1 else 1
                g = p.grad.reshape(rows, -1)
                state = self.state[p]
                state["t"] = state.get("t", 0) + 1
                u = transform.execute(g, state, state["t"], group["betas"], group["eps"], False)
                p.view(rows, -1).sub_(u, alpha=group["lr"])

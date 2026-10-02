"""The torch code of the calculus transforms' update directions (`calculus.Transform.execute` calls it).

Each ``_<name>(g, state, t, betas, eps, momentum, schedule_free, ...)`` is the update direction per unit
lr of one transform for the (rows, cols) gradient g at step t (1-based), updating ``state`` (its own keys,
created on first use). ``schedule_free``: no first moment (schedule-free's z step). The state is shared with
the optimizer's own keys: directions use only m, v, L, R, PL, PR, QL, QR (`torch_optim.EngineOptimizer` uses
t, radius, z, x, lr_sq, lr_max, grown). Matrices are (fan_out, fan_in) views. Small, readable reference
implementations for validation, not tuned for speed.

* Shampoo: L, R = EMAs of G G^T, G^T G; update L^-e_left M R^-e_right (M: momentum of G), inverse
  roots by eigendecomposition every ``every`` steps, damping ``eps`` added to L and R.
* SOAP: eigenbases Q_L, Q_R of the same statistics; Adam run on the rotated gradient Q_L^T G Q_R
  (second moment kept in the rotated basis), rotated back.
* Lion: sign(b1 m + (1 - b1) g), then m <- b2 m + (1 - b2) g.
* Muon: Nesterov momentum, then Newton-Schulz orthogonalisation (`newton_schulz.orthogonalise`).

Also the by-name compatibility entry points (``KINDS``, `transform_named`, `chain_direction`,
`ChainOptimizer`'s ``kind``), built from the executed transforms' own names, and `ChainOptimizer`.
"""
from __future__ import annotations

import dataclasses

import torch

from .calculus import Elementwise, Identity, Kronecker, Orthogonal, Rotated, Transform
from .newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, orthogonalise  # noqa: F401  (re-exported)


def _inverse_root(stat: torch.Tensor, power: float, eps: float) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(stat + eps * torch.eye(stat.shape[0], device=stat.device, dtype=stat.dtype))
    return (vecs * vals.clamp_min(eps).pow(-power)) @ vecs.T


def _moments(state: dict, g: torch.Tensor) -> None:
    if "m" not in state:
        state["m"], state["v"] = torch.zeros_like(g), torch.zeros_like(g)


def _sgd(g, state, t, betas, eps, momentum, schedule_free):
    b1 = 0.0 if schedule_free else betas[0]
    _moments(state, g)
    state["m"].mul_(b1).add_(g)
    return state["m"].clone()


def _adam(g, state, t, betas, eps, momentum, schedule_free):
    b1, b2 = (0.0 if schedule_free else betas[0]), betas[1]
    _moments(state, g)
    state["m"].mul_(b1).add_(g, alpha=1 - b1)
    state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
    return (state["m"] / (1 - b1 ** t)) / ((state["v"] / (1 - b2 ** t)).sqrt() + eps)


def _lion(g, state, t, betas, eps, momentum, schedule_free):
    b1, b2 = (0.0 if schedule_free else betas[0]), betas[1]
    _moments(state, g)
    u = torch.sign(state["m"] * b1 + g * (1 - b1))
    state["m"].mul_(b2).add_(g, alpha=1 - b2)
    return u


def _muon(g, state, t, betas, eps, momentum, schedule_free):
    if schedule_free:
        return orthogonalise(g, eps=eps)
    _moments(state, g)
    state["m"].mul_(momentum).add_(g)
    return orthogonalise(g + momentum * state["m"], eps=eps)        # Nesterov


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


def _shampoo(g, state, t, betas, eps, momentum, schedule_free, e_left, e_right, stat_beta=0.99, every=10):
    b1 = 0.0 if schedule_free else betas[0]
    _statistics(g, state, b1, stat_beta)
    if (t - 1) % every == 0:
        correction = 1 - stat_beta ** t
        state["PL"] = _inverse_root(state["L"] / correction, e_left, eps)
        state["PR"] = _inverse_root(state["R"] / correction, e_right, eps)
    return state["PL"] @ (state["m"] / (1 - b1 ** t)) @ state["PR"]


def _soap(g, state, t, betas, eps, momentum, schedule_free, stat_beta=0.99, every=10):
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


# ----- by-name compatibility (tests and experiments name transforms by `Transform.name`) ----------------------

_NAMED = (Identity(), Elementwise(), Elementwise(damped=False), Orthogonal(), Kronecker(), Rotated())
KINDS = tuple(t.name for t in _NAMED)


def transform_named(name: str, **fields) -> Transform:
    """The executed transform called ``name`` (`Transform.name`), with those of ``fields`` it has (e.g. Shampoo's
    e_left / e_right) replaced."""
    transform = next((t for t in _NAMED if t.name == name), None)
    if transform is None:
        raise ValueError(f"unknown kind {name!r} (known: {', '.join(KINDS)})")
    own = {f.name for f in dataclasses.fields(transform)}
    return dataclasses.replace(transform, **{k: v for k, v in fields.items() if k in own})


LEGACY_DIRECTION = "adam"      # what a group naming no transform runs (`EngineOptimizer`'s historical default)


def group_transform(group: dict) -> Transform:
    """A param group's transform: ``transform``, or by name (``direction`` and ``transform_args``). Legacy:
    a group with neither runs `LEGACY_DIRECTION` (hand-built groups in older tests and experiments rely on it;
    the engine's groups, `torch_bridge.param_groups`, always carry their transform)."""
    if "transform" in group:
        return group["transform"]
    return transform_named(group.get("direction", LEGACY_DIRECTION), **group.get("transform_args", {}))


def chain_direction(kind: str, g: torch.Tensor, state: dict, t: int, betas, eps: float, momentum: float = 0.95,
                    stat_beta: float = 0.99, e_left: float = 0.25, e_right: float = 0.25, every: int = 10,
                    schedule_free: bool = False) -> torch.Tensor:
    """The update direction (per unit lr) of the transform named ``kind`` for matrix gradient g at step t,
    updating ``state``. ``schedule_free`` drops the first moment of every kind (Muon's momentum included):
    schedule-free's z step, as `torch_optim.EngineOptimizer` runs it."""
    transform = transform_named(kind, e_left=e_left, e_right=e_right)
    return transform.execute(g, state, t, betas, eps, momentum, schedule_free, stat_beta=stat_beta, every=every)


class ChainOptimizer(torch.optim.Optimizer):
    """Runs one transform per group (``transform``, or ``kind``: its name, with this optimizer's ``e_left`` /
    ``e_right``), with its own hyperparameters; vectors run the transform's vector rule."""

    def __init__(self, groups, betas=(0.9, 0.99), stat_beta: float = 0.99, momentum: float = 0.95,
                 e_left: float = 0.25, e_right: float = 0.25, precondition_every: int = 10):
        defaults = dict(betas=betas, eps=1e-8, out_ndim=1)
        super().__init__(groups, defaults)
        self.stat_beta, self.momentum = stat_beta, momentum
        self.e_left, self.e_right, self.every = e_left, e_right, precondition_every

    def _transform(self, group: dict) -> Transform:
        if "transform" in group:
            return group["transform"]
        return transform_named(group["kind"], e_left=self.e_left, e_right=self.e_right)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                transform = self._transform(group) if p.dim() > 1 else self._transform(group).vectors()
                rows = p.shape[:group["out_ndim"]].numel() if p.dim() > 1 else 1
                g = p.grad.reshape(rows, -1)
                state = self.state[p]
                state["t"] = state.get("t", 0) + 1
                u = transform.execute(g, state, state["t"], group["betas"], group["eps"], self.momentum, False,
                                      stat_beta=self.stat_beta, every=self.every)
                p.view(rows, -1).sub_(u, alpha=group["lr"])

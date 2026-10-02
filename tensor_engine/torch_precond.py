"""Execute `calculus` transforms on PyTorch tensors: one executor per transform.

`EXECUTORS` maps each `calculus.Transform` class to how it runs (`Executor`): its update direction per
unit lr for a matrix gradient, its momentum filter on the gradient sequence and its correlation map
(the two pieces of the derived pure-noise walk, `walk.py`). `torch_optim.EngineOptimizer`,
`ChainOptimizer` and `walk.noise_walk` all read a transform's execution from here, so it is defined
once: supporting an optimizer is one transform (`calculus`) plus one executor (here).

Param groups name their executor by ``direction`` (`Executor.name`: "sgd", "adam", "lion", "muon",
"shampoo", "soap") and carry the transform's own parameters as ``transform_args``. Matrices are
(fan_out, fan_in) views (``out_ndim`` leading output dims). Small, readable reference implementations
for validation, not tuned for speed.

* Shampoo: L, R = EMAs of G G^T, G^T G; update L^-e_left M R^-e_right (M: momentum of G), inverse
  roots by eigendecomposition every ``every`` steps, damping ``eps`` added to L and R.
* SOAP: eigenbases Q_L, Q_R of the same statistics; Adam run on the rotated gradient Q_L^T G Q_R
  (second moment kept in the rotated basis), rotated back.
* Lion: sign(b1 m + (1 - b1) g), then m <- b2 m + (1 - b2) g.
* Muon: Nesterov momentum, then Newton-Schulz orthogonalisation (`orthogonalise`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from .calculus import Elementwise, Identity, Kronecker, Orthogonal, Rotated, Transform

NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)      # Muon's quintic: s -> a s + b s^3 + c s^5 per singular value
NEWTON_SCHULZ_STEPS = 5


def orthogonalise(g: torch.Tensor, steps: int = NEWTON_SCHULZ_STEPS, eps: float = 1e-7) -> torch.Tensor:
    """Newton-Schulz iteration towards the nearest semi-orthogonal matrix (Muon's quintic). ``eps``
    damps the normalisation by ||G||_F (the engine's `Orthogonal.eps` rule)."""
    a, b, c = NEWTON_SCHULZ
    x = g / (g.norm() + eps)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if transposed else x


def _inverse_root(stat: torch.Tensor, power: float, eps: float) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(stat + eps * torch.eye(stat.shape[0], device=stat.device, dtype=stat.dtype))
    return (vecs * vals.clamp_min(eps).pow(-power)) @ vecs.T


# ----- the update directions -----------------------------------------------------------------------------
# Each: (g, state, t, betas, eps, momentum, schedule_free, **transform args) -> the direction per unit lr for
# the (rows, cols) gradient g at step t (1-based), updating ``state`` (its own keys, created on first use).
# ``schedule_free``: no first moment (schedule-free's z step). The state is shared with the optimizer's own
# keys: executors use only m, v, L, R, PL, PR, QL, QR (`EngineOptimizer` uses t, radius, z, x, lr_sq, lr_max,
# grown).

def _moments(state: dict, g: torch.Tensor) -> None:
    if "m" not in state:
        state["m"], state["v"] = torch.zeros_like(g), torch.zeros_like(g)


def _sgd(g, state, t, betas, eps, momentum, schedule_free, **_):
    b1 = 0.0 if schedule_free else betas[0]
    _moments(state, g)
    state["m"].mul_(b1).add_(g)
    return state["m"].clone()


def _adam(g, state, t, betas, eps, momentum, schedule_free, **_):
    b1, b2 = (0.0 if schedule_free else betas[0]), betas[1]
    _moments(state, g)
    state["m"].mul_(b1).add_(g, alpha=1 - b1)
    state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
    return (state["m"] / (1 - b1 ** t)) / ((state["v"] / (1 - b2 ** t)).sqrt() + eps)


def _lion(g, state, t, betas, eps, momentum, schedule_free, **_):
    b1, b2 = (0.0 if schedule_free else betas[0]), betas[1]
    _moments(state, g)
    u = torch.sign(state["m"] * b1 + g * (1 - b1))
    state["m"].mul_(b2).add_(g, alpha=1 - b2)
    return u


def _muon(g, state, t, betas, eps, momentum, schedule_free, **_):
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


def _shampoo(g, state, t, betas, eps, momentum, schedule_free, stat_beta=0.99, e_left=0.25, e_right=0.25,
             every=10, **_):
    b1 = 0.0 if schedule_free else betas[0]
    _statistics(g, state, b1, stat_beta)
    if (t - 1) % every == 0:
        correction = 1 - stat_beta ** t
        state["PL"] = _inverse_root(state["L"] / correction, e_left, eps)
        state["PR"] = _inverse_root(state["R"] / correction, e_right, eps)
    return state["PL"] @ (state["m"] / (1 - b1 ** t)) @ state["PR"]


def _soap(g, state, t, betas, eps, momentum, schedule_free, stat_beta=0.99, every=10, **_):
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


# ----- the pure-noise walk's pieces (see walk.py) ------------------------------------------------------------

def _ema_filter(betas, momentum):
    """An EMA first moment: h_0 = h_k / beta1^k = 1 - beta1."""
    b1 = betas[0]
    return 1 - b1, 1 - b1, b1


def _linear_map(rows, cols):
    """Linear directions (and, assuming slowly varying statistics, Adam / Shampoo / SOAP preconditioning)."""
    return lambda rho: rho


def _sign_map(rows, cols):
    return lambda rho: 2 / math.pi * np.arcsin(np.clip(rho, -1.0, 1.0))


def _orthogonal_map(rows, cols):
    from .walk import ORTHOGONAL_HIGHER, orthogonal_linear_fraction
    c1 = orthogonal_linear_fraction(rows, cols)
    grid, h = (np.array(v) for v in zip(*ORTHOGONAL_HIGHER))
    return lambda rho: c1 * rho + (1 - c1) * np.sign(rho) * np.interp(np.abs(rho), grid, h)


@dataclass(frozen=True)
class Executor:
    """How one transform runs (see module docstring).

    ``step``: the update direction; ``momentum_filter(betas, momentum)``: (a, c, r), the step's filter on
    the gradient sequence, h_0 = a, h_k = c r^k (k >= 1), without schedule-free; ``correlation_map(rows,
    cols)``: f, the direction's correlation as a function of its input's (`walk.py`); ``vectors``: whether
    it also runs on vector parameters (else they use Adam); ``args``: the transform's parameters as passed
    to ``step``; ``transposed``: those parameters for the matrix stored transposed (rows = fan-in);
    ``map_sampler``: when ``correlation_map`` is only approximate at a given shape, the direction's
    stateless form (one gradient in, the step out), whose map the confinement null measures at the
    matrix's own shape (`walk.null_correlation_map`)."""
    name: str
    step: Callable
    momentum_filter: Callable
    correlation_map: Callable
    vectors: bool = False
    args: Callable[[Transform], dict] = field(default=lambda transform: {})
    transposed: Callable[[dict], dict] = field(default=lambda args: dict(args))
    map_sampler: Callable | None = None


SGD_EXECUTOR = Executor("sgd", _sgd, lambda betas, momentum: (1.0, 1.0, betas[0]), _linear_map, vectors=True)
ADAM_EXECUTOR = Executor("adam", _adam, _ema_filter, _linear_map, vectors=True)
LION_EXECUTOR = Executor("lion", _lion,
                         lambda betas, momentum: (1 - betas[0], betas[0] * (1 - betas[1]) / betas[1], betas[1]),
                         _sign_map, vectors=True)
MUON_EXECUTOR = Executor("muon", _muon, lambda betas, momentum: (1 + momentum, momentum, momentum), _orthogonal_map,
                         map_sampler=orthogonalise)      # its higher-chaos part is tabulated at one shape
SHAMPOO_EXECUTOR = Executor("shampoo", _shampoo, _ema_filter, _linear_map,
                            args=lambda t: {"e_left": t.e_left, "e_right": t.e_right},
                            transposed=lambda a: {**a, "e_left": a["e_right"], "e_right": a["e_left"]})
SOAP_EXECUTOR = Executor("soap", _soap, _ema_filter, _linear_map)


def _elementwise(t: Elementwise) -> Executor | None:
    if t.power != 1:
        return None
    return ADAM_EXECUTOR if t.damped else LION_EXECUTOR


# transform class -> its executor for that instance (None: this instance is not executed)
EXECUTORS: dict[type, Callable[[Transform], Executor | None]] = {
    Identity: lambda t: SGD_EXECUTOR,
    Elementwise: _elementwise,
    Orthogonal: lambda t: MUON_EXECUTOR,
    Kronecker: lambda t: SHAMPOO_EXECUTOR if t.block is None else None,
    Rotated: lambda t: SOAP_EXECUTOR if t.left and t.right and t.block is None else None,
}

BY_NAME = {e.name: e for e in (SGD_EXECUTOR, ADAM_EXECUTOR, LION_EXECUTOR, MUON_EXECUTOR, SHAMPOO_EXECUTOR,
                               SOAP_EXECUTOR)}
KINDS = tuple(BY_NAME)


def executor_for(transform: Transform | None, matrix: bool = True) -> Executor | None:
    """The executor of a transform (None if it has none; looked up along the class's MRO, so a subclass
    runs as its base). A vector parameter runs its transform if the executor handles vectors, else Adam."""
    resolve = next((EXECUTORS[c] for c in type(transform).__mro__ if c in EXECUTORS), None)
    executor = resolve(transform) if resolve is not None else None
    if not matrix and (executor is None or not executor.vectors):
        return ADAM_EXECUTOR
    return executor


def executor_named(name: str) -> Executor:
    if name not in BY_NAME:
        raise ValueError(f"unknown kind {name!r}")
    return BY_NAME[name]


def chain_direction(kind: str, g: torch.Tensor, state: dict, t: int, betas, eps: float, momentum: float = 0.95,
                    stat_beta: float = 0.99, e_left: float = 0.25, e_right: float = 0.25, every: int = 10,
                    schedule_free: bool = False) -> torch.Tensor:
    """The update direction (per unit lr) of the executor named ``kind`` for matrix gradient g at step t,
    updating ``state``. ``schedule_free`` drops the first moment of every kind (Muon's momentum included):
    schedule-free's z step, as `torch_optim.EngineOptimizer` runs it."""
    return executor_named(kind).step(g, state, t, betas, eps, momentum, schedule_free, stat_beta=stat_beta,
                                     e_left=e_left, e_right=e_right, every=every)


class ChainOptimizer(torch.optim.Optimizer):
    """Runs one executor per group (``kind``), with its own hyperparameters; vectors use the executor if it
    handles vectors (SGD, sign / Lion, Adam), else Adam."""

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
                executor = executor_named(group["kind"])
                kind = executor.name if p.dim() > 1 or executor.vectors else ADAM_EXECUTOR.name
                rows = p.shape[:group["out_ndim"]].numel() if p.dim() > 1 else 1
                g = p.grad.reshape(rows, -1)
                state = self.state[p]
                state["t"] = state.get("t", 0) + 1
                u = chain_direction(kind, g, state, state["t"], group["betas"], group["eps"], self.momentum,
                                    self.stat_beta, self.e_left, self.e_right, self.every)
                p.view(rows, -1).sub_(u, alpha=group["lr"])

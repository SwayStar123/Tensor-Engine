"""Execute an engine optimizer descriptor (Adam, Muon, Sphere(...)) on PyTorch parameters.

Every param group carries, besides ``lr`` (and ``eps``), how its parameter is updated:
``direction`` ("adam", "muon", or another `torch_precond.KINDS` transform), ``sphere`` (kept at its init radius), ``per`` ("matrix" or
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

from .calculus import ADAM, Elementwise, Identity, Kronecker, Optimizer, Orthogonal, Rotated, Sphere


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
    for t >> tau; sqrt(t) without momentum. Exact without momentum; for Muon (Nesterov momentum, then
    orthogonalisation) the measured walk is ~1.29x smaller (`experiments/angular_rate.py`)."""
    tau = (1 + beta) / (1 - beta)
    return math.sqrt(t * tau - 2 * beta * (1 - beta ** t) / (1 - beta) ** 2)


def _direction(opt: Optimizer, matrix: bool) -> str:
    """The update direction this optimizer executes with (a `torch_precond.KINDS` name). Vectors use
    Adam's, SGD's under SGD. Shampoo runs with exponents 1/4, 1/4 and SOAP two-sided (the defaults)."""
    transform = getattr(opt, "transform", None)
    if isinstance(transform, Identity):
        return "sgd"
    if not matrix:
        return "adam"
    if isinstance(transform, Orthogonal):
        return "muon"
    if isinstance(transform, Elementwise) and transform.power == 1:
        return "adam" if transform.damped else "lion"
    if isinstance(transform, Kronecker) and transform.block is None:
        return "shampoo"
    if isinstance(transform, Rotated) and transform.left and transform.right and transform.block is None:
        return "soap"
    raise ValueError(f"no torch execution for {opt.name}")


def update_config(optimizer: Optimizer, param, matrix: bool, stream_dims=frozenset()) -> dict:
    """How the engine descriptor updates one parameter (``param``: the engine Param; ``stream_dims``:
    the dims of residual streams, which pick the side of per-row spheres)."""
    side = "out" if set(param.out_dims) <= set(stream_dims) and not set(param.in_dims) <= set(stream_dims) else "in"
    if isinstance(optimizer, Sphere):
        inner = optimizer.direction_for(param) if matrix else ADAM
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
    (`use_average`). On a sphere, ``sphere_average`` says how points are combined: "extrinsic"
    (default) blends and renormalises to the radius (nlerp: slower than the arc for far-apart points,
    so the running average lags); "geodesic" interpolates along the great circle (slerp: the
    intrinsic running mean); "euclidean" leaves the average x off the sphere; "free" also y.
    ``sf_r``: the reference's polynomial weighting, w_t = t^r (running max lr)^2 (r = 0: uniform).

    ``virtual_radius=True``: on a sphere with normalised steps, divide each step angle by the radius the
    matrix would have grown to without the sphere. Steps orthogonal to W grow a free matrix as
    R_t^2 = R_0^2 (1 + sum_s eta_s^2), so its angular step decays as eta_t / sqrt(1 + sum eta_s^2): the
    implicit schedule of Euclidean (scale-invariant) training, with no new constant.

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
                 sphere_average: str = "extrinsic", sf_r: float = 0.0, virtual_radius: bool = False):
        defaults = dict(betas=betas, momentum=momentum, eps=eps, direction="adam", sphere=False,
                        per="matrix", step="raw", out_ndim=1, side="in")
        super().__init__(groups, defaults)
        self.schedule_free, self.sf_beta, self.sf_r = schedule_free, sf_beta, sf_r
        self.virtual_radius = virtual_radius
        if sphere_average not in ("extrinsic", "geodesic", "euclidean", "free"):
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
        """The step angle the next step will take (lr_free): the curvature controller's, once it has
        measured (`CurvatureFeedback`), else the DoG estimate."""
        if getattr(self, "eta_override", None) is not None:
            return self.eta_override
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
                u = self._direction(group, p, state, p.grad, commit=True)
                lr = group["lr"]
                if self.virtual_radius and sphere and group["step"] == "normalized":
                    state["grown"] = state.get("grown", 1.0) + lr ** 2
                    lr = lr / math.sqrt(state["grown"])
                if not self.schedule_free:
                    matrix.sub_(u, alpha=lr)
                    self._retract(matrix, group, state)
                    continue
                z, x = state["z"], state["x"]
                z.sub_(u, alpha=lr)
                self._retract(z, group, state)
                # the reference's weighting: w_t = (running max of lr)^2, so the average turns uniform
                # once the lr stops rising (Defazio et al.; schedulefree/adamw_schedulefree_reference.py)
                state["lr_max"] = max(state.get("lr_max", 0.0), group["lr"])
                weight = state["t"] ** self.sf_r * state["lr_max"] ** 2
                state["lr_sq"] += weight
                c = weight / state["lr_sq"] if state["lr_sq"] > 0 else 1.0
                if self.sphere_average == "geodesic" and sphere:
                    x.copy_(self._slerp(x, z, c, group))
                    matrix.copy_(self._slerp(z, x, self.sf_beta, group))
                    continue
                x.mul_(1 - c).add_(z, alpha=c)
                if self.sphere_average == "extrinsic":      # else the average keeps its Euclidean norm
                    self._retract(x, group, state)
                matrix.copy_(z).mul_(1 - self.sf_beta).add_(x, alpha=self.sf_beta)
                if self.sphere_average != "free":
                    self._retract(matrix, group, state)

    def _slerp(self, a: torch.Tensor, b: torch.Tensor, c: float, group) -> torch.Tensor:
        """Point a fraction c of the way from a to b along the great circle, for points on the same sphere
        (per matrix, or per row / column vector as the group's ``per`` and ``side`` say)."""
        if group["per"] == "row":
            dim = 1 if group["side"] == "in" else 0
            dot = (a * b).sum(dim, keepdim=True)
            norm = a.norm(dim=dim, keepdim=True) * b.norm(dim=dim, keepdim=True)
        else:
            dot, norm = (a * b).sum(), a.norm() * b.norm()
        theta = torch.arccos((dot / norm.clamp_min(1e-30)).clamp(-1.0, 1.0))
        sin = torch.sin(theta)
        small = sin < 1e-6
        wa = torch.where(small, torch.full_like(theta, 1 - c), torch.sin((1 - c) * theta) / sin.clamp_min(1e-6))
        wb = torch.where(small, torch.full_like(theta, c), torch.sin(c * theta) / sin.clamp_min(1e-6))
        return a * wa + b * wb

    def _direction(self, group, p, state, g: torch.Tensor, commit: bool) -> torch.Tensor:
        """The update direction (a (fan_out, fan_in) matrix view, sphere-normalised) for gradient g at
        step state["t"] (already incremented if committing). ``commit`` writes the new moments to state;
        without it the state is left untouched (a probe of the step the optimizer would take)."""
        rows = p.shape[:group["out_ndim"]].numel() if p.dim() > 1 else 1
        t = state["t"] if commit else state["t"] + 1
        b1, b2 = group["betas"]
        if group["direction"] not in ("adam", "muon"):       # the other calculus transforms
            from .torch_precond import chain_direction      # (imports this module)
            if commit:
                s = state.setdefault("chain", {})
            else:
                s = {k: v.clone() if torch.is_tensor(v) else v for k, v in state.get("chain", {}).items()}
            betas = (0.0, b2) if self.schedule_free else (b1, b2)
            u = chain_direction(group["direction"], g.reshape(rows, -1), s, t, betas, group["eps"], group["momentum"])
        elif group["direction"] == "muon":
            if self.schedule_free:
                u = orthogonalise(g.reshape(rows, -1))
            else:
                m = state["m"].mul(group["momentum"]).add_(g)
                u = orthogonalise((g + group["momentum"] * m).reshape(rows, -1))    # Nesterov
                if commit:
                    state["m"] = m
        else:
            v = state["v"].mul(b2).addcmul_(g, g, value=1 - b2)
            denom = (v / (1 - b2 ** t)).sqrt() + group["eps"]
            if self.schedule_free:
                u = g / denom
            else:
                m = state["m"].mul(b1).add_(g, alpha=1 - b1)
                u = (m / (1 - b1 ** t)) / denom
                if commit:
                    state["m"] = m
            if commit:
                state["v"] = v
            u = u.reshape(rows, -1)
        if group["sphere"] and group["step"] == "normalized":
            u = u * state["radius"] / self._norms(u, group["per"], group["side"]).clamp_min(1e-12)
        return u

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


class CurvatureFeedback:
    """Sets an lr-free `EngineOptimizer`'s step angle from the curvature along its own update.

    Every ``every`` steps, on a held-out batch (``closure`` returns its loss, differentiable twice),
    the quadratic-model step along the optimizer's update direction s (per unit of the global angle)
    is t* = -g.s / s'Hs (one Hessian-vector product). The parameters the loss is evaluated at move
    (1 - sf_beta) of the step under schedule-free, so the angle is set to c t* / (1 - sf_beta).
    Measured (docs/findings.md): the curvature adapts to the step, and at the best schedule-free angle
    the loss point moves ~0.5-0.66 t* at every width; c = 0.5-0.7 lands within 0.002-0.007 of the tuned
    angle, c = 1 runs away. Until the first measurement the DoG estimate is used.

    Schedule: the first measurement is at step ``first``; the gap to the next is a fifth of the steps
    so far, between ``min_gap`` (default: ``first``) and ``every``. ``max_rise``: a rising target is followed directly, up to
    that factor per measurement (None: every target is smoothed in log space). Defaults: every 100
    steps from step 100, always smoothed. Measuring from step 10 hurt (0.993-0.999 vs 0.965, d_model
    128): near init the curvature allows large steps, and skipping the angle-DoG phase (a natural
    warmup) moves the sphere matrices too far early (docs/findings.md).
    """

    def __init__(self, optimizer: EngineOptimizer, c: float = 0.5, every: int = 100, first: int = 100,
                 max_rise: float | None = None, min_gap: int | None = None):
        if not optimizer.lr_free:
            raise ValueError("CurvatureFeedback drives an lr_free EngineOptimizer")
        self.opt, self.c, self.every, self.first, self.max_rise = optimizer, c, every, first, max_rise
        self.min_gap = first if min_gap is None else min_gap
        self.next_at = first
        self.history: list[tuple[int, float, float]] = []      # (step, t*, angle set)

    def t_star(self, closure) -> float:
        opt = self.opt
        pairs = [(group, ratio, p) for group, ratio in zip(opt.param_groups, opt.ratios) for p in group["params"]
                 if p in opt.state and opt.state[p]]
        params = [p for _, _, p in pairs]
        loss = closure()
        grads = torch.autograd.grad(loss, params, create_graph=True)
        with torch.no_grad():
            s = [-(ratio * opt._direction(group, p, opt.state[p], g.detach(), commit=False)).reshape(p.shape)
                 for (group, ratio, p), g in zip(pairs, grads)]
        slope = sum((g * d).sum() for g, d in zip(grads, s))
        hs = torch.autograd.grad(slope, params, allow_unused=True)
        curvature = sum((h * d).sum() for h, d in zip(hs, s) if h is not None).item()
        return -slope.item() / curvature if curvature > 0 else float("inf")

    def maybe_update(self, closure) -> None:
        """Call before `optimizer.step()`; measures when the schedule (see class docstring) says so."""
        opt = self.opt
        if opt.t < self.next_at:
            return
        self.next_at = opt.t + min(self.every, max(self.min_gap, opt.t // 5))
        t_star = self.t_star(closure)
        if not math.isfinite(t_star) or t_star <= 0:
            return
        target = self.c * t_star / ((1 - opt.sf_beta) if opt.schedule_free else 1.0)
        current = getattr(opt, "eta_override", None)
        if current is None:
            eta = target
        elif target > current and self.max_rise is not None:
            eta = min(target, self.max_rise * current)
        else:
            eta = math.exp(0.5 * math.log(current) + 0.5 * math.log(target))
        opt.eta_override = eta
        self.history.append((opt.t, t_star, eta))

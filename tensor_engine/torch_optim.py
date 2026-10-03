"""Execute an engine optimizer descriptor (Adam, Muon, Sphere(...)) on PyTorch parameters.

Every param group carries, besides ``lr`` (and ``eps``), how its parameter is updated:
``transform`` (the `calculus.Transform` it runs, which executes itself; a group may instead name it by
``direction``, its `Transform.name`, with ``transform_args``: `calculus.group_transform`), ``sphere``
(kept at its init radius), ``per`` ("matrix" or "row") and ``step`` ("normalized", the default as in
`calculus.Manifold`: the step is rescaled to lr * radius; "raw": the transform's own step), and
``out_ndim``: how many leading dims are output dims (the rest
are the fan-in), so a (heads, head_dim, d_model) weight is treated as a (heads * head_dim, d_model)
matrix; ``side``: for per="row", which vectors are unit: "in" (fan-in vectors, rows) or "out" (fan-out
vectors, columns). nGPT normalises the vectors along the model (residual stream) dimension, which is
the fan-in of W_q / W_up / the head but the fan-out of W_o / W_down / the input embedding.
`update_config` gives these from the engine descriptor (the side from the graph's structure,
`torch_bridge.stream_sides`).
"""
from __future__ import annotations

import contextlib
import math
from collections import deque

import torch

from .claims import CONFINEMENT_NULL_SPREAD
from .calculus import Optimizer
from .newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, orthogonalise  # noqa: F401  (re-exported)
from .calculus import group_transform, with_settings
from .torch_precond import TransformGroups
from .sampled_map import map_error, null_correlation_map
from .walk import (confinement_floor, confinement_schedule, filter_walk, first_window_start, lag_correlation,
                   momentum_filter, sphere_dim, window_null)
from .walk import noise_walk as derived_walk


def momentum_walk(t: int, beta: float) -> float:
    """RMS displacement, in units of the step size, of t steps of pure noise after an EMA momentum
    filter with coefficient beta: sqrt(sum_ij beta^|i-j|) = sqrt(t tau - 2 beta (1 - beta^t) / (1 - beta)^2),
    tau = (1 + beta) / (1 - beta). ~ t for t << tau (momentum makes short paths coherent), ~ sqrt(tau t)
    for t >> tau; sqrt(t) without momentum. Exact for linear directions without momentum or with an
    EMA; other filters and nonlinear directions (Muon: Nesterov, then orthogonalisation, ~1.29x smaller)
    are `walk.noise_walk`."""
    tau = (1 + beta) / (1 - beta)
    return math.sqrt(t * tau - 2 * beta * (1 - beta ** t) / (1 - beta) ** 2)


def _angle(a: torch.Tensor, b: torch.Tensor) -> float:
    """Angle between two tensors, from the chord (accurate for small angles, unlike arccos)."""
    a, b = a.double(), b.double()
    return 2 * math.asin(min((a / a.norm() - b / b.norm()).norm().item() / 2, 1.0))


def update_config(optimizer: Optimizer, param, geometry, side: str = "in") -> dict:
    """How the engine descriptor updates one parameter (``param``: the engine Param; ``geometry``: its
    `param_geometry.ParamGeometry`; ``side``: which of its vectors run along the residual stream, the unit vectors of a
    per-row sphere, "in" or "out": `torch_bridge.stream_sides`): the transform it runs (read from the descriptor,
    so the executed update is the one the rules were derived for) and its manifold, if any. ``direction``: the
    transform's name, for display and older scripts only (`EngineOptimizer` runs ``transform``)."""
    transform = optimizer.transform_for(param, geometry)
    if not transform.executable:
        raise ValueError(f"no torch execution for {optimizer.name} (transform {transform})")
    manifold = optimizer.manifold_for(param, geometry)
    config = {"transform": transform, "direction": transform.name, "side": side}
    if manifold is None:
        return {**config, "sphere": False, "per": "matrix", "step": "raw"}
    return {**config, "sphere": True, "per": manifold.per, "step": manifold.step}


class EngineOptimizer(TransformGroups, torch.optim.Optimizer):
    """Any executable transform's direction (`calculus.Transform.execute`), optionally on a sphere of the
    parameter's init radius (per matrix or per row), with the step either raw or normalised to
    lr * radius (see module docstring).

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
    is how far t steps of pure noise move them, in step units (RMS over the sphere matrices), each
    after its own group's momentum filter and direction (`walk`). At the best constant angle the path is exactly as
    coherent as momentum alone makes it (docs/findings.md). ``r_eps``: the starting angle (radians;
    insensitive over ~10x); ``measure_every``: steps between angle measurements. Sphere groups must
    take normalised steps: a raw step's angle, lr |u_row| / radius, depends on the size of the
    direction u, which moves with the gradient's signal-to-noise ratio (Adam's |m / sqrt(v)| per
    entry: ~sqrt((1 - beta1) / (1 + beta1)) on pure noise, ~1 on a steady signal). No fixed
    conversion then makes eta an angle, and DoG's comparison of the distance moved with the noise walk
    in step units would confound larger steps with a more coherent path.

    ``anytime=True`` (with ``lr_free``; not schedule-free): no learning rate and no planned training
    length, so every checkpoint of one run is usable (docs/findings.md, "Duration-free lr-free").
    * Signal regime: angle-DoG as above, with this optimizer's own pure-noise walk, derived from its
      momentum filter and direction (`walk.noise_walk`; Muon's walk is ~1.29x below the EMA formula).
    * The noise regime starts when the sphere matrices are confined: their angles over the last
      ``window`` steps are below what pure noise would move them (checked every ``check_every`` steps).
      Both default to the walk's derived schedule (`walk.confinement_schedule`: window = 3 filter memories,
      a check every memory). The first window starts at step 0 when every transform's null is exact from the
      init (`first_start`, `walk.first_window_start`: Adam's early second moment is modelled, `adam_noise`),
      else after one memory.
      Each matrix's angle^2 is divided by its own exact pure-noise expectation at the executed step angles
      (`walk.window_null`: the walk on its sphere followed exactly, not the flat walk bent by
      arccos(exp(-Theta^2 / 2)), whose fourth-order error biased the old null by -0.4%), and the ratios
      are combined with inverse-variance weights (`confinement_statistic`; 1 on pure noise). It fires 3
      null standard deviations below 1, the sd derived from each matrix's own spread (normalised,
      momentum-coherent steps fluctuate less than sqrt(2 / D)); sqrt(sd^2 + floor^2) with the null's own accuracy
      floor (`confinement_floor`: it does not tighten below what the null resolves as the model grows). Without the sphere's curvature a pure
      random walk reads as confined at real angles (audit). Measured onset: steps ~100-250, varying
      with width, batch and task (findings).
    * From then (step t0, angle eta0) the engine's duration rules rendered anytime (`sde.anytime`):
      eta = eta0 (t / t0)^-1/2.
    * Polynomial averages of the parameters (weights ~ t^r; the window, ~t / (r + 1), grows with t),
      renormalised to each sphere; evaluate inside `use_average(r)`. ``average_power``: one r or a
      tuple of them (kept in parallel, e.g. to choose r on held-out data); the first is the default.

    ``momentum`` (or a group's ``momentum``): sets the transforms' own momentum where they have one (Muon's Nesterov
    momentum; `calculus.with_settings`); default 0.95 as before; None keeps each transform's setting.

    ``score_clip``: a `score_clip.ScoreClip` (QK-Clip) applied after every step, from the score maxima the step's
    training forward recorded.
    """

    def __init__(self, groups, betas=(0.9, 0.99), momentum=0.95, eps=1e-12, schedule_free: bool = False,
                 sf_beta: float = 0.9, lr_free: bool = False, r_eps: float = 1e-2, measure_every: int = 1,
                 sphere_average: str = "extrinsic", sf_r: float = 0.0, virtual_radius: bool = False,
                 anytime: bool = False, average_power=8.0, window: int | None = None, check_every: int | None = None,
                 score_clip=None):
        if score_clip is not None and schedule_free:
            raise ValueError("score_clip rescales the parameters only, not schedule-free's z and x iterates")
        self.score_clip = score_clip
        defaults = dict(betas=betas, momentum=momentum, eps=eps, sphere=False,
                        per="matrix", step="normalized", out_ndim=1, side="in")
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
            if any(g["sphere"] and g.get("group_ndim", 0) for g in self.param_groups):
                raise NotImplementedError("lr_free with a stack of sphere matrices (`Param.group_dims`): the angle "
                                          "bookkeeping is per stored parameter, not per member")
            raw = [g.get("name", i) for i, g in enumerate(self.param_groups) if g["sphere"] and g["step"] == "raw"]
            if raw:
                raise ValueError(
                    f"lr_free sets one global step angle, but sphere groups {raw} take raw steps, whose angle "
                    "(lr |u_row| / radius) depends on the direction's size, which changes with the gradient's "
                    "signal-to-noise ratio; no lr is an angle there. Use Sphere(..., step='normalized').")
            self.t, self.r_max, self.r_eps, self.measure_every = 0, r_eps, r_eps, measure_every
            # the pure-noise walk of each sphere matrix's own step, derived per distinct (shape, update
            # config) (`walk.noise_walk`: e.g. Muon's Nesterov momentum and orthogonalisation put it ~1.29x
            # below the EMA formula, and it depends on the matrix's aspect ratio). The anytime confinement
            # test compares each matrix with its own walk over ``window`` steps; DoG divides by their RMS at
            # every step (`walk`): each matrix's filter gives the time dependence (`walk.filter_walk`, its
            # momentum filter's lag correlation), scaled to its derived walk at ``calibration`` steps (the
            # direction's correlation map, assumed constant over time): 100, or ``window`` if given. It is not
            # tied to the derived confinement window (the scale moves by 0.4% between 60 and 100 steps).
            slowest = max((lag_correlation(*momentum_filter(g["transform"], g["betas"], schedule_free))[1]
                           for g in self.param_groups if g["sphere"]), default=0.0)
            check_every = confinement_schedule(slowest)[1] if check_every is None else check_every
            self.calibration = 100 if window is None else window
            window = 3 * check_every if window is None else window
            if window % check_every:
                raise ValueError(f"window {window} must be a multiple of check_every {check_every}")
            self.window, self.check_every = window, check_every
            walks, self.walk_window, self.sphere_ratio, self.walk_filters = {}, [], [], []
            for g, ratio in zip(self.param_groups, self.ratios):
                if not g["sphere"]:
                    continue
                for p in g["params"]:
                    self.sphere_ratio.append(ratio)
                    rows = p.shape[:g["out_ndim"]].numel()
                    config = {k: v for k, v in g.items()
                              if k in ("transform", "sphere", "per", "step", "side")}
                    key = (rows, p.numel() // rows, repr(sorted(config.items())), g["betas"])
                    if key not in walks:
                        walks[key] = derived_walk(*key[:2], config, (self.calibration,), betas=g["betas"],
                                                  schedule_free=schedule_free)[self.calibration]
                    self.walk_window.append(walks[key])
                    kappa, r = lag_correlation(*momentum_filter(g["transform"], g["betas"], schedule_free))
                    self.walk_filters.append((walks[key] / filter_walk(self.calibration, kappa, r), kappa, r))
            # the anytime confinement test's exact null (`walk.window_null`), per sphere matrix: its step's
            # momentum filter and correlation map, its sphere's dimension, its size, its lr ratio
            self.null_models = []
            for g, ratio in zip(self.param_groups, self.ratios):
                for p in (g["params"] if g["sphere"] else ()):
                    rows = p.shape[:g["out_ndim"]].numel()
                    cols = p.numel() // rows
                    filt = momentum_filter(g["transform"], g["betas"], schedule_free)
                    dim = sphere_dim(rows, cols, g.get("per", "matrix"), g.get("side", "in"))
                    self.null_models.append((filt, (g["transform"], rows, cols, tuple(g["betas"])), dim, p.numel(), ratio))
            self.null_device = self.anchors[0][0].device
            # the first window starts at 0 when every transform's null is exact from the init, else after one memory
            self.first_start = first_window_start(check_every, [g["transform"] for g in self.param_groups if g["sphere"]])
            # claims.CONFINEMENT_NULL_SPREAD (proved): Var|X|^2 / E^2 = 2 / D for D i.i.d. Gaussian coordinates
            # (a lower bound when the matrices' step sizes differ). Not the detector's spread any more: exactly
            # normalised, momentum-coherent steps fluctuate less (`confinement_null`)
            self.null_spread = math.sqrt(CONFINEMENT_NULL_SPREAD.value("numerator") / sum(p.numel() for p, _ in self.anchors))
        self.anytime = anytime
        if anytime:
            if not lr_free or schedule_free:
                raise ValueError("anytime needs lr_free and is not combined with schedule_free")
            from .sde import schedule
            self.duration_rules = schedule(normalises_gradient=True)
            powers = tuple(average_power) if isinstance(average_power, (tuple, list)) else (average_power,)
            self.average_powers = powers
            self.t0, self.eta0, self.etas = None, None, []
            self.checks: list[tuple[int, float, float]] = []     # (step, statistic, its null sd)
            self.snapshots: deque = deque(maxlen=window // check_every + 1)
            self.snapshots.append((0, [q.clone() for _, q in self.anchors]))        # the init: a window may start there
            self.params = [p for g in self.param_groups for p in g["params"]]
            self.on_sphere = {id(p) for g in self.param_groups if g["sphere"] for p in g["params"]}
            self.averages = {r: [p.detach().clone() for p in self.params] for r in powers}

    def add_param_group(self, group: dict) -> None:
        """A group runs its ``transform`` (or the one it names: `calculus.group_transform`), with the group's or
        this optimizer's ``momentum`` if given."""
        if "kind" in group:
            raise ValueError(f"param group {group.get('name', '')!r} has a ChainOptimizer 'kind'; EngineOptimizer "
                             "groups carry a 'transform' (or name it by 'direction')")
        super().add_param_group(group)
        group = self.param_groups[-1]
        group["transform"] = with_settings(group_transform(group), momentum=group["momentum"])
        if not group["transform"].executable:
            raise ValueError(f"param group {group.get('name', '')!r}: no torch execution for transform "
                             f"{group['transform']}")

    @property
    def angle(self) -> float:
        """The step angle the next step will take (lr_free): the curvature controller's, once it has
        measured (`CurvatureFeedback`), else the DoG estimate."""
        if getattr(self, "eta_override", None) is not None:
            return self.eta_override
        if self.anytime and self.t0 is not None:
            from .sde import anytime
            return self.eta0 * anytime(self.duration_rules, self.t + 1, self.t0)["lr"]
        return self.r_max / self.walk(self.t + 1)

    def walk(self, t: int) -> float:
        """How far t steps of pure noise move the sphere matrices, in step units (RMS over the matrices,
        each with its own group's filter and direction; see ``lr_free`` in the class docstring)."""
        return math.sqrt(sum((scale * filter_walk(t, kappa, r)) ** 2 for scale, kappa, r in self.walk_filters)
                         / len(self.walk_filters))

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
        if self.anytime:
            self._anytime_update(eta)
        elif self.t % self.measure_every == 0:
            self.r_max = max(self.r_max, self.displacement())

    @torch.no_grad()
    def _anytime_update(self, eta: float) -> None:
        for r, average in self.averages.items():
            c = (r + 1) / (self.t + r)
            for a, p in zip(average, self.params):
                a.mul_(1 - c).add_(p.detach(), alpha=c)
                if id(p) in self.on_sphere:               # extrinsic mean: back to the radius
                    a.mul_(p.norm() / a.norm().clamp_min(1e-30))
        if self.t0 is not None:
            return
        self.etas.append(eta)
        self.r_max = max(self.r_max, self.displacement())
        sphere = [p for p, _ in self.anchors]
        if self.t % self.check_every == 0:
            self.snapshots.append((self.t, [p.detach().clone() for p in sphere]))
        # the first window starts at ``first_start``: 0 if every transform's null is exact from the init (Adam's
        # early steps are modelled), else after one filter memory (`walk.first_window_start`)
        if self.t % self.check_every == 0 and self.t >= self.window + self.first_start:
            past = next((snap for s, snap in self.snapshots if s == self.t - self.window), None)
            if past is None:
                return
            moved = [_angle(p, q) ** 2 for p, q in zip(sphere, past)]
            statistic, spread = self.confinement_statistic(moved)
            self.checks.append((self.t, statistic, spread))
            if statistic < 1 - 3 * math.hypot(spread, self.confinement_floor()):   # confined: the noise regime starts
                self.t0, self.eta0 = self.t, eta

    def confinement_null(self) -> list[tuple[float, float]]:
        """Per sphere matrix, (E theta^2, Var theta^2 / E^2) of the angle it would move over the last
        ``window`` steps on pure noise, at the executed step angles (ratio x eta_s for every step so far):
        `walk.window_null`, the exact walk on its sphere (beyond the arccos(exp(-Theta^2 / 2)) bending).

        A correlation map measured by sampling (`walk.SampledMap`) is refined until its standard error
        can move the statistic by at most 0.1 null sd: the bound is each matrix's map sensitivity
        (`walk.sphere_walk_null`) times its weight, summed over the matrices sharing the map."""
        for _ in range(3):
            null = self._window_nulls()
            weights = [1 / rel_var for _, rel_var, _ in null]
            total = sum(weights)
            sd = math.sqrt(1 / total)
            impact: dict = {}
            for (_, shape, *_), w, (_, _, sensitivity) in zip(self.null_models, weights, null):
                impact[shape] = impact.get(shape, 0.0) + w / total * sensitivity
            coarse = [(f, 0.1 * sd / s) for f, s in ((null_correlation_map(*shape, device=self.null_device), s)
                                                     for shape, s in impact.items())
                      if hasattr(f, "refine") and f.standard_error * s > 0.1 * sd]
            if not coarse:
                break
            for f, error in coarse:
                f.refine(error)
        return [(mean, rel_var) for mean, rel_var, _ in null]

    def confinement_floor(self) -> float:
        """The null's own accuracy as a relative error of the statistic (`walk.confinement_floor`): each matrix's map
        error (the early-step model's remainder, a measured map's interpolation error) times its map sensitivity,
        with the statistic's inverse-variance weights. The threshold is 3 sqrt(sd^2 + floor^2): it does not tighten
        below what the null can resolve."""
        null = self._window_nulls()
        errors = [map_error(null_correlation_map(*shape, device=self.null_device)) for _, shape, *_ in self.null_models]
        return confinement_floor([1 / rel_var for _, rel_var, _ in null], [s for _, _, s in null], errors)

    def _window_nulls(self) -> list[tuple[float, float, float]]:
        cache, out = {}, []
        for key in self.null_models:
            if key not in cache:
                filt, shape, dim, numel, ratio = key
                angles = [ratio * e for e in self.etas]
                f = null_correlation_map(*shape, device=self.null_device)
                cache[key] = window_null(filt, f, angles, self.window, dim, numel)
            out.append(cache[key])
        return out

    def confinement_statistic(self, moved) -> tuple[float, float]:
        """(statistic, its null sd) for the angles^2 the sphere matrices moved over the window: the
        inverse-variance-weighted mean of each matrix's ratio to its own exact null (`confinement_null`),
        1 on pure noise, with sd sqrt(1 / sum_m 1 / s_m^2) from the matrices' own relative spreads s_m
        (independent under pure noise)."""
        null = self.confinement_null()
        weights = [1 / rel_var for _, rel_var in null]
        total = sum(weights)
        statistic = sum(w * m / mean for w, m, (mean, _) in zip(weights, moved, null)) / total
        return statistic, math.sqrt(1 / total)

    @staticmethod
    def _norms(m: torch.Tensor, per: str, side: str) -> torch.Tensor:
        """Norms of a matrix view: of each fan-in vector (row) or fan-out vector (column), or whole."""
        if per != "row":
            return m.norm()
        return m.norm(dim=1 if side == "in" else 0, keepdim=True)

    def _retract(self, m: torch.Tensor, group, state) -> None:
        if group["sphere"]:
            m.mul_(state["radius"] / self._norms(m, group["per"], group["side"]).clamp_min(1e-12))

    @staticmethod
    def _members(group, p) -> tuple[int, int]:
        """(members, rows) of a parameter as the optimizer sees it: its ``group_ndim`` leading dims stack independent
        members (each its own matrix: orthogonalised, normalised and kept on its sphere on its own; 1 for a single
        matrix), the next ``out_ndim`` are a member's rows (its fan-out)."""
        stacked = group.get("group_ndim", 0)
        members = p.shape[:stacked].numel() if stacked else 1
        rows = p.shape[stacked:stacked + group["out_ndim"]].numel() if p.dim() > 1 else 1
        return members, rows

    @torch.no_grad()
    def _step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                members, rows = self._members(group, p)
                if group.get("group_ndim", 0) == 0:
                    self._step_matrix(group, p.view(rows, -1), p.grad, self.state[p])
                    continue
                views, grads = p.view(members, rows, -1), p.grad.reshape(members, rows, -1)
                states = self.state[p].setdefault("members", [{} for _ in range(members)])
                for matrix, grad, state in zip(views, grads, states):
                    self._step_matrix(group, matrix, grad, state)
        if self.score_clip is not None:
            self.score_clip.apply(self)

    def _step_matrix(self, group, matrix: torch.Tensor, grad: torch.Tensor, state: dict) -> None:
        """One step of one matrix (a (rows, cols) view of the parameter or of one member of a stack)."""
        sphere, per, side = group["sphere"], group["per"], group["side"]
        if not state:
            state["t"] = 0
            if sphere:
                state["radius"] = self._norms(matrix, per, side).clone()
            if self.schedule_free:
                state["z"] = matrix.detach().clone()
                state["x"] = matrix.detach().clone()
                state["lr_sq"] = 0.0
        state["t"] += 1
        u = self._direction_matrix(group, state, grad.reshape(matrix.shape), commit=True)
        lr = group["lr"]
        if self.virtual_radius and sphere and group["step"] == "normalized":
            state["grown"] = state.get("grown", 1.0) + lr ** 2
            lr = lr / math.sqrt(state["grown"])
        if not self.schedule_free:
            matrix.sub_(u, alpha=lr)
            self._retract(matrix, group, state)
            return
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
            return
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
        """The update direction (a (fan_out, fan_in) matrix view, sphere-normalised; (members, fan_out, fan_in) for a
        stack of matrices, each member its own) for gradient g at step state["t"] (already incremented if committing).
        ``commit`` writes the new moments to state; without it the state is left untouched (a probe of the step the
        optimizer would take)."""
        members, rows = self._members(group, p)
        if group.get("group_ndim", 0) == 0:
            return self._direction_matrix(group, state, g.reshape(rows, -1), commit)
        return torch.stack([self._direction_matrix(group, s, gi, commit)
                            for s, gi in zip(state["members"], g.reshape(members, rows, -1))])

    def _direction_matrix(self, group, state, g: torch.Tensor, commit: bool) -> torch.Tensor:
        """`_direction` of one (rows, cols) matrix gradient g with its own state."""
        rows = g.shape[0]
        t = state["t"] if commit else state["t"] + 1
        # the transform keeps its moments in the parameter's state; a probe runs on a copy
        s = state if commit else {k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()}
        u = group["transform"].execute(g.reshape(rows, -1), s, t, group["betas"], group["eps"], self.schedule_free)
        if group["sphere"] and group["step"] == "normalized":
            u = u * state["radius"] / self._norms(u, group["per"], group["side"]).clamp_min(1e-12)
        return u

    @contextlib.contextmanager
    def use_average(self, power=None):
        """Temporarily put the averaged point into the parameters (for evaluation): schedule-free's x,
        or an anytime polynomial average (``power``: which r; default the first)."""
        if self.anytime:
            average = self.averages[self.average_powers[0] if power is None else power]
            with torch.no_grad():
                saved = [p.detach().clone() for p in self.params]
                for p, a in zip(self.params, average):
                    p.copy_(a)
            try:
                yield
            finally:
                with torch.no_grad():
                    for p, y in zip(self.params, saved):
                        p.copy_(y)
            return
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
                    elif state and "members" in state and "x" in state["members"][0]:     # a stack of matrices
                        saved.append((p, p.detach().clone()))
                        x = torch.stack([member["x"] for member in state["members"]])
                        p.view_as(x).copy_(x)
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

    Assumption (audit): t* uses the Euclidean Hessian of the loss in the parameters. The step is
    retracted to the sphere, which adds -(grad . W) |s|^2 / |W|^2 to the second-order term along s; it
    vanishes for scale-invariant matrices but not for, e.g., the head, whose norm sets the logit
    temperature. The fitted c absorbs this bias.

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

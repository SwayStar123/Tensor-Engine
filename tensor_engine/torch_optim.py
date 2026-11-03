"""Execute an engine optimizer descriptor (Adam, Muon, Sphere(...)) on PyTorch parameters.

Every param group carries, besides ``lr`` (and ``eps``), how its parameter is updated:
``transform`` (the `calculus.Transform` it runs, which executes itself; a group may instead name it by
``direction``, its `Transform.name`, with ``transform_args``: `calculus.group_transform`), ``sphere``
(kept at its init radius), ``per`` ("matrix" or "row") and ``step`` ("normalized", the default as in
`calculus.Manifold`: the step is rescaled to lr * radius, which on a tied matrix discards `Dual.direction`'s in-ball
guarantee; "raw": the transform's own step; "tangent": `tangent.steepest` to ``tangent_gap`` within
``tangent_iterations`` (defaults `TANGENT_DEFAULTS`), else it raises after the momentum update, so a retried step()
counts that gradient twice; its state holds the gap, iterations, ``tangent_share``, ``tangent_rounding`` and the warm
start ``tangent_u``), and ``out_ndim``: how many leading dims are output dims (the rest are the fan-in), so a (heads, head_dim, d_model)
weight is treated as a (heads * head_dim, d_model) matrix; ``side``: for per="row", which vectors are unit: "in"
(fan-in vectors, rows) or "out" (fan-out vectors, columns). nGPT normalises the vectors along the model (residual
stream) dimension, which is the fan-in of W_q / W_up / the head but the fan-out of W_o / W_down / the input embedding.
``constraint`` (default None): "stiefel" (a per-matrix sphere whose matrix keeps all singular values equal, retracted by
the polar factor; the group's parameters are projected onto it when the group is added, so the model starts on it) or
"spectral_ball" (raw steps, singular values clipped at the init's spectral norm; weight decay allowed).
`update_config` gives these from the engine descriptor (the side from the graph's structure,
`torch_bridge.stream_sides`).

``weight_decay`` (default 0): the engine's coupled decay (`calculus.Optimizer.weight_decay`: the step includes
-lr * wd * theta), applied as ``theta <- theta (1 - lr wd)`` before the direction's step, as torch.optim.AdamW does and
`codegen` renders it. A sphere group takes none (its radius replaces decay, `calculus.Assignment.weight_decay`): a
nonzero value raises.
"""
from __future__ import annotations

import contextlib
import math
from collections import deque

import torch

from .assumptions import INDEPENDENT_CONFINEMENT_RATIOS
from .calculus import (Elementwise, MemoryClass, ManifoldPer, ManifoldStep, Optimizer, group_transform, no_unit_ball,
                       transform_rule_data, with_settings)
from .newton_schulz import orthogonalise  # noqa: F401  (re-exported)
from .torch_precond import TransformGroups
from .sampled_map import SampledMap, map_error, null_correlation_map
from .sde import TrainingScale, anytime, schedule
from .max_norm import within_uses
from .tangent import steepest
from .walk import (confinement_floor, confinement_schedule, filter_walk, first_window_start, momentum_filter,
                   sphere_dim, window_null)
from .walk import noise_walk as derived_walk


DEFAULT_EPS = 1e-12      # `EngineOptimizer`'s damping where a group has none, and the base eps of measured steps
DEFAULT_BETAS = (0.9, 0.99)      # the base betas of measured steps
CONSTRAINTS = (None, "stiefel", "spectral_ball")
TANGENT_DEFAULTS = {"tangent_gap": 1e-3, "tangent_iterations": 5000}      # a tangent group's (`tangent.steepest`)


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
    transform's name, by which experiments pick out groups (`EngineOptimizer` runs ``transform``)."""
    transform = optimizer.transform_for(param, geometry)
    if not transform.executable:
        raise ValueError(f"no torch execution for {optimizer.name} (transform {transform})")
    manifold = optimizer.manifold_for(param, geometry)
    config = {"transform": transform, "direction": transform.name, "side": side}
    if manifold is None:
        return {**config, "sphere": False, "per": "matrix", "step": "raw"}
    config |= {"sphere": manifold.fixed_radius, "per": manifold.per.value, "step": manifold.step.value}
    return config if manifold.constraint is None else {**config, "constraint": manifold.constraint}


class EngineOptimizer(TransformGroups, torch.optim.Optimizer):
    """Any executable transform's direction (`calculus.Transform.execute`), optionally on a sphere of the
    parameter's init radius (per matrix or per row), with the step either raw or normalised to
    lr * radius (see module docstring).

    ``lr_free=True``: no learning rate. Each group's ``lr`` is read as its engine ratio (build the
    groups with base lr 1) and the optimizer sets one global step angle eta itself, by
    Distance-over-Gradients in angle units: eta_t = max_s theta_s / walk(t), where theta is the RMS
    angle the sphere matrices have moved from init and walk(t)
    is how far t steps of pure noise move them, in step units (RMS over the sphere matrices), each
    after its own group's momentum filter and direction (`walk`). At the best constant angle the path is exactly as
    coherent as momentum alone makes it (docs/findings.md). ``r_eps``: the starting angle (radians;
    insensitive over ~10x); ``measure_every``: steps between angle measurements. Sphere groups must
    take normalised steps: a raw step's angle, lr |u_row| / radius, depends on the size of the
    direction u, which moves with the gradient's signal-to-noise ratio (Adam's |m / sqrt(v)| per
    entry: ~sqrt((1 - beta1) / (1 + beta1)) on pure noise, ~1 on a steady signal). No fixed
    conversion then makes eta an angle, and DoG's comparison of the distance moved with the noise walk
    in step units would confound larger steps with a more coherent path.

    ``anytime=True`` (with ``lr_free``): no learning rate and no planned training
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
      (`walk.window_null`: the walk on its sphere followed exactly; the flat walk bent by
      arccos(exp(-Theta^2 / 2)) has a fourth-order error of -0.4%), and the ratios
      are combined with inverse-variance weights (`confinement_statistic`; 1 on pure noise). Its reported null sd
      assumes independent per-matrix ratios (`confinement_assumptions`); shared-minibatch gradients can violate this
      stated assumption. It fires
      3 null standard deviations below 1, the sd derived from each
      matrix's own spread (normalised, momentum-coherent steps fluctuate less than sqrt(2 / D));
      sqrt(sd^2 + floor^2) with the null's own accuracy
      floor (`confinement_floor`: it does not tighten below what the null resolves as the model grows). Without the sphere's curvature a pure
      random walk reads as confined at real angles (audit). Measured onset: steps ~100-250, varying
      with width, batch and task (findings).
    * From then (step t0, angle eta0) the engine's duration rules rendered anytime (`sde.anytime`):
      eta = eta0 (t / t0)^-1/2; free-group weight decay follows the rule too.
      Before the switch, weight decay stays at its configured value (no duration factor).
    * Polynomial averages of the parameters (weights ~ t^r; the window, ~t / (r + 1), grows with t),
      renormalised to each sphere; evaluate inside `use_average(r)`. ``average_power``: one r or a
      tuple of them (kept in parallel, e.g. to choose r on held-out data); the first is the default.

    Each group carries its ``betas`` (`param_groups` renders them; a hand-built group names them): no default.

    ``momentum`` (or a group's ``momentum``): sets the transforms' own momentum where they have one (Muon's Nesterov
    momentum; `calculus.with_settings`); default 0.95, a fixed, declared transform setting (`Muon.momentum_filter`
    reads it), not a rendered coefficient; None keeps each transform's setting.

    ``score_clip``: a `score_clip.ScoreClip` (QK-Clip) applied after every step, from the score maxima the step's
    training forward recorded.

    `state_dict` / `load_state_dict` carry the lr-free algorithm too (step count, DoG's furthest angle, the anytime
    switch, the windows' snapshots and angles, the init anchors and the averages keyed by parameter index, plus
    init anchors and the averages keyed by parameter index). A resumed run continues exactly given identical
    parameters and gradients under the same deterministic execution conditions. Sampled null maps are deterministic
    prefixes derived from their identity and requested precision, so they need no checkpoint state.
    Use the same parameter layout and sphere geometry. Loading checks the groups' engine ratios, betas, transform,
    momentum, ``window``, ``check_every``, ``average_power`` and ``measure_every``: a mismatch raises.
    """

    confinement_assumptions = (INDEPENDENT_CONFINEMENT_RATIOS,)

    def __init__(self, groups, momentum=0.95, eps=DEFAULT_EPS, lr_free: bool = False,
                 r_eps: float = 1e-2, measure_every: int = 1, anytime: bool = False, average_power=8.0,
                 window: int | None = None, check_every: int | None = None, score_clip=None):
        groups = list(groups)
        missing = [g.get("name", i) if isinstance(g, dict) else i for i, g in enumerate(groups)
                   if not isinstance(g, dict) or "betas" not in g]
        if missing:
            raise ValueError(f"EngineOptimizer: groups {missing} carry no betas (each transform step reads its "
                             "group's)")
        self.score_clip = score_clip
        defaults = dict(momentum=momentum, eps=eps, sphere=False, constraint=None,
                        per="matrix", step="normalized", out_ndim=1, side="in", weight_decay=0.0,
                        memory_clocks=None, gradient_coupled_l2=False)
        super().__init__(groups, defaults)
        execution_scale = TrainingScale.weak_force()
        self.beta_duration_rules = []
        for group in self.param_groups:
            transform = group["transform"]
            data = transform_rule_data(
                transform, memory_class=group["memory_class"],
                normalised_after_filter=self._sphere_normalises(group),
                memory_clocks=group["memory_clocks"],
            )
            self.beta_duration_rules.append(schedule(data, execution_scale, betas=group["betas"]))
        self.lr_free = lr_free
        if lr_free:
            constrained = [g.get("name", i) for i, g in enumerate(self.param_groups) if g["constraint"]]
            if constrained:
                raise ValueError(f"lr_free's walk nulls are derived for the plain sphere; groups {constrained} are "
                                 "constrained (stiefel / spectral_ball)")
            self.ratios = [g["lr"] for g in self.param_groups]
            self.weight_decays = [g["weight_decay"] for g in self.param_groups]
            self.anchors = [(p, p.detach().clone()) for g in self.param_groups if g["sphere"] for p in g["params"]]
            if not self.anchors:
                raise ValueError("lr_free measures angles on sphere parameters; the optimizer has none")
            if any(g["sphere"] and g.get("group_ndim", 0) for g in self.param_groups):
                raise NotImplementedError("lr_free with a stack of sphere matrices (`Param.group_dims`): the angle "
                                          "bookkeeping is per stored parameter, not per member")
            unnormalized = [g.get("name", i) for i, g in enumerate(self.param_groups)
                            if g["sphere"] and g["step"] != ManifoldStep.NORMALIZED.value]
            if unnormalized:
                raise ValueError(
                    f"lr_free sets one global step angle, but sphere groups {unnormalized} take raw or tangent steps, "
                    "whose angle (lr |u| / radius) depends on the direction's size, which changes with the gradient's "
                    "signal-to-noise ratio; no lr is an angle there. Use Sphere(..., step='normalized').")
            self.t, self.r_max, self.r_eps, self.measure_every = 0, r_eps, r_eps, measure_every
            # the pure-noise walk of each sphere matrix's own step, derived per distinct (shape, update
            # config) (`walk.noise_walk`: e.g. Muon's Nesterov momentum and orthogonalisation put it ~1.29x
            # below the EMA formula, and it depends on the matrix's aspect ratio). The anytime confinement
            # test compares each matrix with its own walk over ``window`` steps; DoG divides by their RMS at
            # every step (`walk`): each matrix's filter gives the time dependence (`walk.filter_walk`, its
            # momentum filter's autocorrelation), scaled to its derived walk at ``calibration`` steps (the
            # direction's correlation map, assumed constant over time): 100, or ``window`` if given. It is not
            # tied to the derived confinement window (the scale moves by 0.4% between 60 and 100 steps).
            slowest = max((momentum_filter(g["transform"], g["betas"]).slowest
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
                        walks[key] = derived_walk(*key[:2], config, (self.calibration,),
                                                  betas=g["betas"])[self.calibration]
                    self.walk_window.append(walks[key])   # read by diagnostics (behaviour dump, experiments)
                    rho = momentum_filter(g["transform"], g["betas"]).autocorrelation()
                    self.walk_filters.append((walks[key] / filter_walk(self.calibration, rho), rho))
            # the anytime confinement test's exact null (`walk.window_null`), per sphere matrix: its step's
            # momentum filter and correlation map, its sphere's dimension, its size, its lr ratio
            self.null_models = []
            for g, ratio in zip(self.param_groups, self.ratios):
                for p in (g["params"] if g["sphere"] else ()):
                    rows = p.shape[:g["out_ndim"]].numel()
                    cols = p.numel() // rows
                    filt = momentum_filter(g["transform"], g["betas"])
                    dim = sphere_dim(rows, cols, g.get("per", "matrix"), g.get("side", "in"))
                    self.null_models.append((filt, (g["transform"], rows, cols, tuple(g["betas"])), dim, p.numel(), ratio))
            self.null_device = self.anchors[0][0].device
            # the first window starts at 0 when every transform's null is exact from the init, else after one memory
            self.first_start = first_window_start(check_every, [g["transform"] for g in self.param_groups if g["sphere"]])
        self.anytime = anytime
        if anytime:
            if not lr_free:
                raise ValueError("anytime needs lr_free")
            if any(g["gradient_coupled_l2"] for g in self.param_groups):
                raise ValueError("anytime rescales decoupled decay only; gradient-coupled L2 follows a different "
                                 "duration law (`weight_decay_gradient_coupled`), not rendered anytime")
            self.duration_rules = schedule(Elementwise(), execution_scale)
            self.base_betas = [tuple(group["betas"]) for group in self.param_groups]
            powers = tuple(average_power) if isinstance(average_power, (tuple, list)) else (average_power,)
            self.average_powers = powers
            self.t0, self.eta0, self.etas = None, None, []
            self.checks: list[tuple[int, float, float]] = []     # (step, statistic, its null sd)
            self.snapshots: deque = deque(maxlen=window // check_every + 1)
            self.snapshots.append((0, [q.clone() for _, q in self.anchors]))        # the init: a window may start there
            self.params = [p for g in self.param_groups for p in g["params"]]
            self.averages = {r: [p.detach().clone() for p in self.params] for r in powers}

    def add_param_group(self, group: dict) -> None:
        """A group runs its ``transform`` (or the one it names: `calculus.group_transform`), with the group's or
        this optimizer's ``momentum`` if given."""
        if "kind" in group:
            raise ValueError(f"param group {group.get('name', '')!r} has a 'kind' (the removed ChainOptimizer's key); "
                             "groups carry a 'transform' (or name it by 'direction')")
        group = dict(group)
        if "memory_class" in group:
            raise ValueError(f"param group {group.get('name', '')!r}: memory_class is configured on its transform")
        if "per" in group:
            group["per"] = ManifoldPer(group["per"]).value
        if "step" in group:
            group["step"] = ManifoldStep(group["step"]).value
        super().add_param_group(group)
        group = self.param_groups[-1]
        self._validate_constraint(group)
        group["transform"] = with_settings(group_transform(group), momentum=group["momentum"])
        if not group["transform"].executable:
            raise ValueError(f"param group {group.get('name', '')!r}: no torch execution for transform "
                             f"{group['transform']}")
        resolved = (MemoryClass.FIXED if self._sphere_normalises(group) or group["transform"].normalises_after_filter
                    else group["transform"].memory_class)
        group["memory_class"] = resolved.value
        self._validate_decay(group)
        self._validate_tangent(group)
        if group["constraint"] == "stiefel":
            self._project_stiefel(group)

    @staticmethod
    def _sphere_normalises(group) -> bool:
        """Whether the sphere normalises the filtered direction: a normalised or tangent step."""
        return group["sphere"] and group["step"] != ManifoldStep.RAW.value

    @staticmethod
    def _validate_tangent(group):
        name = group.get("name", "")
        if group["step"] != ManifoldStep.TANGENT.value:
            given = sorted(TANGENT_DEFAULTS.keys() & group.keys())
            if given:
                raise ValueError(f"param group {name!r}: {given} apply to step='tangent' only")
            return
        for key, value in TANGENT_DEFAULTS.items():
            group.setdefault(key, value)
        if not group["sphere"]:
            raise ValueError(f"param group {name!r}: a tangent step needs a manifold (sphere=True)")
        if group["transform"].unit_ball() is None:
            raise ValueError(f"param group {name!r}: {no_unit_ball(group['transform'])}")

    @staticmethod
    def _validate_constraint(group):
        name, constraint = group.get("name", ""), group["constraint"]
        if constraint not in CONSTRAINTS:
            raise ValueError(f"param group {name!r}: unknown constraint {constraint!r}")
        if constraint == "stiefel" and not (group["sphere"] and group["per"] == "matrix"):
            raise ValueError(f"param group {name!r}: stiefel needs sphere=True and per='matrix'")
        if constraint == "spectral_ball" and (group["sphere"] or group["step"] != "raw"):
            raise ValueError(f"param group {name!r}: spectral_ball needs sphere=False and step='raw'")

    @torch.no_grad()
    def _project_stiefel(self, group):
        """Put every member matrix on its manifold: the init is a Gaussian, not on it."""
        for p in group["params"]:
            members, rows = self._members(group, p)
            for m in p.view(members, rows, -1):
                if not m.norm() > 0:
                    raise ValueError(f"param group {group.get('name', '')!r}: stiefel needs a nonzero init")
                self._retract(m, group, {"radius": m.norm().clone()})

    @staticmethod
    def _validate_decay(group):
        if group["sphere"] and group["weight_decay"]:
            raise ValueError(f"param group {group.get('name', '')!r}: weight_decay {group['weight_decay']} on a sphere; "
                             "its radius replaces decay, so it must be 0")

    def _lr_free_config(self) -> dict:
        """What a saved lr-free state must have been built with to be loaded here."""
        betas = self.base_betas if self.anytime else [tuple(g["betas"]) for g in self.param_groups]
        config = {"ratios": list(self.ratios), "measure_every": self.measure_every, "anytime": self.anytime,
                  "groups": [{"betas": tuple(base), "transform": repr(g["transform"]),
                              "memory_clocks": repr(g["memory_clocks"]),
                              "per": g["per"], "side": g["side"], "out_ndim": g["out_ndim"],
                              "eps": g["eps"], "sphere": g["sphere"], "step": g["step"],
                              "shapes": [tuple(p.shape) for p in g["params"]]}
                             for g, base in zip(self.param_groups, betas)]}
        if self.anytime:
            config |= {"window": self.window, "check_every": self.check_every, "average_powers": list(self.average_powers)}
        return config

    def _parameter_indices(self):
        flat = [p for g in self.param_groups for p in g["params"]]
        index = {id(p): i for i, p in enumerate(flat)}
        return flat, [index[id(p)] for p, _ in self.anchors]

    def state_dict(self) -> dict:
        """The parameters' state and groups (torch's), plus ``lr_free``: the algorithm's state as plain data, with
        tensors keyed by parameter index for parameter bookkeeping."""
        state = super().state_dict()
        if not self.lr_free:
            return state
        _, on_sphere = self._parameter_indices()
        saved = {"config": self._lr_free_config(), "t": self.t, "r_max": self.r_max,
                 "anchors": dict(zip(on_sphere, (q for _, q in self.anchors))),
                 "weight_decays": list(self.weight_decays)}
        if self.anytime:
            saved |= {"t0": self.t0, "eta0": self.eta0, "etas": list(self.etas),
                      "checks": [list(check) for check in self.checks],
                      "snapshots": [[t, dict(zip(on_sphere, tensors))] for t, tensors in self.snapshots],
                      # the averages are updated in place; the anchors and snapshots are only ever replaced
                      "averages": [dict(enumerate(a.clone() for a in self.averages[r])) for r in self.average_powers]}
        state["lr_free"] = saved
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore `state_dict`, including the lr-free algorithm. The optimizer must have been built like the saved one
        (`_lr_free_config`); nothing is loaded otherwise."""
        saved = state_dict.get("lr_free")
        if self.lr_free != (saved is not None):
            raise ValueError(f"the saved state is {'' if saved else 'not '}lr_free, this optimizer is "
                             f"{'' if self.lr_free else 'not '}lr_free")
        if saved is not None and saved.get("config") != self._lr_free_config():
            raise ValueError(f"the saved lr-free state was built with {saved.get('config')}, this optimizer with "
                             f"{self._lr_free_config()}")
        for group in state_dict["param_groups"]:
            self._validate_decay(group)
        if saved is not None:
            flat, sphere = self._parameter_indices()
            required = {"t", "r_max", "anchors", "weight_decays"}
            if self.anytime:
                required |= {"t0", "eta0", "etas", "checks", "snapshots", "averages"}
            missing = required - saved.keys()
            if missing:
                raise ValueError(f"saved lr-free state is missing {sorted(missing)}")
            if set(saved["anchors"]) != set(sphere):
                raise ValueError("saved lr-free anchors do not match the sphere parameters")
            if len(saved["weight_decays"]) != len(self.param_groups):
                raise ValueError("saved lr-free weight_decays do not match the parameter groups")
            if self.anytime and len(saved["averages"]) != len(self.average_powers):
                raise ValueError("saved lr-free averages do not match average_power")

            def validate_tensors(label, tensors, indices):
                if not isinstance(tensors, dict) or set(tensors) != set(indices):
                    raise ValueError(f"saved lr-free {label} do not match the parameters")
                for index in indices:
                    if not isinstance(tensors[index], torch.Tensor) or tuple(tensors[index].shape) != tuple(flat[index].shape):
                        raise ValueError(f"saved lr-free {label} parameter {index} has the wrong shape")

            validate_tensors("anchors", saved["anchors"], sphere)
            if self.anytime:
                for snapshot in saved["snapshots"]:
                    if not isinstance(snapshot, (list, tuple)) or len(snapshot) != 2:
                        raise ValueError("saved lr-free snapshot is malformed")
                    validate_tensors("snapshot", snapshot[1], sphere)
                for average in saved["averages"]:
                    validate_tensors("average", average, range(len(flat)))
        super().load_state_dict(state_dict)
        self.__dict__.pop("_confinement_view_cache", None)
        if saved is None:
            return
        flat, sphere = self._parameter_indices()
        self.weight_decays = list(saved["weight_decays"])

        def own(tensors: dict, indices) -> list[torch.Tensor]:
            return [tensors[i].to(flat[i], copy=True) for i in indices]

        self.t, self.r_max = saved["t"], saved["r_max"]
        self.anchors = [(flat[i], q) for i, q in zip(sphere, own(saved["anchors"], sphere))]
        if self.anytime:
            self.t0, self.eta0, self.etas = saved["t0"], saved["eta0"], list(saved["etas"])
            self.checks = [tuple(check) for check in saved["checks"]]
            self.snapshots = deque(((t, own(tensors, sphere)) for t, tensors in saved["snapshots"]),
                                   maxlen=self.snapshots.maxlen)
            self.averages = {r: own(a, range(len(flat))) for r, a in zip(self.average_powers, saved["averages"])}

    @property
    def angle(self) -> float:
        """The step angle the next step will take (lr_free): the DoG estimate, or, once the anytime noise regime has
        started, the decaying angle."""
        if self.anytime and self.t0 is not None:
            return self.eta0 * anytime(self.duration_rules, self.t + 1, self.t0)["lr"]
        return self.r_max / self.walk(self.t + 1)

    def walk(self, t: int) -> float:
        """How far t steps of pure noise move the sphere matrices, in step units (RMS over the matrices,
        each with its own group's filter and direction; see ``lr_free`` in the class docstring)."""
        return math.sqrt(sum((scale * filter_walk(t, rho)) ** 2 for scale, rho in self.walk_filters)
                         / len(self.walk_filters))

    @torch.no_grad()
    def displacement(self) -> float:
        """RMS angle (radians) the sphere matrices have moved from init."""
        cos = torch.stack([(p * p0).sum() / (p.norm() * p0.norm()) for p, p0 in self.anchors])
        return torch.arccos(cos.clamp(-1.0, 1.0)).pow(2).mean().sqrt().item()

    @torch.no_grad()
    def step(self):
        if not self.lr_free:
            return self._step()
        rule = anytime(self.duration_rules, self.t + 1, self.t0) if self.anytime and self.t0 is not None else None
        eta = self.eta0 * rule["lr"] if rule is not None else self.r_max / self.walk(self.t + 1)
        decay_factor = 1.0
        if self.anytime and self.t0 is not None:
            decay_factor = rule["weight_decay"]
        for group, ratio, decay in zip(self.param_groups, self.ratios, self.weight_decays):
            group["lr"] = ratio * eta
            group["weight_decay"] = decay * decay_factor
        if rule is not None:
            for group, base, duration in zip(self.param_groups, self.base_betas, self.beta_duration_rules):
                factors = anytime(duration, self.t + 1, self.t0,
                                  coefficients=("one_minus_beta1", "one_minus_beta2"))
                group["betas"] = tuple(1 - (1 - beta) * factors[f"one_minus_beta{i}"]
                                         for i, beta in enumerate(base, 1))
        self._step()
        self.t += 1
        if self.anytime:
            self._anytime_update(eta)
        elif self.t % self.measure_every == 0:
            self.r_max = max(self.r_max, self.displacement())

    @torch.no_grad()
    def _anytime_update(self, eta: float) -> None:
        pairs = [(g, p) for g in self.param_groups for p in g["params"]]
        for r, average in self.averages.items():
            c = (r + 1) / (self.t + r)
            for (group, p), a in zip(pairs, average):
                a.mul_(1 - c).add_(p.detach(), alpha=c)
                self._retract_like(group, p, a)       # extrinsic mean: back to the sphere the step keeps p on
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

        A correlation map measured by sampling (`sampled_map.SampledMap`) is refined until its standard error
        can move the statistic by at most 0.1 null sd: the bound is each matrix's map sensitivity
        (`walk.sphere_walk_null`) times its weight, summed over the matrices sharing the map.
        Shared samples may be drawn, but every calculation reads a deterministic precision-specific prefix;
        calling this diagnostic therefore cannot change another consumer's statistics."""
        _, null = self._confinement_views()
        return [(mean, rel_var) for mean, rel_var, _ in null]

    def confinement_floor(self) -> float:
        """The null's own accuracy as a relative error of the statistic (`walk.confinement_floor`): each matrix's map
        error (the early-step model's remainder, a measured map's interpolation error) times its map sensitivity,
        with the statistic's inverse-variance weights. The threshold is 3 sqrt(sd^2 + floor^2): it does not tighten
        below what the null can resolve. It uses the same deterministic views as ``confinement_null`` and has no
        effect on later statistics."""
        views, null = self._confinement_views()
        errors = [map_error(views.get(shape, null_correlation_map(*shape, device=self.null_device)))
                  for _, shape, *_ in self.null_models]
        weights, _ = EngineOptimizer._confinement_weights([rel_var for _, rel_var, _ in null])
        return confinement_floor(weights, [s for _, _, s in null], errors)

    @staticmethod
    def _confinement_weights(relative_variances: list[float]) -> tuple[list[float], float]:
        """Return inverse-variance aggregation weights and SD."""
        if not relative_variances:
            raise ValueError("confinement aggregation needs at least one matrix")
        degenerate = [
            index for index, variance in enumerate(relative_variances)
            if not math.isfinite(variance) or variance <= 0
        ]
        if degenerate:
            raise ValueError(
                "confinement aggregation needs positive finite first-order relative variance "
                f"for every matrix; degenerate matrix indices {degenerate} in {relative_variances}"
            )
        weights = [1 / relative_variance for relative_variance in relative_variances]
        return weights, math.sqrt(1 / sum(weights))

    def _confinement_views(self):
        cached = getattr(self, "_confinement_view_cache", None)
        if cached is not None and cached[0] == self.t:
            return cached[1]
        views = {}
        for _ in range(3):
            null = self._window_nulls(views)
            weights, sd = EngineOptimizer._confinement_weights([rel_var for _, rel_var, _ in null])
            total = sum(weights)
            impact = {}
            for (_, shape, *_), weight, (_, _, sensitivity) in zip(self.null_models, weights, null):
                impact[shape] = impact.get(shape, 0.0) + weight / total * sensitivity
            changed = False
            for shape, sensitivity in impact.items():
                source = null_correlation_map(*shape, device=self.null_device)
                if isinstance(source, SampledMap) and sd > 0:
                    view = source.refine(0.1 * sd / sensitivity)
                    changed |= views.get(shape) is None or len(views[shape].values) != len(view.values)
                    views[shape] = view
            if not changed:
                break
        result = views, self._window_nulls(views) if views else null    # no refined views: ``null`` already is it
        self._confinement_view_cache = (self.t, result)
        return result

    def _window_nulls(self, views=None) -> list[tuple[float, float, float]]:
        cache, out = {}, []
        views = {} if views is None else views
        for key in self.null_models:
            if key not in cache:
                filt, shape, dim, numel, ratio = key
                angles = [ratio * e for e in self.etas]
                f = null_correlation_map(*shape, device=self.null_device)
                if isinstance(f, SampledMap):
                    f = views.get(shape, f.refine(math.inf))
                cache[key] = window_null(filt, f, angles, self.window, dim, numel)
            out.append(cache[key])
        return out

    def confinement_statistic(self, moved) -> tuple[float, float]:
        """Return the confinement statistic and its null SD, prioritising deterministic components."""
        null = self.confinement_null()
        if len(moved) != len(null):
            raise ValueError(f"confinement moved {len(moved)} matrices but the null has {len(null)}")
        weights, spread = EngineOptimizer._confinement_weights([rel_var for _, rel_var in null])
        total = sum(weights)
        statistic = sum(w * m / mean for w, m, (mean, _) in zip(weights, moved, null)) / total
        return statistic, spread

    @staticmethod
    def _norms(m: torch.Tensor, per: str, side: str) -> torch.Tensor:
        """Norms of a matrix view: of each fan-in vector (row) or fan-out vector (column), or whole."""
        if per != "row":
            return m.norm()
        return m.norm(dim=1 if side == "in" else 0, keepdim=True)

    def _retract(self, m: torch.Tensor, group, state) -> None:
        if group["constraint"] == "stiefel":
            u, _, vh = torch.linalg.svd(m, full_matrices=False)
            m.copy_(state["radius"] / math.sqrt(min(m.shape)) * (u @ vh))
        elif group["constraint"] == "spectral_ball":
            if torch.linalg.matrix_norm(m, ord=2) > state["radius"]:
                u, s, vh = torch.linalg.svd(m, full_matrices=False)
                m.copy_((u * s.clamp(max=state["radius"])) @ vh)
        elif group["sphere"]:
            m.mul_(state["radius"] / self._norms(m, group["per"], group["side"]).clamp_min(1e-12))

    def _retract_like(self, group, p: torch.Tensor, x: torch.Tensor) -> None:
        """Retract ``x`` (shaped like parameter p, e.g. its average) onto p's sphere: the matrix, each row or each
        column back to the radius the step keeps it at (`_retract`). A parameter that never stepped has no radius and
        is still at its init, which is already on its sphere. (lr_free, the only user, takes no stacks of sphere
        matrices, so p is one matrix.)"""
        state = self.state.get(p)
        if group["sphere"] and state:
            self._retract(x.view(self._members(group, p)[1], -1), group, state)

    @staticmethod
    def _members(group, p) -> tuple[int, int]:
        """(members, rows) of a parameter as the optimizer sees it: its ``group_ndim`` leading dims stack independent
        members (each its own matrix: orthogonalised, normalised and kept on its sphere on its own; 1 for a single
        matrix), the next ``out_ndim`` are a member's rows (`calculus.Transform.stored_rows`; a 1-d parameter is one
        row)."""
        if "member_shape" in group:
            return group["member_shape"]
        stacked = group.get("group_ndim", 0)
        members = p.shape[:stacked].numel() if stacked else 1
        rows = p.shape[stacked:stacked + group["out_ndim"]].numel() if p.dim() > 1 else 1
        return members, rows

    @torch.no_grad()
    def _step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and p.grad.layout != torch.strided:
                    name = group.get("name", "<unnamed>")
                    raise RuntimeError(f"parameter group {name!r}: sparse gradients have no EngineOptimizer update rule")
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if group["weight_decay"]:
                    if group["gradient_coupled_l2"]:
                        grad = grad.add(p, alpha=group["weight_decay"])
                    else:
                        keep = 1 - group["lr"] * group["weight_decay"]
                        if keep <= 0 and group["constraint"] == "spectral_ball" and not self.state[p]:
                            raise ValueError(f"param group {group.get('name', '')!r}: lr * weight_decay >= 1 erases "
                                             "the init, whose spectral norm is the ball's radius")
                        p.mul_(keep)
                members, rows = self._members(group, p)
                if group.get("group_ndim", 0) == 0 and "member_shape" not in group:
                    self._step_matrix(group, p.view(rows, -1), grad, self.state[p])
                    continue
                views, grads = p.view(members, rows, -1), grad.reshape(members, rows, -1)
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
            elif group["constraint"] == "spectral_ball":
                # the init's norm: `_step` has already applied the decay factor
                state["radius"] = torch.linalg.matrix_norm(matrix, ord=2) / (1 - group["lr"] * group["weight_decay"])
        state["t"] += 1
        g = grad.reshape(matrix.shape)
        if group["step"] == ManifoldStep.TANGENT.value:
            u = self._tangent_step(group, state, g, matrix)
        else:
            u = self._direction(group, state, g, matrix)
        matrix.sub_(u, alpha=group["lr"])
        self._retract(matrix, group, state)

    @staticmethod
    def _tangent_step(group, state, g: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        """The tangent step at ``matrix`` (per unit lr) of the transform's filtered gradient (`tangent.steepest`)."""
        transform = group["transform"]
        u = transform.filtered(g, state, group["betas"])
        ball = transform.unit_ball()
        step = steepest(u, matrix, ball, group["constraint"], group["per"], group["side"],
                        group["tangent_gap"], group["tangent_iterations"], state)
        return within_uses(ball.uses, step).to(matrix.dtype)

    def _direction(self, group, state, g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The update direction (per unit lr; sphere-normalised if the group's step is) of one (rows, cols) matrix
        gradient g of the stored matrix ``weight`` at step state["t"] (already incremented); the transform keeps its
        moments in ``state``."""
        rows = g.shape[0]
        u = group["transform"].execute(g.reshape(rows, -1), state, state["t"], group["betas"], group["eps"],
                                       weight=weight.reshape(rows, -1))
        if group["sphere"] and group["step"] == "normalized":
            u = u * state["radius"] / self._norms(u, group["per"], group["side"]).clamp_min(1e-12)
        return u

    @contextlib.contextmanager
    def use_average(self, power=None):
        """Temporarily put an anytime polynomial average into the parameters (for evaluation; ``power``: which r,
        default the first). Without ``anytime`` there is no average and the parameters are left as they are."""
        if not self.anytime:
            yield
            return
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

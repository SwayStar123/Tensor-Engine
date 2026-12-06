"""The frozen noisy quadratic the optimizer fuzzer trains on, and the engine's group rendered for it."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Callable

import numpy as np
import torch

from tensor_engine import Mono, TrainingScale, derive_for, parameterize
from tensor_engine.calculus import Chain, MemoryClass
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import Innovations, Undetermined, matched_horizon
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer, layout_item

FIXED_MEMORY = 2           # base 1 / (1 - beta) of a fixed memory, in steps
SLOW_FRACTION = 8          # a slow memory's base 1 / (1 - beta) is the base run's steps over this
BASE_EPS = 1e-8            # far below the noise's root second moment (1 / sqrt(B))
ACTIVE_EPS = 1.0           # the base eps whose optimum is searched: the base point's root second moment
GRAPH = mlp(depth=0, zero_bias=False)   # one matrix W_out (out x in) and one vector b_out, both nonzero at init
SKEWED_LAW = "skewed"
WARM_MEMORIES = 10         # a warmed state's steps at the start point, in memories 1 / (1 - beta) of its slowest beta
BETAS = {"one_minus_beta1": (0,), "one_minus_beta2": (1,), "one_minus_betas": (0, 1)}  # quantity -> betas it scales


@dataclass(frozen=True)
class Condition:
    batch: int
    steps: int

    @property
    def tokens(self) -> int:
        return self.batch * self.steps


RAYS = {"fixed_tokens": (1, -1), "fixed_batch": (0, 1), "fixed_steps": (1, 0)}   # path -> (p, q) of `ray`


def ray(kind: str) -> tuple[int, int]:
    """A path's (p, q): batch x f^p and steps x f^q per factor f; a named `RAYS` path or "ray:p:q"."""
    if kind in RAYS:
        return RAYS[kind]
    name, *exponents = kind.split(":")
    if name != "ray" or len(exponents) != 2:
        raise ValueError(f"unknown path {kind!r}")
    p, q = int(exponents[0]), int(exponents[1])
    if p + q == 0:
        raise ValueError(f"path {kind!r} has p + q = 0: no ray moves along it (use fixed_tokens for B up, K down)")
    return p, q


def variable(kind: str) -> str:
    """The path's log variable: tokens where they move along it, else batch."""
    return "tokens" if sum(ray(kind)) else "batch"


def _times(value: int, factor: int, power: int) -> int:
    if power >= 0:
        return value * factor ** power
    if value % factor ** -power:
        raise ValueError(f"{value} is not divisible by {factor}^{-power}")
    return value // factor ** -power


def path(kind: str, base: Condition, factors=(1, 2, 4)) -> tuple[Condition, ...]:
    p, q = ray(kind)
    return tuple(Condition(_times(base.batch, f, p), _times(base.steps, f, q)) for f in factors)


def path_exponent(mono: Mono, kind: str) -> Fraction:
    """d log (rendered quantity) / d log (the path's `variable`)."""
    p, q = ray(kind)
    return (p * mono.get("batch") + (p + q) * mono.get("tokens")) / (p + q or p)


@dataclass(frozen=True)
class Quadratic:
    n: int = 8
    spectrum: float = 0.0       # p in h_i = h0 i^-p
    law: str = "gaussian"       # per-sample noise: "gaussian" or "skewed"
    ratio: float = 0.1          # base-point RMS mean gradient over one sample's noise RMS
    scaling: str = "force"      # "force", "offset" or "fixed" (module docstring)
    vector: bool = False
    warm: bool = False          # the optimizer's state warmed at the start point (lr 0, `warm_steps`) before the run

    def __post_init__(self):
        if self.law not in ("gaussian", SKEWED_LAW) or self.scaling not in ("force", "offset", "fixed"):
            raise ValueError(f"unknown noise law {self.law!r} or scaling {self.scaling!r}")

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.n,) if self.vector else (self.n, self.n)

    def _profile(self) -> torch.Tensor:
        return torch.arange(1, self.n + 1, dtype=torch.float64) ** -self.spectrum

    def _unit_offset(self) -> torch.Tensor:
        draw = torch.randn(self.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        return draw / draw.square().mean().sqrt()

    def _h0(self) -> float:
        force = self._profile().reshape(-1, *[1] * (len(self.shape) - 1)) * self._unit_offset()
        return self.ratio / float(force.square().mean().sqrt())

    @property
    def curvature_scaling(self) -> Mono:
        """H's monomial in D / D_base."""
        return Mono.of(tokens="-1/2") if self.scaling == "force" else Mono()

    @property
    def offset_scaling(self) -> Mono:
        """x0 - x*'s monomial in D / D_base."""
        return Mono.of(tokens="-1/2") if self.scaling == "offset" else Mono()

    def curvature(self, tokens_ratio: float) -> torch.Tensor:
        """H's diagonal at D / D_base = ``tokens_ratio``, shaped to broadcast over a stack of parameters."""
        h = self._h0() * self._profile() * self.curvature_scaling.value({"tokens": tokens_ratio})
        return h.reshape(-1, *[1] * (len(self.shape) - 1))

    def offset(self, tokens_ratio: float) -> torch.Tensor:
        return self._unit_offset() * self.offset_scaling.value({"tokens": tokens_ratio})

    def noise(self, generator: torch.Generator, seeds: int, batch: int) -> torch.Tensor:
        """One step's gradient noise for ``seeds`` stacked parameters: the mean of ``batch`` unit samples."""
        if self.law == "gaussian":
            return torch.randn((seeds, *self.shape), generator=generator, dtype=torch.float64) / math.sqrt(batch)
        draws = torch.empty((batch, seeds, *self.shape), dtype=torch.float64).exponential_(generator=generator)
        return (draws - 1).mean(0)

    def training(self, conditions, base: Condition, base_relative: bool = False) -> TrainingScale:
        """The TrainingScale this quadratic realises over ``conditions``. The engine reads A/sigma where every axis is 1
        (`TrainingScale._dominant`), so ranges are absolute B, D and the ratio is extrapolated there along A's
        monomial; ``base_relative``: the reading the docs leave open (ranges over the base, the base point's ratio)."""
        mean = self.curvature_scaling + self.offset_scaling        # the mean gradient H (x - x*)
        unit = base if base_relative else Condition(1, 1)
        points = [sizes(c, unit) for c in conditions]
        ranges = tuple((axis, min(point[axis] for point in points), max(point[axis] for point in points))
                       for axis in ("batch", "tokens"))
        return TrainingScale(mean, displacement=self.offset_scaling, axis_ranges=ranges,
                             mean_noise_ratio=self.ratio / mean.value(sizes(base, unit)),
                             innovations=Innovations.GAUSSIAN if self.law == "gaussian" else None)


def warm_steps(quad: Quadratic, betas) -> int:
    """Steps at lr 0 before a ``quad.warm`` run: `WARM_MEMORIES` memories of the slowest beta (none when cold)."""
    return math.ceil(WARM_MEMORIES / (1 - max(betas))) if quad.warm else 0


def sizes(condition: Condition, unit: Condition) -> dict[str, float]:
    """``condition``'s batch and tokens in units of ``unit``: what `Quadratic.training`'s ranges are stated in."""
    return {"batch": condition.batch / unit.batch, "tokens": condition.tokens / unit.tokens}


def ratios(condition: Condition, base: Condition) -> dict[str, float]:
    return {"width": 1.0, **sizes(condition, base)}


@dataclass(frozen=True)
class Rendered:
    group: dict                 # the engine's param group (its own parameter dropped)
    rule: object                # the `Rule` it was rendered from
    undetermined: str | None    # why the batch/duration factors were not applied (the engine's Undetermined)


def class_betas(chain: Chain, quad: Quadratic, steps: int) -> tuple[float, float]:
    """Base betas inside the parameter's declared memory class at a base run of ``steps`` (a base constant): fixed
    `FIXED_MEMORY` steps, slow steps / `SLOW_FRACTION` (beta 0 below one step), hybrid a fixed first and slow second."""
    memory = (chain.vectors if quad.vector else chain.transform).memory_class
    fixed, slow = 1 - 1 / FIXED_MEMORY, max(0.0, 1 - SLOW_FRACTION / steps)
    return {MemoryClass.FIXED: (fixed, fixed), MemoryClass.SLOW: (slow, slow),
            MemoryClass.HYBRID: (fixed, slow)}[memory]


def render(chain: Chain, quad: Quadratic, condition: Condition, base: Condition, training: TrainingScale,
           mutant: dict[str, Mono] | None = None, base_betas: tuple[float, float] | None = None,
           base_eps: float = BASE_EPS, base_relative: bool = False) -> Rendered:
    """The engine's group for the quadratic's parameter at ``condition``, at its family's matched-horizon gamma_D
    (`sde.matched_horizon`: the quadratic is built on the family); ``mutant``: a planted extra exponent per rendered
    quantity ("lr", "eps" or one of `BETAS`). The rules read the groups' base betas (a fixed filter's side);
    ``base_relative``: ``training``'s ranges are over ``base`` (`Quadratic.training`), which is then their unit."""
    d = derive_for(GRAPH, chain)
    betas = base_betas or class_betas(chain, quad, base.steps)
    rules = parameterize(d, chain, training=training, base_betas=betas)
    name = "b_out" if quad.vector else "W_out"
    if (gamma := matched_horizon(rules[name].lr)) is not None:    # the quadratic is on its family: matched by build
        rules = parameterize(d, chain, training=replace(training, duration_exponent=gamma), base_betas=betas)
    reason = next((v.reason for v in (rules[name].lr, rules[name].eps) if isinstance(v, Undetermined)), None)
    if reason is not None:
        rules = parameterize(d, chain)
    model = GraphModel(GRAPH, d, rules, Shape({"in": quad.n, "hidden": quad.n, "out": quad.n},
                                              ratios(condition, base), {}))
    unit = base if base_relative else Condition(1, 1)
    groups = param_groups(model, 1.0, base_eps, optimizer=chain, base_betas=betas,
                          base_axis_sizes=sizes(base, unit), axis_sizes=sizes(condition, unit))
    group = next({k: v for k, v in g.items() if k != "params"} for g in groups if g["name"] == f"{name}__0")
    for quantity, extra in (mutant or {}).items():
        group = _scaled(group, quantity, extra.value(ratios(condition, base)))
    return Rendered(group, rules[name], reason)


def _scaled(group: dict, quantity: str, factor: float) -> dict:
    if quantity in ("lr", "eps"):
        if quantity not in group:
            raise ValueError(f"group has no {quantity} to scale")
        return {**group, quantity: group[quantity] * factor}
    betas = list(group["betas"])
    for index in BETAS[quantity]:
        betas[index] = 1 - (1 - betas[index]) * factor
    return {**group, "betas": tuple(betas)}


def rule_value(rule, quantity: str):
    """A rendered quantity's rule; a quantity scaling several betas (`BETAS`) only where they follow one rule."""
    if quantity not in BETAS:
        return getattr(rule, quantity)
    values = [getattr(rule, f"one_minus_beta{i + 1}") for i in BETAS[quantity]]
    if any(v != values[0] for v in values):
        raise ValueError(f"{quantity}: the betas follow different clocks {tuple(map(str, values))}")
    return values[0]


def exponent_along(rendered: Rendered, quantity: str, kind: str,
               mutant: dict[str, Mono] | None) -> tuple[Fraction | None, str | None]:
    """The engine's exponent of ``quantity`` along the path (plus the mutant's), or why there is none."""
    value = rule_value(rendered.rule, quantity)
    if rendered.undetermined is not None:
        return None, rendered.undetermined
    if not isinstance(value, Mono):
        return None, f"{quantity} rule {value} is not a monomial"
    return path_exponent(value + (mutant or {}).get(quantity, Mono()), kind), None


def engine_exponent(chain: Chain, quad: Quadratic, kind: str, base: Condition, quantity: str = "lr",
                    factors=(1, 2, 4), base_relative: bool = False,
                    base_betas: tuple[float, float] | None = None) -> tuple[Fraction | None, str | None]:
    training = quad.training(path(kind, base, factors), base, base_relative)
    rendered = render(chain, quad, base, base, training, base_betas=base_betas, base_relative=base_relative)
    return exponent_along(rendered, quantity, kind, None)


def stream_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little")


def losses(rendered: Rendered, quad: Quadratic, condition: Condition, base: Condition, quantity: str,
           log2_multipliers, seeds: int, seed: int = 0, fixed: dict[str, float] | None = None) -> np.ndarray:
    """(grid, seeds) losses after ``condition.steps`` shipped steps over the initial loss, ``quantity``'s rendered
    value times 2^m per grid point, the other quantities times ``fixed``; an invalid beta or a diverged run is inf."""
    tokens_ratio = condition.tokens / base.tokens
    h, star = quad.curvature(tokens_ratio), torch.zeros(quad.shape, dtype=torch.float64)
    start = star + quad.offset(tokens_ratio)
    transform = rendered.group["transform"]
    params, groups, valid = [], [], []
    for m in log2_multipliers:
        group = rendered.group
        for name, factor in {**(fixed or {}), quantity: 2.0 ** m}.items():
            group = _scaled(group, name, factor)
        ok = all(0 <= b < 1 for b in group["betas"])
        valid.append(ok)
        if not ok:
            continue
        p = start.expand(seeds, *quad.shape).clone().requires_grad_(True)
        params.append(p)
        groups.append(on_seeds(group, p, transform.entrywise, quad, seeds))
    optimizer = EngineOptimizer(groups) if groups else None
    if optimizer is not None:
        _warm(optimizer, quad, h, star, seeds, condition.batch, stream_seed(seed, "warm", condition.batch,
                                                                            condition.steps))
    generator = torch.Generator().manual_seed(stream_seed(seed, condition.batch, condition.steps))
    for _ in range(condition.steps):
        xi = quad.noise(generator, seeds, condition.batch)
        for p in params:
            p.grad = h * (p.detach() - star) + xi
        if optimizer is not None:
            optimizer.step()
    initial = float((h * (start - star) ** 2).sum()) / 2
    result, finals = np.full((len(valid), seeds), np.inf), iter(params)
    for i, ok in enumerate(valid):
        if ok:
            delta = next(finals).detach() - star
            final = (h * delta ** 2).flatten(1).sum(1).numpy() / 2 / initial
            result[i] = np.where(np.isfinite(final), final, np.inf)
    return result


def _warm(optimizer: EngineOptimizer, quad: Quadratic, h: torch.Tensor, star: torch.Tensor, seeds: int, batch: int,
          seed: int) -> None:
    """The most `warm_steps` of any group, shipped at lr 0 on gradients at the start point from their own stream (the
    run's noise stays the cold run's)."""
    lrs = [group["lr"] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group["lr"] = 0.0
    generator = torch.Generator().manual_seed(seed)
    for _ in range(max(warm_steps(quad, group["betas"]) for group in optimizer.param_groups)):
        xi = quad.noise(generator, seeds, batch)
        for group in optimizer.param_groups:
            for p in group["params"]:
                p.grad = h * (p.detach() - star) + xi
        optimizer.step()
    for group, lr in zip(optimizer.param_groups, lrs):
        group["lr"] = lr


def layout(entrywise: bool, quad: Quadratic, seeds: int) -> dict:
    """How the seed stack is viewed: an entrywise transform (`Transform.entrywise`) as one matrix of stacked rows
    (each entry its own history), any other as one member per seed."""
    if entrywise:
        return {"group_ndim": 0, "out_ndim": 1 if quad.vector else 2}
    if quad.vector:
        return {"member_shape": (seeds, 1)}
    return {"group_ndim": 1, "out_ndim": 1}


def on_seeds(group: dict, p, entrywise: bool, quad: Quadratic, seeds: int) -> dict:
    """``group``'s step on the quadratic's seed stack ``p``, another tensor than the one it was derived for: its stored
    layout (`layout`) restated in its contract; its transform and constraint still checked (`EngineOptimizer`)."""
    out = {**{key: value for key, value in group.items() if key != "member_shape"}, "params": [p],
           **layout(entrywise, quad, seeds)}         # only the stacking keys change: side and transpose carry over
    out["contract"] = tuple(layout_item(out) if item.startswith("layout: ") else item for item in group["contract"])
    return out


Measure = Callable[[np.ndarray], np.ndarray]    # log2 multipliers -> (grid, seeds) losses over the initial loss


def measured(rendered: Rendered, quad: Quadratic, condition: Condition, base: Condition, quantity: str, seeds: int,
             seed: int = 0, fixed: dict[str, float] | None = None) -> Measure:
    def measure(grid):
        return losses(rendered, quad, condition, base, quantity, grid, seeds, seed, fixed)

    return measure


def stacked_matches_members(chain: Chain, quad: Quadratic, steps: int = 4, seeds: int = 3) -> bool:
    """For an entrywise transform: whether ``steps`` steps of the seeds run as one stacked matrix (`layout`) equal
    them run as separate members, the check that its `entrywise` declaration holds for the executed step."""
    base = Condition(1, 64)
    rendered = render(chain, quad, base, base, quad.training((base,), base))
    start = quad.offset(1.0)
    generator = torch.Generator().manual_seed(0)
    noise = [quad.noise(generator, seeds, 1) for _ in range(steps)]
    results = []
    for entrywise in (True, False):
        p = start.expand(seeds, *quad.shape).clone().requires_grad_(True)
        optimizer = EngineOptimizer([on_seeds(rendered.group, p, entrywise, quad, seeds)])
        for xi in noise:
            p.grad = quad.curvature(1.0) * p.detach() + xi
            optimizer.step()
        results.append(p.detach())
    return torch.allclose(*results, rtol=1e-10, atol=1e-12)

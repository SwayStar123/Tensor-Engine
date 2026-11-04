"""The optimizer fuzzer: random optimizer-calculus chains run by the shipped `EngineOptimizer` on frozen noisy
quadratics; the measured optimal lr / eps / 1 - beta scaling along batch B and steps K (tokens D = B K) is checked
against the exponents `sde.schedule` derives through `parameterize`.

Setting: one parameter W (n x n, or an n-vector), L(W) = 1/2 tr((W - W*)^T H (W - W*)), H diagonal with h_i = h0 i^-p,
iid per-entry per-sample noise (Gaussian, or a centred Exp(1)) of sigma = 1, a step's gradient the mean of B samples.
`Quadratic.scaling`: "force" (H ~ D^-1/2 at an O(1) offset: `TrainingScale.weak_force`'s convention), "offset" (offset
~ D^-1/2 at a fixed H: the same TrainingScale without its O(1)-displacement premise) or "fixed" (nothing moves).

Measurement: a multiplier c on one rendered hyperparameter is swept on a log grid and the seed-mean loss after K steps
fitted by a parabola in log c around its argmin, with a seed bootstrap. A right exponent leaves c* fixed along the
path, so the slope of log c* is the residual (`Slope.residual`), tested against a band selected on heavy-ball SGD's
closed form (`calibrated_band`).

Run: python -m experiments.fuzz.optim {fuzz,cases,power,calibrate,held-out} (JSON to --out).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import norm

import tensor_engine.dual  # noqa: F401  (registers its transform classes)
import tensor_engine.filter_transforms  # noqa: F401
import tensor_engine.relative  # noqa: F401
import tensor_engine.update_norms  # noqa: F401
from experiments.fuzz.gate import clopper_pearson
from experiments.fuzz.graphs import OPTIMIZERS
from tensor_engine import Mono, TrainingScale, derive_for, parameterize
from tensor_engine.assumptions import Choice
from tensor_engine.calculus import _TRANSFORMS, Chain, MemoryClass, Transform, executed_transforms
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import Innovations, Undetermined
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

# ----- the chain generator ---------------------------------------------------------------------------------------

SETTING_RATE = 0.5      # chance that a template's setting is redrawn
WRAP_RATE = 0.5         # chance that a template's inner transform is redrawn


def _children(t: Transform) -> list[tuple[str, Transform]]:
    return [(f.name, getattr(t, f.name)) for f in dataclasses.fields(t) if isinstance(getattr(t, f.name), Transform)]


def _nested(t: Transform):
    yield t
    for _, child in _children(t):
        yield from _nested(child)


def calculus_pool() -> tuple[Transform, ...]:
    """The calculus's executed variants and every transform nested in them."""
    return tuple(dict.fromkeys(n for t in executed_transforms() for n in _nested(t)))


def composers() -> tuple[type, ...]:
    """Transform classes built from transforms alone: every required field holds one, and the class names itself."""
    names = {cls.__name__ for cls in _TRANSFORMS} | {"Transform"}
    found = []
    for cls in _TRANSFORMS:
        if not dataclasses.is_dataclass(cls) or cls.name is Transform.name:
            continue
        required = [f for f in dataclasses.fields(cls)
                    if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
        if required and all(f.type in names for f in required):
            found.append(cls)
    return tuple(found)


def transform_classes() -> frozenset[type]:
    """What a sweep must cover: the classes in the calculus's executed variants, and the composers."""
    return frozenset(type(t) for t in calculus_pool()) | frozenset(composers())


def setting_options(cls: type) -> dict[str, tuple]:
    """Per non-transform field: the values the calculus's own instances of ``cls`` use, every member of a choice they
    use, both bools."""
    seen: dict[str, dict] = {}
    for t in calculus_pool():
        if type(t) is not cls:
            continue
        for f in dataclasses.fields(t):
            value = getattr(t, f.name)
            if isinstance(value, Transform):
                continue
            options = seen.setdefault(f.name, {})
            options[_key(value)] = value
            extra = list(type(value)) if isinstance(value, Choice) else [False, True] if isinstance(value, bool) else []
            options.update((_key(v), v) for v in extra)
    return {name: tuple(options.values()) for name, options in seen.items()}


def _key(value):
    return type(value).__name__, repr(value)


def random_transform(rng: random.Random, depth: int = 2) -> Transform:
    """A calculus template with redrawn settings and inner transforms; an invalid combination raises (the engine's)."""
    pool = calculus_pool()
    covered = {type(t) for t in pool}
    templates = pool + tuple(cls for cls in composers() if cls not in covered)
    if depth <= 0:
        templates = tuple(t for t in pool if not _children(t))
    template = templates[rng.randrange(len(templates))]
    if isinstance(template, type):
        return template(**{f.name: random_transform(rng, depth - 1) for f in dataclasses.fields(template)
                           if f.default is dataclasses.MISSING})
    options = setting_options(type(template))
    changes = {}
    for f in dataclasses.fields(template):
        value = getattr(template, f.name)
        if isinstance(value, Transform):
            if rng.random() < WRAP_RATE:
                changes[f.name] = random_transform(rng, depth - 1)
        elif len(options.get(f.name, ())) > 1 and rng.random() < SETTING_RATE:
            changes[f.name] = options[f.name][rng.randrange(len(options[f.name]))]
    return dataclasses.replace(template, **changes)


@dataclass(frozen=True)
class Sweep:
    chains: tuple[Chain, ...]
    rejections: Counter      # "ExceptionType: first line" -> count, of every construction the calculus refused


def _reason(error: Exception) -> str:
    return f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"


def sweep(seed: int, attempts: int, depth: int = 2) -> Sweep:
    """``attempts`` random constructions; each the calculus accepts becomes a `Chain`, each it refuses is counted."""
    rng = random.Random(seed)
    chains, rejections = [], Counter()
    for _ in range(attempts):
        try:
            chains.append(Chain(random_transform(rng, depth)))
        except (ValueError, NotImplementedError, TypeError) as error:
            rejections[_reason(error)] += 1
    return Sweep(tuple(chains), rejections)


def _choices() -> dict[str, type]:
    found, todo = {}, list(Choice.__subclasses__())
    while todo:
        cls = todo.pop()
        found[cls.__name__] = cls
        todo.extend(cls.__subclasses__())
    return found


def _encode(value):
    if isinstance(value, Transform):
        return {"class": type(value).__name__,
                "fields": {f.name: _encode(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    if isinstance(value, Choice):
        return {"choice": type(value).__name__, "value": value.value}
    if isinstance(value, Mono):
        return {"mono": {axis: str(power) for axis, power in value.powers}}
    if isinstance(value, Fraction):
        return {"fraction": str(value)}
    if isinstance(value, tuple):
        return {"tuple": [_encode(v) for v in value]}
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": repr(value)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot describe a setting of type {type(value).__name__}: {value!r}")


def _decode(value):
    if not isinstance(value, dict):
        return value
    if "class" in value:
        classes = {cls.__name__: cls for cls in _TRANSFORMS}
        return classes[value["class"]](**{k: _decode(v) for k, v in value["fields"].items()})
    if "choice" in value:
        return _choices()[value["choice"]](value["value"])
    if "mono" in value:
        return Mono.from_dict({axis: Fraction(power) for axis, power in value["mono"].items()})
    if "fraction" in value:
        return Fraction(value["fraction"])
    if "tuple" in value:
        return tuple(_decode(v) for v in value["tuple"])
    return float(value["float"])


def describe(chain: Chain) -> dict:
    """A JSON-serialisable spec of ``chain`` (`build` inverts it)."""
    return {"transform": _encode(chain.transform)}


def build(spec: dict) -> Chain:
    return Chain(_decode(spec["transform"]))


def _reductions(node: dict):
    """Specs one step smaller: a wrapper replaced by one of its transforms, or one setting reset to its default."""
    cls = {c.__name__: c for c in _TRANSFORMS}[node["class"]]
    defaults = {f.name: f.default for f in dataclasses.fields(cls) if f.default is not dataclasses.MISSING}
    for value in node["fields"].values():
        if isinstance(value, dict) and "class" in value:
            yield value
    for name, value in node["fields"].items():
        if isinstance(value, dict) and "class" in value:
            for smaller in _reductions(value):
                yield {**node, "fields": {**node["fields"], name: smaller}}
        elif name in defaults and value != _encode(defaults[name]):
            yield {**node, "fields": {**node["fields"], name: _encode(defaults[name])}}


def shrink_chain(spec: dict, fails: Callable[[dict], bool]) -> dict:
    """A locally minimal spec that still ``fails``: greedy one-step reductions to a fixpoint (deterministic; a
    reduction the calculus refuses is skipped)."""
    current = spec
    while True:
        for node in _reductions(current["transform"]):
            candidate = {"transform": node}
            try:
                build(candidate)
            except (ValueError, NotImplementedError, TypeError):
                continue
            if fails(candidate):
                current = candidate
                break
        else:
            return current



# ----- the quadratic setting -------------------------------------------------------------------------------------

FIXED_MEMORY = 2           # base 1 / (1 - beta) of a fixed memory, in steps
SLOW_FRACTION = 8          # a slow memory's base 1 / (1 - beta) is the base run's steps over this
BASE_EPS = 1e-8            # far below the noise's root second moment (1 / sqrt(B))
ACTIVE_EPS = 1.0           # the base eps whose optimum is searched: the base point's root second moment
GRAPH = mlp(depth=0, zero_bias=False)   # one matrix W_out (out x in) and one vector b_out, both nonzero at init
SKEWED_LAW = "skewed"


@dataclass(frozen=True)
class Condition:
    batch: int
    steps: int

    @property
    def tokens(self) -> int:
        return self.batch * self.steps


PATHS = {"fixed_tokens": "batch", "fixed_batch": "steps", "fixed_steps": "batch"}     # path -> its log variable


def path(kind: str, base: Condition, factors=(1, 2, 4)) -> tuple[Condition, ...]:
    if kind == "fixed_tokens":
        return tuple(Condition(base.batch * f, base.steps // f) for f in factors)
    if kind == "fixed_batch":
        return tuple(Condition(base.batch, base.steps * f) for f in factors)
    if kind == "fixed_steps":
        return tuple(Condition(base.batch * f, base.steps) for f in factors)
    raise ValueError(f"unknown path {kind!r}")


def path_exponent(mono: Mono, kind: str) -> Fraction:
    """d log (rendered quantity) / d log (the path's variable)."""
    return {"fixed_tokens": mono.get("batch"), "fixed_batch": mono.get("tokens"),
            "fixed_steps": mono.get("batch") + mono.get("tokens")}[kind]


@dataclass(frozen=True)
class Quadratic:
    n: int = 8
    spectrum: float = 0.0       # p in h_i = h0 i^-p
    law: str = "gaussian"       # per-sample noise: "gaussian" or "skewed"
    ratio: float = 0.1          # base-point RMS mean gradient over one sample's noise RMS
    scaling: str = "force"      # "force", "offset" or "fixed" (module docstring)
    vector: bool = False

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

    def curvature(self, tokens_ratio: float) -> torch.Tensor:
        """H's diagonal at D / D_base = ``tokens_ratio``, shaped to broadcast over a stack of parameters."""
        h = self._h0() * self._profile() * (tokens_ratio ** -0.5 if self.scaling == "force" else 1.0)
        return h.reshape(-1, *[1] * (len(self.shape) - 1))

    def offset(self, tokens_ratio: float) -> torch.Tensor:
        return self._unit_offset() * (tokens_ratio ** -0.5 if self.scaling == "offset" else 1.0)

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
        mean = Mono() if self.scaling == "fixed" else Mono.of(tokens="-1/2")
        unit = base if base_relative else Condition(1, 1)
        def point(c):
            return {"batch": c.batch / unit.batch, "tokens": c.tokens / unit.tokens}

        ranges = tuple((axis, min(point(c)[axis] for c in conditions), max(point(c)[axis] for c in conditions))
                       for axis in ("batch", "tokens"))
        return TrainingScale(mean, axis_ranges=ranges, mean_noise_ratio=self.ratio / mean.value(point(base)),
                             innovations=Innovations.GAUSSIAN if self.law == "gaussian" else None)


def ratios(condition: Condition, base: Condition) -> dict[str, float]:
    return {"width": 1.0, "batch": condition.batch / base.batch, "tokens": condition.tokens / base.tokens}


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
           base_eps: float = BASE_EPS) -> Rendered:
    """The engine's group for the quadratic's parameter at ``condition``; ``mutant``: a planted extra exponent per
    rendered quantity ("lr", "eps", "one_minus_beta1", "one_minus_beta2")."""
    d = derive_for(GRAPH, chain)
    rules = parameterize(d, chain, training=training)
    name = "b_out" if quad.vector else "W_out"
    reason = next((v.reason for v in (rules[name].lr, rules[name].eps) if isinstance(v, Undetermined)), None)
    if reason is not None:
        rules = parameterize(d, chain)
    model = GraphModel(GRAPH, d, rules, Shape({"in": quad.n, "hidden": quad.n, "out": quad.n},
                                              ratios(condition, base), {}))
    groups = param_groups(model, 1.0, base_eps, optimizer=chain,
                          base_betas=base_betas or class_betas(chain, quad, base.steps))
    group = next({k: v for k, v in g.items() if k != "params"} for g in groups if g["name"] == f"{name}__0")
    for quantity, extra in (mutant or {}).items():
        group = _scaled(group, quantity, extra.value(ratios(condition, base)))
    return Rendered(group, rules[name], reason)


def _scaled(group: dict, quantity: str, factor: float) -> dict:
    if quantity in ("lr", "eps"):
        if quantity not in group:
            raise ValueError(f"group has no {quantity} to scale")
        return {**group, quantity: group[quantity] * factor}
    index = {"one_minus_beta1": 0, "one_minus_beta2": 1}[quantity]
    betas = list(group["betas"])
    betas[index] = 1 - (1 - betas[index]) * factor
    return {**group, "betas": tuple(betas)}


def _predicted(rendered: Rendered, quantity: str, kind: str,
               mutant: dict[str, Mono] | None) -> tuple[Fraction | None, str | None]:
    """The engine's exponent of ``quantity`` along the path (plus the mutant's), or why there is none."""
    value = getattr(rendered.rule, quantity)
    if rendered.undetermined is not None:
        return None, rendered.undetermined
    if not isinstance(value, Mono):
        return None, f"{quantity} rule {value} is not a monomial"
    return path_exponent(value + (mutant or {}).get(quantity, Mono()), kind), None


def engine_exponent(chain: Chain, quad: Quadratic, kind: str, base: Condition, quantity: str = "lr",
                    factors=(1, 2, 4), base_relative: bool = False) -> tuple[Fraction | None, str | None]:
    training = quad.training(path(kind, base, factors), base, base_relative)
    return _predicted(render(chain, quad, base, base, training), quantity, kind, None)


def _seed(*parts) -> int:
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
        groups.append({**group, "params": [p], **_layout(transform, quad, seeds)})
    optimizer = EngineOptimizer(groups) if groups else None
    generator = torch.Generator().manual_seed(_seed(seed, condition.batch, condition.steps))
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


def _layout(transform: Transform, quad: Quadratic, seeds: int) -> dict:
    """How the seed stack is viewed: an entrywise transform as one matrix of stacked rows (each entry its own
    history, `Transform.entrywise`), any other as one member per seed."""
    if transform.entrywise:
        return {"group_ndim": 0, "out_ndim": 1 if quad.vector else 2}
    if quad.vector:
        return {"member_shape": (seeds, 1)}
    return {"group_ndim": 1, "out_ndim": 1}


Measure = Callable[[np.ndarray], np.ndarray]    # log2 multipliers -> (grid, seeds) losses over the initial loss


def measured(rendered: Rendered, quad: Quadratic, condition: Condition, base: Condition, quantity: str, seeds: int,
             seed: int = 0, fixed: dict[str, float] | None = None) -> Measure:
    def measure(grid):
        return losses(rendered, quad, condition, base, quantity, grid, seeds, seed, fixed)

    return measure


# ----- optima and slopes -----------------------------------------------------------------------------------------

FINE = np.arange(-2.5, 2.51, 0.5)      # log2 grid around the predicted optimum
COARSE = np.arange(-16.0, 8.01, 1.0)   # log2 grid locating the base optimum
WINDOW = 2                             # parabola half-window (grid points)
BOOT = 200
RECENTRES = 2
SEEDS = 16                             # the calibrated operating point's seeds
EDGE = "optimum at the grid's edge"
LEVEL = 0.05            # per-comparison false-positive level (one-sided: the residual's excess over the band)
FAMILY = 0.05           # family-wise level of a sweep (Holm over its comparisons)
MAX_DEGENERATE = 0.05   # largest fraction of bootstrap draws without an interior vertex before a slope is unresolved
SD_INFLATION = 1.55     # `select_inflation(SGD, calibrated_band(SGD), 12)` (worst: spectrum 2); re-selected in tests


@dataclass(frozen=True)
class Optimum:
    log2_c: float               # the fitted optimum's log2 multiplier on the rendered value
    draws: np.ndarray           # its seed-bootstrap draws, nan where a draw has no interior vertex
    reason: str | None = None   # why it is not an interior optimum (then log2_c is the grid's argmin)


def _vertex(grid: np.ndarray, mean: np.ndarray) -> tuple[float, str | None]:
    finite = np.isfinite(mean) & (mean > 0)
    if not finite.any():
        return math.nan, "every grid point diverged"
    y = np.where(finite, np.log(np.where(finite, mean, 1.0)), np.inf)
    i = int(np.argmin(y))
    if i in (0, len(grid) - 1):
        return float(grid[i]), EDGE
    lo, hi = max(0, i - WINDOW), min(len(grid), i + WINDOW + 1)
    x, w = grid[lo:hi], y[lo:hi]
    keep = np.isfinite(w)
    if keep.sum() < 3:
        return float(grid[i]), "fewer than three finite points around the optimum"
    a, b, _ = np.polyfit(x[keep], w[keep], 2)
    if a <= 0:
        return float(grid[i]), "loss not convex around the optimum"
    vertex = -b / (2 * a)
    if not x[0] <= vertex <= x[-1]:
        return float(grid[i]), "parabola vertex outside its fit window"
    return float(vertex), None


def fit_optimum(grid: np.ndarray, values: np.ndarray, rng: np.random.Generator) -> Optimum:
    """The parabola optimum of the seed-mean losses, and its seed-bootstrap draws."""
    centre, reason = _vertex(grid, values.mean(1))
    seeds = values.shape[1]
    draws = []
    for _ in range(BOOT):
        vertex, why = _vertex(grid, values[:, rng.integers(0, seeds, seeds)].mean(1))
        draws.append(math.nan if why else vertex)
    return Optimum(centre, np.array(draws), reason)


def optimum(measure: Measure, centre: float, rng: np.random.Generator) -> Optimum:
    """The fine-grid optimum around ``centre``, re-centred where it sits at an edge."""
    for _ in range(RECENTRES + 1):
        grid = centre + FINE
        found = fit_optimum(grid, measure(grid), rng)
        if found.reason != EDGE:
            return found
        centre = found.log2_c
    return found


def base_centre(measure: Measure, quantity: str) -> float:
    """The coarse-grid argmin (where the fine grids start)."""
    grid = COARSE if quantity in ("lr", "eps") else COARSE[COARSE <= 0]
    mean = measure(grid).mean(1)
    finite = np.isfinite(mean)
    if not finite.any():
        raise ValueError("every coarse grid point diverged")
    return float(grid[np.argmin(np.where(finite, mean, np.inf))])


@dataclass(frozen=True)
class Slope:
    quantity: str
    path: str
    steps: int                      # the base run's
    predicted: Fraction | None      # the engine's exponent along the path (None: undetermined)
    reason: str | None              # the engine's Undetermined reason
    boundary: str | None            # why a condition's optimum is not interior (its slope is then not an exponent)
    residual: float                 # slope of log c* (measured exponent = predicted + residual; raw if undetermined)
    sd: float                       # bootstrap sd of the residual over its non-degenerate draws (raw)
    degenerate: float               # fraction of bootstrap draws in which some condition has no interior vertex
    optima: tuple[float, ...]       # log2 c* per condition

    @property
    def measured(self) -> float:
        return (float(self.predicted) if self.predicted is not None else 0.0) + self.residual

    @property
    def unresolved(self) -> bool:
        return self.degenerate > MAX_DEGENERATE

    def ci(self, level: float = LEVEL) -> tuple[float, float]:
        half = float(norm.ppf(1 - level / 2)) * self.sd * SD_INFLATION
        return self.residual - half, self.residual + half

    def p_value(self, tolerance: float) -> float:
        """Of |residual| <= tolerance: the normal tail of the excess (sd inflated by `SD_INFLATION`) plus every
        degenerate draw (counted as inside)."""
        tail = norm.cdf((tolerance - abs(self.residual)) / (self.sd * SD_INFLATION))
        return min(1.0, float(tail) + self.degenerate)

    def flagged(self, tolerance: float, level: float = LEVEL) -> bool:
        return (self.predicted is not None and self.boundary is None and not self.unresolved
                and self.p_value(tolerance) < level)

    def against(self, exponent: float) -> "Slope":
        """The same measurement read against another predicted exponent."""
        return dataclasses.replace(self, predicted=exponent, residual=self.measured - exponent)


def _slope(quantity: str, kind: str, base: Condition, conditions, optima: list[Optimum], predicted,
           reason) -> Slope:
    x = np.log2([getattr(c, PATHS[kind]) for c in conditions])
    draws = np.stack([o.draws for o in optima])
    whole = np.isfinite(draws).all(0)
    fits = np.polyfit(x, draws[:, whole], 1)[0] if whole.sum() > 1 else np.array([math.nan])
    boundary = next((f"{c}: {o.reason}" for c, o in zip(conditions, optima) if o.reason), None)
    points = [o.log2_c for o in optima]
    return Slope(quantity, kind, base.steps, predicted, reason, boundary, float(np.polyfit(x, points, 1)[0]),
                 float(np.std(fits, ddof=1)) if fits.size > 1 else math.nan, float(1 - whole.mean()), tuple(points))


def _rng(seed: int, condition: Condition) -> np.random.Generator:
    return np.random.default_rng(_seed(seed, "boot", condition.batch, condition.steps) % 2 ** 32)


def slope(chain: Chain, quad: Quadratic, kind: str, base: Condition, quantity: str = "lr", *, seeds: int = SEEDS,
          seed: int = 0, factors=(1, 2, 4), mutant: dict[str, Mono] | None = None,
          base_betas: tuple[float, float] | None = None) -> Slope:
    """The measured slope of ``quantity``'s optimal multiplier along path ``kind``. For a quantity other than lr,
    lr stays at the base condition's optimal multiplier; eps is searched from `ACTIVE_EPS`."""
    conditions = path(kind, base, factors)
    training = quad.training(conditions, base)
    eps = ACTIVE_EPS if quantity == "eps" else BASE_EPS
    rendered = [render(chain, quad, c, base, training, mutant, base_betas, eps) for c in conditions]

    def coarse(q, fixed):
        return measured(rendered[0], quad, base, base, q, max(8, seeds // 4), seed, fixed)

    fixed = None
    if quantity != "lr":
        lr = optimum(measured(rendered[0], quad, base, base, "lr", seeds, seed), base_centre(coarse("lr", None), "lr"),
                     _rng(seed, base))
        fixed = {"lr": 2.0 ** lr.log2_c}
    centre = base_centre(coarse(quantity, fixed), quantity)
    optima = [optimum(measured(r, quad, c, base, quantity, seeds, seed, fixed), centre, _rng(seed, c))
              for r, c in zip(rendered, conditions)]
    return _slope(quantity, kind, base, conditions, optima, *_predicted(rendered[0], quantity, kind, mutant))


# ----- the closed form (heavy-ball SGD on the quadratic) ----------------------------------------------------------

def _heavy_ball(rendered: Rendered, quad: Quadratic) -> None:
    """Raise unless the group's executed step is the closed form's: m <- beta m + g, W <- W - lr m."""
    lr, beta = rendered.group["lr"], rendered.group["betas"][0]
    generator = torch.Generator().manual_seed(1)
    expected = torch.randn((1, *quad.shape), generator=generator, dtype=torch.float64)
    p = expected.clone().requires_grad_(True)
    optimizer = EngineOptimizer([{**rendered.group, "params": [p], **_layout(rendered.group["transform"], quad, 1)}])
    m = torch.zeros_like(expected)
    for _ in range(3):
        p.grad = torch.randn(expected.shape, generator=generator, dtype=torch.float64)
        optimizer.step()
        m = beta * m + p.grad
        expected = expected - lr * m
    if not torch.allclose(p.detach(), expected, rtol=1e-10, atol=1e-12):
        raise ValueError(f"the closed form is heavy ball; {rendered.group['transform'].name}'s executed step is not")


def exact_loss(quad: Quadratic, condition: Condition, base: Condition, lr: float, beta: float) -> float:
    """E L_K / L_0 of heavy ball (m <- beta m + g, W <- W - lr m) by the exact second-moment recursion of the linear
    system (exact for any noise law of variance sigma^2 / B per entry)."""
    tokens_ratio = condition.tokens / base.tokens
    h = quad.curvature(tokens_ratio).flatten().numpy()
    offset2 = (quad.offset(tokens_ratio) ** 2).reshape(quad.n, -1).sum(1).numpy()
    columns = 1 if quad.vector else quad.n
    a = np.stack([np.stack([1 - lr * h, np.full_like(h, -lr * beta)], -1),
                  np.stack([h, np.full_like(h, beta)], -1)], -2)       # (n, 2, 2): one eigen-direction each
    noise = np.outer([-lr, 1.0], [-lr, 1.0]) / condition.batch
    mean, cov = np.tile([1.0, 0.0], (len(h), 1)), np.zeros((len(h), 2, 2))
    with np.errstate(over="ignore", invalid="ignore"):      # a diverging lr: its loss is inf
        for _ in range(condition.steps):
            mean, cov = np.einsum("nij,nj->ni", a, mean), a @ cov @ a.transpose(0, 2, 1) + noise
        total = float((h * (mean[:, 0] ** 2 * offset2 + columns * cov[:, 0, 0])).sum()) / 2
    return total / (float((h * offset2).sum()) / 2) if math.isfinite(total) else math.inf


def exact_measure(rendered: Rendered, quad: Quadratic, condition: Condition, base: Condition) -> Measure:
    """`measured`'s infinite-seed limit for heavy ball: the closed form at each grid point (one column)."""
    lr, beta = rendered.group["lr"], rendered.group["betas"][0]

    def measure(grid):
        return np.array([[exact_loss(quad, condition, base, lr * 2.0 ** m, beta)] for m in grid])

    return measure


def exact_optimum(quad: Quadratic, condition: Condition, base: Condition, rendered: Rendered) -> float:
    """log2 of the exact optimal lr multiplier on the rendered heavy-ball group."""
    lr, beta = rendered.group["lr"], rendered.group["betas"][0]

    def loss(m):
        return math.log(exact_loss(quad, condition, base, lr * 2.0 ** m, beta))

    grid = np.arange(-20.0, 10.01, 0.5)
    i = int(np.argmin([loss(m) for m in grid]))
    if i in (0, len(grid) - 1):
        raise ValueError("exact optimum outside the search range")
    return float(minimize_scalar(loss, bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                                 options={"xatol": 1e-6}).x)


@dataclass(frozen=True)
class Exact:
    """A heavy-ball chain's lr residual along a path, in closed form."""
    predicted: Fraction | None      # the engine's lr exponent (None: undetermined; residuals are then raw slopes)
    exact: float                    # slope of log2 c* at the exact optimum
    estimate: float                 # slope of the estimator's infinite-seed limit (same grids, parabola, re-centring)
    optima: tuple[float, ...]       # exact log2 c* per condition


def exact_residuals(chain: Chain, quad: Quadratic, kind: str, base: Condition, factors=(1, 2, 4),
                    mutant: dict[str, Mono] | None = None) -> Exact:
    conditions = path(kind, base, factors)
    training = quad.training(conditions, base)
    rendered = [render(chain, quad, c, base, training, mutant) for c in conditions]
    _heavy_ball(rendered[0], quad)
    measures = [exact_measure(r, quad, c, base) for r, c in zip(rendered, conditions)]
    centre = base_centre(measures[0], "lr")
    estimates = [optimum(m, centre, np.random.default_rng(0)) for m in measures]
    if any(o.reason for o in estimates):
        raise ValueError(f"the estimator's limit has no interior optimum: {[o.reason for o in estimates]}")
    optima = tuple(exact_optimum(quad, c, base, r) for r, c in zip(rendered, conditions))
    x = np.log2([getattr(c, PATHS[kind]) for c in conditions])

    def fit(y):
        return float(np.polyfit(x, y, 1)[0])

    return Exact(_predicted(rendered[0], "lr", kind, mutant)[0], fit(optima), fit([o.log2_c for o in estimates]),
                 optima)


# ----- the band, comparisons, calibration and the named cases -----------------------------------------------------

SCALE_UP = 4            # the larger base run's steps over the smaller's
FUZZ_STEPS = 32         # the smaller base run of `fuzz` (the band is calibrated here and at SCALE_UP x)
ONE_STEP_SEEDS = 4096   # one step's loss change is O(ratio^2): many cheap seeds
CALIBRATION = (*(Quadratic(ratio=r) for r in (0.05, 0.1, 0.2)), Quadratic(spectrum=2.0),
               Quadratic(law=SKEWED_LAW, ratio=0.2), Quadratic(vector=True), Quadratic(n=4, spectrum=0.5))
ONE_STEP_CALIBRATION = tuple(Quadratic(scaling="fixed", ratio=r) for r in (0.02, 0.05, 0.1))
HELD_OUT = (Quadratic(spectrum=1.0), Quadratic(law=SKEWED_LAW), Quadratic(vector=True, n=16),
            Quadratic(n=16, spectrum=0.5, ratio=0.05))
ONE_STEP_FACTORS = (1, 2, 4, 8)


@dataclass(frozen=True)
class Band:
    """Per base-run steps: the largest |residual| a correct exponent shows through the estimator."""
    by_steps: tuple[tuple[int, float], ...]

    def __call__(self, steps: int) -> float:
        found = dict(self.by_steps)
        if steps not in found:
            raise ValueError(f"the band is not calibrated at {steps} base steps")
        return found[steps]


def calibrated_band(chain: Chain, steps=(FUZZ_STEPS, SCALE_UP * FUZZ_STEPS)) -> Band:
    """Selected on `CALIBRATION` with the heavy-ball ``chain``: per base steps the largest |estimate - engine| over
    both paths (finite size plus grid bias). At one step (p11's setting, no engine-correct reference) only the grid
    bias: the largest |estimate - exact| on `ONE_STEP_CALIBRATION` along fixed_steps."""
    multi = [(k, max(abs(e.estimate) for q in CALIBRATION for kind in ("fixed_tokens", "fixed_batch")
                     for e in [exact_residuals(chain, q, kind, Condition(1, k))]))
             for k in steps]
    one = max(abs(e.estimate - e.exact) for q in ONE_STEP_CALIBRATION
              for e in [exact_residuals(chain, q, "fixed_steps", Condition(1, 1), ONE_STEP_FACTORS)])
    return Band((*multi, (1, one)))


@dataclass(frozen=True)
class Comparison:
    """One quantity's slope along one path at base runs of K0 and SCALE_UP x K0 steps; the larger decides."""
    small: Slope
    large: Slope
    band: Band
    level: float = LEVEL

    @property
    def p_value(self) -> float:
        return self.large.p_value(self.band(self.large.steps))

    @property
    def verdict(self) -> str:
        """"undetermined" (the engine's reason in ``large.reason``), "no interior optimum", "unresolved" (more than
        `MAX_DEGENERATE` degenerate draws), else "mismatch" when the larger run's residual leaves the band at
        ``level``, "consistent" otherwise."""
        if self.large.predicted is None:
            return "undetermined"
        if self.large.boundary:
            return "no interior optimum"
        if self.large.unresolved:
            return "unresolved"
        return "mismatch" if self.p_value < self.level else "consistent"

    @property
    def trend(self) -> str | None:
        """A mismatch's "growing" (inside the band at K0) or "persistent"; None when K0 has no resolved optimum."""
        if self.verdict != "mismatch" or self.small.boundary or self.small.unresolved:
            return None
        return "persistent" if self.small.flagged(self.band(self.small.steps), self.level) else "growing"


def compare(chain: Chain, quad: Quadratic, kind: str, steps: int, band: Band, quantity: str = "lr",
            level: float = LEVEL, **kwargs) -> Comparison:
    """`slope` at base runs of ``steps`` and SCALE_UP x ``steps`` (batch 1)."""
    return Comparison(*(slope(chain, quad, kind, Condition(1, k), quantity, **kwargs)
                        for k in (steps, SCALE_UP * steps)), band, level)


def holm(p_values: list[float], family: float = FAMILY) -> list[bool]:
    """Holm's step-down rejections at family-wise level ``family``."""
    rejected = [False] * len(p_values)
    for rank, i in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        if p_values[i] >= family / (len(p_values) - rank):
            break
        rejected[i] = True
    return rejected


def _runs(chain: Chain, quads, band: Band, repeats: int, steps: int, seeds: int, first_seed: int) -> list[tuple]:
    """``repeats`` comparisons per quadratic and path, each with the estimator's infinite-seed residual per steps."""
    runs = []
    for q in quads:
        for kind in ("fixed_tokens", "fixed_batch"):
            limits = {k: exact_residuals(chain, q, kind, Condition(1, k)).estimate for k in (steps, SCALE_UP * steps)}
            runs += [(q, kind, seed, compare(chain, q, kind, steps, band, seeds=seeds, seed=first_seed + seed), limits)
                     for seed in range(repeats)]
    return runs


def _errors(runs) -> list[float]:
    """|residual - infinite-seed residual| / bootstrap sd of every resolved interior slope."""
    return [abs(s.residual - limits[s.steps]) / s.sd for *_, c, limits in runs for s in (c.small, c.large)
            if s.boundary is None and not s.unresolved]


def select_inflation(chain: Chain, band: Band, repeats: int, steps: int = FUZZ_STEPS, seeds: int = SEEDS) -> float:
    """Selected on `CALIBRATION`: the smallest factor on the bootstrap sd (at least 1, rounded up to 0.05) at which
    `Slope.ci` covers the infinite-seed residual at 1 - `LEVEL` on every calibration quadratic."""
    worst = max(float(np.quantile(_errors(_runs(chain, (q,), band, repeats, steps, seeds, 3000)), 1 - LEVEL))
                for q in CALIBRATION)
    return max(1.0, math.ceil(worst / float(norm.ppf(1 - LEVEL / 2)) * 20) / 20)


def held_out_rates(chain: Chain, band: Band, repeats: int, steps: int = FUZZ_STEPS, seeds: int = SEEDS) -> dict:
    """On `HELD_OUT` with the heavy-ball ``chain`` (its exponents right up to the band): the false-positive rate of
    `Comparison.verdict` and the coverage of `Slope.ci` for the infinite-seed residual, with Clopper-Pearson
    intervals; unjudged comparisons counted by verdict."""
    runs = _runs(chain, HELD_OUT, band, repeats, steps, seeds, 1000)
    rows = [{"quad": repr(q), "path": kind, "seed": seed, "verdict": c.verdict, "p": c.p_value,
             "residual": c.large.residual, "ci": c.large.ci(), "limit": limits[c.large.steps]}
            for q, kind, seed, c, limits in runs]
    errors = _errors(runs)
    covered = sum(e <= float(norm.ppf(1 - LEVEL / 2)) * SD_INFLATION for e in errors)
    judged = [r for r in rows if r["verdict"] in ("mismatch", "consistent")]
    false = sum(r["verdict"] == "mismatch" for r in judged)
    return {"steps": steps, "seeds": seeds, "level": LEVEL, "inflation": SD_INFLATION, "band": band(steps * SCALE_UP),
            "rows": rows, "not_judged": dict(Counter(r["verdict"] for r in rows if r not in judged)),
            "false_positives": false, "judged": len(judged), "fpr_cp": clopper_pearson(false, len(judged)),
            "covered": covered, "slopes": len(errors), "coverage_cp": clopper_pearson(covered, len(errors))}


def power_curve(chain: Chain, band: Band, offsets=("1/20", "1/10", "1/5", "1/2"), repeats: int = 8,
                quad: Quadratic = Quadratic(), kind: str = "fixed_tokens", steps: int = FUZZ_STEPS) -> list[dict]:
    """The mismatch rate of a planted extra lr exponent along the path per offset, with Clopper-Pearson intervals."""
    rows = []
    for offset in offsets:
        mutant = {"lr": Mono.of(**{"tokens" if kind == "fixed_batch" else "batch": offset})}
        verdicts = [compare(chain, quad, kind, steps, band, mutant=mutant, seed=2000 + s).verdict
                    for s in range(repeats)]
        fired = verdicts.count("mismatch")
        rows.append({"offset": offset, "fired": fired, "n": repeats, "cp": clopper_pearson(fired, repeats),
                     "verdicts": dict(Counter(verdicts))})
    return rows


@dataclass(frozen=True)
class Case:
    """A pro-answer claim or an engine rule as a runnable measurement: the chain, the setting and the claim."""
    name: str
    chain: Chain
    quad: Quadratic
    kind: str
    steps: int
    claim: str                      # the pro answer's prediction, as text
    claimed: float | None           # its exponent along the path's variable
    factors: tuple[int, ...] = (1, 2, 4)
    seeds: int = SEEDS


def named_cases() -> tuple[Case, ...]:
    """The pro answers' optimizer claims (`git show origin/pro-answers:pro_answers/p9.txt`, p11.txt), the fixed and
    hybrid memory classes, and the TrainingScale input-reading gap (`Quadratic.training`)."""
    from tensor_engine.calculus import Elementwise, Orthogonal

    sgd, adam, lion, muon = (OPTIMIZERS[n] for n in ("sgd", "adam", "lion", "muon"))
    steps = SCALE_UP * FUZZ_STEPS
    one_step = Quadratic(scaling="fixed", ratio=0.05)
    return (
        Case("p9 sign after a slow EMA", Chain(Elementwise(damped=False, memory_class="slow")), Quadratic(),
             "fixed_batch", steps, "p9 Thm 14: lr ~ K^-1 at fixed B (K^-1/2 not tight)", -1.0),
        *(Case(f"p11 one step, {name} (d={d})", chain, one_step, "fixed_steps", 1,
               f"p11 Thm 5.1: one-step eta* ~ B^((d+1)/2) below the noise scale, d={d}", (d + 1) / 2,
               ONE_STEP_FACTORS, ONE_STEP_SEEDS)
          for name, chain, d in (("sgd", sgd, 1), ("adam", adam, 0), ("lion", lion, 0), ("muon", muon, 0))),
        *(Case(f"fixed-beta {name}", chain, Quadratic(), kind, steps, "no pro claim; the engine's rule", None)
          for name, chain in (("adam", Chain(Elementwise(memory_class="fixed"))), ("lion", lion),
                              ("muon (momentum 0.5)", Chain(Orthogonal(momentum=0.5))),
                              ("adam hybrid", Chain(Elementwise(memory_class="hybrid"))))
          for kind in ("fixed_tokens", "fixed_batch")),
        Case("input reading: fixed A, A / (sigma / sqrt D) from 4.5 to 9.1", sgd,
             Quadratic(scaling="fixed", ratio=0.4), "fixed_batch", steps,
             "no pro claim; the engine's two readings of mean_noise_ratio", None),
    )


def run_case(case: Case, band: Band) -> dict:
    """A case's measurement judged against the engine's exponent (under both input readings) and the claim."""
    base = Condition(1, case.steps)
    found = slope(case.chain, case.quad, case.kind, base, seeds=case.seeds, factors=case.factors)
    relative, relative_reason = engine_exponent(case.chain, case.quad, case.kind, base, factors=case.factors,
                                                base_relative=True)

    def judge(exponent):
        if exponent is None or found.boundary or found.unresolved:
            return None
        return "mismatch" if found.against(float(exponent)).flagged(band(case.steps)) else "consistent"

    lo, hi = found.ci()
    shift = found.measured - found.residual
    return {"case": case.name, "path": case.kind, "steps": case.steps, "seeds": case.seeds, "band": band(case.steps),
            "engine": None if found.predicted is None else str(found.predicted), "engine_reason": found.reason,
            "engine_base_relative": None if relative is None else str(relative),
            "engine_base_relative_reason": relative_reason, "boundary": found.boundary,
            "degenerate": found.degenerate, "claim": case.claim, "measured": found.measured,
            "ci": (lo + shift, hi + shift), "engine_verdict": judge(found.predicted),
            "engine_base_relative_verdict": judge(relative), "claim_verdict": judge(case.claimed)}


def stacked_matches_members(chain: Chain, quad: Quadratic, steps: int = 4, seeds: int = 3) -> bool:
    """For an entrywise transform: whether ``steps`` steps of the seeds run as one stacked matrix (`_layout`) equal
    them run as separate members, the check that its `entrywise` declaration holds for the executed step."""
    base = Condition(1, 64)
    rendered = render(chain, quad, base, base, quad.training((base,), base))
    start = quad.offset(1.0)
    generator = torch.Generator().manual_seed(0)
    noise = [quad.noise(generator, seeds, 1) for _ in range(steps)]
    results = []
    for layout in ({"group_ndim": 0, "out_ndim": 1 if quad.vector else 2},
                   {"member_shape": (seeds, 1)} if quad.vector else {"group_ndim": 1, "out_ndim": 1}):
        p = start.expand(seeds, *quad.shape).clone().requires_grad_(True)
        optimizer = EngineOptimizer([{**rendered.group, "params": [p], **layout}])
        for xi in noise:
            p.grad = quad.curvature(1.0) * p.detach() + xi
            optimizer.step()
        results.append(p.detach())
    return torch.allclose(*results, rtol=1e-10, atol=1e-12)


def fuzz(seed: int, attempts: int, band: Band, *, steps: int = FUZZ_STEPS, seeds: int = SEEDS,
         kinds=("fixed_tokens", "fixed_batch"), family: float = FAMILY) -> dict:
    """A seeded sweep: each executable chain compared along ``kinds``, Holm at ``family`` over the judged
    comparisons, each mismatch shrunk (at the Bonferroni level). Refusals are counted by reason, run-time failures kept
    with their chain."""
    found = sweep(seed, attempts)
    refused, rows, crashed = Counter(found.rejections), [], []
    quad = Quadratic()
    for chain in found.chains:
        spec = describe(chain)
        transform = chain.vectors if quad.vector else chain.transform
        if not transform.executable:
            refused[f"not executable: {transform.name}"] += 1
            continue
        for kind in kinds:
            try:
                result = compare(chain, quad, kind, steps, band, seeds=seeds)
            except (ValueError, NotImplementedError) as error:
                refused[_reason(error)] += 1
                break
            except RuntimeError as error:       # the shipped step failed: a finding, kept with its chain
                crashed.append({"spec": spec, "path": kind, "error": _reason(error)})
                break
            rows.append({"spec": spec, "name": transform.name, "path": kind, "verdict": result.verdict,
                         "p": result.p_value if result.verdict in ("mismatch", "consistent") else None,
                         "trend": result.trend,
                         "predicted": None if result.large.predicted is None else str(result.large.predicted),
                         "residual": result.large.residual, "ci": result.large.ci(),
                         "small_residual": result.small.residual, "degenerate": result.large.degenerate,
                         "reason": result.large.reason, "boundary": result.large.boundary})
    judged = [r for r in rows if r["verdict"] in ("mismatch", "consistent")]
    for row, rejected in zip(judged, holm([r["p"] for r in judged], family)):
        row["family_verdict"] = "mismatch" if rejected else "consistent"
        if rejected:
            def fails(s, kind=row["path"]):
                return compare(build(s), quad, kind, steps, band, seeds=seeds,
                               level=family / len(judged)).verdict == "mismatch"

            row["minimal"] = shrink_chain(row["spec"], fails)
    return {"attempts": attempts, "rows": rows, "refused": dict(refused), "crashed": crashed,
            "chains": len(found.chains), "family": family, "judged": len(judged)}


def _band() -> Band:
    return calibrated_band(OPTIMIZERS["sgd"])


def _write(out: Path, name: str, data) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, indent=1, default=str))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fuzz", "cases", "power", "calibrate", "held-out"):
        command = sub.add_parser(name)
        command.add_argument("--out", type=Path, default=Path("results/fuzz/optim"))
        if name == "fuzz":
            command.add_argument("--seed", type=int, required=True)
            command.add_argument("--attempts", type=int, required=True)
        if name in ("calibrate", "held-out"):
            command.add_argument("--repeats", type=int, default=12 if name == "calibrate" else 3)
    args = parser.parse_args(argv)
    sgd, band = OPTIMIZERS["sgd"], _band()
    if args.command == "fuzz":
        _write(args.out, f"fuzz_{args.seed}", fuzz(args.seed, args.attempts, band))
    elif args.command == "cases":
        _write(args.out, "cases", [run_case(c, band) for c in named_cases()])
    elif args.command == "power":
        _write(args.out, "power", power_curve(sgd, band))
    elif args.command == "calibrate":
        _write(args.out, "calibrate", {"band": band.by_steps, "inflation": select_inflation(sgd, band, args.repeats)})
    else:
        _write(args.out, "held_out", held_out_rates(sgd, band, args.repeats))


if __name__ == "__main__":
    main()

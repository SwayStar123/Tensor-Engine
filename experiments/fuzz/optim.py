"""The optimizer fuzzer: random optimizer-calculus chains run by the shipped `EngineOptimizer` on frozen noisy
quadratics, their measured optimal lr / eps / 1 - beta scaling along batch B and steps K (tokens D = B K) checked
against the exponents `sde.schedule` derives through `parameterize`.

Setting. One parameter W (an n x n matrix, or an n-vector), loss L(W) = 1/2 tr((W - W*)^T H (W - W*)) with H diagonal,
eigenvalues h_i = h0 i^-p (p = 0: isotropic), per-sample gradient noise iid per entry (Gaussian, or a centred Exp(1),
skewness 2), sigma = 1, a step's gradient the mean of B samples. The offset W0 - W* is one fixed unit-RMS draw. How
the quadratic moves with D (`Quadratic.scaling`) sets the TrainingScale it realises (`Quadratic.training`):
  * "force": H ~ D^-1/2 at an O(1) offset. At the O(1) states a matched trajectory visits the mean gradient A scales as
    D^-1/2 with sigma fixed: `TrainingScale.weak_force`'s convention, whose iso-horizon premise (an O(1) parameter
    displacement over the run) this realises;
  * "offset": the offset ~ D^-1/2 at a fixed H. A ~ D^-1/2 and sigma fixed again, so it is the same TrainingScale,
    but the parameter only moves O(D^-1/2): the premise the TrainingScale does not state;
  * "fixed": nothing moves (A, sigma fixed), the frozen one-step setting of the noise-scale claims.
A/sigma at the base point is `Quadratic.ratio` (the base batch is 1, so one sample's noise is the step's), and the
axis ranges are the grid's, so the engine checks the dominance over every condition measured.

Measurement. The engine renders the group (lr, eps, betas: `torch_model.param_groups` on a one-layer graph, so the
executed transform is the descriptor's). A hyperparameter's multiplier c on its rendered value is swept on a log grid,
the seed-averaged loss after K steps fitted by a parabola in log c around the grid's argmin, with a seed-bootstrap
draw set. If the engine's exponent is right, c* is the same at every condition, so the measured exponent is the
engine's plus the slope of log c* (`Slope.residual`). An Undetermined lr or eps is rendered without batch/duration
factors and its raw slope recorded beside the engine's reason. Seeds share their noise across grid points.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np
import torch

import tensor_engine.dual  # noqa: F401  (registers its transform classes)
import tensor_engine.filter_transforms  # noqa: F401
import tensor_engine.relative  # noqa: F401
import tensor_engine.update_norms  # noqa: F401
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

    def training(self, conditions, base: Condition) -> TrainingScale:
        """The TrainingScale this quadratic realises over ``conditions`` (module docstring)."""
        batches = [c.batch / base.batch for c in conditions]
        tokens = [c.tokens / base.tokens for c in conditions]
        mean = Mono() if self.scaling == "fixed" else Mono.of(tokens="-1/2")
        return TrainingScale(mean, axis_ranges=(("batch", min(batches), max(batches)),
                                                ("tokens", min(tokens), max(tokens))),
                             mean_noise_ratio=self.ratio,
                             innovations=Innovations.GAUSSIAN if self.law == "gaussian" else None)


def ratios(condition: Condition, base: Condition) -> dict[str, float]:
    return {"width": 1.0, "batch": condition.batch / base.batch, "tokens": condition.tokens / base.tokens}


@dataclass(frozen=True)
class Rendered:
    group: dict                 # the engine's param group (its own parameter dropped)
    rule: object                # the `Rule` it was rendered from
    undetermined: str | None    # why the batch/duration factors were not applied (the engine's Undetermined)


def class_betas(chain: Chain, quad: Quadratic, steps: int) -> tuple[float, float]:
    """Base betas inside the parameter's declared memory class at a base run of ``steps``: a fixed memory of
    `FIXED_MEMORY` steps (well inside the run), a slow one of steps / `SLOW_FRACTION` (beta 0 below one step), both moments alike (Lion's
    sign argument is then its EMA); hybrid: a fixed first and a slow second moment. A base constant, not a rule."""
    memory = (chain.vectors if quad.vector else chain.transform).memory_class
    fixed, slow = 1 - 1 / FIXED_MEMORY, max(0.0, 1 - SLOW_FRACTION / steps)
    return {MemoryClass.FIXED: (fixed, fixed), MemoryClass.SLOW: (slow, slow), MemoryClass.HYBRID: (fixed, slow)}[memory]


def render(chain: Chain, quad: Quadratic, condition: Condition, base: Condition, training: TrainingScale,
           mutant: dict[str, Mono] | None = None, base_betas: tuple[float, float] | None = None,
           base_eps: float = BASE_EPS) -> Rendered:
    """The engine's group for the quadratic's parameter at ``condition`` (base betas: `class_betas`); ``mutant``: a
    planted extra exponent per rendered quantity ("lr", "eps", "one_minus_beta1", "one_minus_beta2")."""
    if base.batch != 1:
        raise ValueError("the base batch must be 1: TrainingScale's A/sigma is then the step's")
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


# ----- optima and slopes -----------------------------------------------------------------------------------------

FINE = np.arange(-2.5, 2.51, 0.5)      # log2 grid around the predicted optimum
COARSE = np.arange(-16.0, 8.01, 1.0)   # log2 grid locating the base optimum
WINDOW = 2                             # parabola half-window (grid points)
BOOT = 200
RECENTRES = 2


@dataclass(frozen=True)
class Optimum:
    log2_c: float               # the fitted optimum's log2 multiplier on the rendered value
    draws: np.ndarray           # its seed-bootstrap draws
    reason: str | None = None   # why it is not an interior optimum (then log2_c is the grid's argmin)


def _vertex(grid: np.ndarray, mean: np.ndarray) -> tuple[float, str | None]:
    finite = np.isfinite(mean) & (mean > 0)
    if not finite.any():
        return math.nan, "every grid point diverged"
    y = np.where(finite, np.log(np.where(finite, mean, 1.0)), np.inf)
    i = int(np.argmin(y))
    if i in (0, len(grid) - 1):
        return float(grid[i]), "optimum at the grid's edge"
    lo, hi = max(0, i - WINDOW), min(len(grid), i + WINDOW + 1)
    x, w = grid[lo:hi], y[lo:hi]
    keep = np.isfinite(w)
    if keep.sum() < 3:
        return float(grid[i]), "fewer than three finite points around the optimum"
    a, b, _ = np.polyfit(x[keep], w[keep], 2)
    if a <= 0:
        return float(grid[i]), "loss not convex around the optimum"
    return float(np.clip(-b / (2 * a), x[0], x[-1])), None


def fit_optimum(grid: np.ndarray, values: np.ndarray, rng: np.random.Generator) -> Optimum:
    """The parabola optimum of the seed-mean losses, and its seed-bootstrap draws."""
    centre, reason = _vertex(grid, values.mean(1))
    seeds = values.shape[1]
    draws = np.array([_vertex(grid, values[:, rng.integers(0, seeds, seeds)].mean(1))[0] for _ in range(BOOT)])
    return Optimum(centre, draws, reason)


def optimum(rendered: Rendered, quad: Quadratic, condition: Condition, base: Condition, quantity: str,
            centre: float, seeds: int, seed: int = 0, fixed: dict[str, float] | None = None) -> Optimum:
    """The fine-grid optimum around ``centre``, re-centred where it sits at an edge."""
    rng = np.random.default_rng(_seed(seed, "boot", condition.batch, condition.steps) % 2 ** 32)
    for _ in range(RECENTRES + 1):
        grid = centre + FINE
        found = fit_optimum(grid, losses(rendered, quad, condition, base, quantity, grid, seeds, seed, fixed), rng)
        if found.reason != "optimum at the grid's edge":
            return found
        centre = found.log2_c
    return found


def base_centre(rendered: Rendered, quad: Quadratic, base: Condition, quantity: str, seeds: int, seed: int = 0,
                fixed: dict[str, float] | None = None) -> float:
    """The coarse-grid argmin at the base condition (where the fine grids start)."""
    grid = COARSE if quantity in ("lr", "eps") else COARSE[COARSE <= 0]
    mean = losses(rendered, quad, base, base, quantity, grid, seeds, seed, fixed).mean(1)
    finite = np.isfinite(mean)
    if not finite.any():
        raise ValueError("every coarse grid point diverged")
    return float(grid[np.argmin(np.where(finite, mean, np.inf))])


@dataclass(frozen=True)
class Slope:
    quantity: str
    path: str
    predicted: Fraction | None      # the engine's exponent along the path (None: undetermined)
    reason: str | None              # the engine's Undetermined reason
    boundary: str | None            # why a condition's optimum is not interior (its slope is then not an exponent)
    residual: float                 # slope of log c* (measured exponent = predicted + residual; raw if undetermined)
    ci: tuple[float, float]
    curvature: float                # last minus first segment's slope (0 for a clean power)
    curvature_ci: tuple[float, float]
    optima: tuple[float, ...]       # log2 c* per condition

    @property
    def measured(self) -> float:
        return (float(self.predicted) if self.predicted is not None else 0.0) + self.residual

    def flagged(self, tolerance: float) -> bool:
        """The whole bootstrap interval of the residual is outside [-tolerance, tolerance] (interior optima only)."""
        return (self.predicted is not None and self.boundary is None
                and (self.ci[0] > tolerance or self.ci[1] < -tolerance))


def _ci(x: np.ndarray) -> tuple[float, float]:
    finite = x[np.isfinite(x)]
    return (float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))) if finite.size else (math.nan,) * 2


def slope(chain: Chain, quad: Quadratic, kind: str, base: Condition, quantity: str = "lr", *, seeds: int = 64,
          seed: int = 0, factors=(1, 2, 4), mutant: dict[str, Mono] | None = None,
          base_betas: tuple[float, float] | None = None) -> Slope:
    """The measured slope of ``quantity``'s optimal multiplier along path ``kind``. For a quantity other than lr,
    lr stays at the base condition's optimal multiplier; eps is searched from `ACTIVE_EPS`."""
    conditions = path(kind, base, factors)
    training = quad.training(conditions, base)
    eps = ACTIVE_EPS if quantity == "eps" else BASE_EPS
    rendered = [render(chain, quad, c, base, training, mutant, base_betas, eps) for c in conditions]
    fixed = None
    if quantity != "lr":
        lr = base_centre(rendered[0], quad, base, "lr", max(8, seeds // 4), seed)
        fixed = {"lr": 2.0 ** optimum(rendered[0], quad, base, base, "lr", lr, seeds, seed).log2_c}
    centre = base_centre(rendered[0], quad, base, quantity, max(8, seeds // 4), seed, fixed)
    optima = [optimum(r, quad, c, base, quantity, centre, seeds, seed, fixed) for r, c in zip(rendered, conditions)]
    rule_value = getattr(rendered[0].rule, quantity)
    undetermined = rendered[0].undetermined
    predicted = None
    if undetermined is None and isinstance(rule_value, Mono):
        predicted = path_exponent(rule_value + (mutant or {}).get(quantity, Mono()), kind)
    elif undetermined is None:
        undetermined = f"{quantity} rule {rule_value} is not a monomial"
    x = np.log2([getattr(c, PATHS[kind]) for c in conditions])
    points = np.array([o.log2_c for o in optima])
    draws = np.stack([o.draws for o in optima])
    fit = lambda y: np.polyfit(x, y, 1)[0]
    bend = lambda y: (y[-1] - y[-2]) / (x[-1] - x[-2]) - (y[1] - y[0]) / (x[1] - x[0])
    residual_draws = np.array([fit(draws[:, i]) for i in range(BOOT)])
    bend_draws = np.array([bend(draws[:, i]) for i in range(BOOT)])
    boundary = next((f"{c}: {o.reason}" for c, o in zip(conditions, optima) if o.reason), None)
    return Slope(quantity, kind, predicted, undetermined, boundary, float(fit(points)), _ci(residual_draws),
                 float(bend(points)), _ci(bend_draws), tuple(points))


# ----- the closed form (heavy-ball SGD on the quadratic) ----------------------------------------------------------

def exact_loss(quad: Quadratic, condition: Condition, base: Condition, lr: float, beta: float) -> float:
    """E L_K / L_0 for `Identity`'s executed step (m <- beta m + g, W <- W - lr m) by the exact second-moment
    recursion of the linear system (exact for any noise law of the stated variance, sigma^2 / B per entry)."""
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


def exact_optimum(quad: Quadratic, condition: Condition, base: Condition, rendered: Rendered) -> float:
    """log2 of the exact optimal lr multiplier on the rendered heavy-ball group."""
    from scipy.optimize import minimize_scalar

    lr, beta = rendered.group["lr"], rendered.group["betas"][0]
    loss = lambda m: math.log(exact_loss(quad, condition, base, lr * 2.0 ** m, beta))
    grid = np.arange(-20.0, 10.01, 0.5)
    values = np.array([loss(m) for m in grid])
    i = int(np.argmin(values))
    if i in (0, len(grid) - 1):
        raise ValueError("exact optimum outside the search range")
    return float(minimize_scalar(loss, bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                                 options={"xatol": 1e-6}).x)


def exact_residual(quad: Quadratic, kind: str, base: Condition, factors=(1, 2, 4),
                   mutant: dict[str, Mono] | None = None) -> tuple[float, tuple[float, ...]]:
    """The exact slope of log2 c* for heavy-ball SGD along the path (its finite-grid departure from the engine's
    exponent), and the exact log2 c* per condition."""
    chain = Chain(next(t for t in executed_transforms() if t.name == "sgd"))
    conditions = path(kind, base, factors)
    training = quad.training(conditions, base)
    optima = tuple(exact_optimum(quad, c, base, render(chain, quad, c, base, training, mutant)) for c in conditions)
    x = np.log2([getattr(c, PATHS[kind]) for c in conditions])
    return float(np.polyfit(x, optima, 1)[0]), optima


# ----- comparisons, calibration and the named cases ---------------------------------------------------------------

SCALE_UP = 4        # the larger base run's steps over the smaller's
SHRINK = 0.5        # a residual shrinking at least like K^-1/2 over SCALE_UP x the steps is finite-size


@dataclass(frozen=True)
class Comparison:
    """One quantity's slope along one path at a base run of K0 and SCALE_UP x K0 steps."""
    small: Slope
    large: Slope
    tolerance: float

    @property
    def verdict(self) -> str:
        """"undetermined" (the engine's reason in ``large.reason``); "no interior optimum" (``boundary``);
        "consistent": the larger run's residual interval meets the band; "mismatch": both runs' intervals miss it and
        the residual does not shrink; else "shrinking"."""
        if self.large.predicted is None:
            return "undetermined"
        if self.small.boundary or self.large.boundary:
            return "no interior optimum"
        if not self.large.flagged(self.tolerance):
            return "consistent"
        persists = abs(self.large.residual) > SHRINK * abs(self.small.residual)
        return "mismatch" if self.small.flagged(self.tolerance) and persists else "shrinking"


def compare(chain: Chain, quad: Quadratic, kind: str, steps: int, tolerance: float, quantity: str = "lr",
            **kwargs) -> Comparison:
    """`slope` at base runs of ``steps`` and SCALE_UP x ``steps`` (batch 1), gated at ``tolerance``."""
    return Comparison(*(slope(chain, quad, kind, Condition(1, k), quantity, **kwargs)
                        for k in (steps, SCALE_UP * steps)), tolerance)


ONE_STEP_SEEDS = 4096     # one step's loss change is O(ratio^2): many cheap seeds
CALIBRATION = tuple(Quadratic(ratio=r) for r in (0.05, 0.1, 0.2))
HELD_OUT = (Quadratic(spectrum=1.0), Quadratic(law=SKEWED_LAW), Quadratic(vector=True, n=16),
            Quadratic(n=16, spectrum=0.5, ratio=0.05))


def finite_grid_tolerance(quads=CALIBRATION, steps=(64, 256), kinds=("fixed_tokens", "fixed_batch")) -> float:
    """The largest exact departure of heavy-ball SGD's c* slope from the engine's exponent (0) over calibration
    quadratics: the finite-grid bias a correct exponent shows on this grid."""
    return max(abs(exact_residual(q, kind, Condition(1, k))[0]) for q in quads for k in steps for kind in kinds)


@dataclass(frozen=True)
class Case:
    """A pro-answer claim or a precondition probe: the chain, the setting, and what each source predicts."""
    name: str
    chain: Chain
    quad: Quadratic
    kind: str
    steps: int
    claim: str                      # the pro answer's (or closed form's) prediction, as text
    claimed: float | None           # its exponent along the path's variable
    factors: tuple[int, ...] = (1, 2, 4)
    seeds: int = 64


def named_cases() -> tuple[Case, ...]:
    """The pro answers' optimizer claims (`git show origin/pro-answers:pro_answers/p9.txt`, p11.txt) and the
    fixed-memory classes, as runnable cases."""
    from tensor_engine import ADAM, LION, MUON, SGD
    from tensor_engine.calculus import Elementwise, Orthogonal

    sign_slow = Chain(Elementwise(damped=False, memory_class="slow"))
    one_step = Quadratic(scaling="fixed", ratio=0.05)
    return (
        Case("p9 sign after a slow EMA", sign_slow, Quadratic(), "fixed_batch", 64,
             "p9 Thm 14: lr ~ K^-1 at fixed B (K^-1/2 not tight)", -1.0),
        *(Case(f"p11 one step, {name} (d={d})", chain, one_step, "fixed_steps", 1,
               f"p11 Thm 5.1: one-step eta* ~ B^((d+1)/2) below the noise scale, d={d}", (d + 1) / 2, (1, 2, 4, 8),
               ONE_STEP_SEEDS)
          for name, chain, d in (("sgd", SGD, 1), ("adam", ADAM, 0), ("lion", LION, 0), ("muon", MUON, 0))),
        *(Case(f"fixed-beta {name}", chain, Quadratic(), kind, 64, "no pro claim; the engine's rule", None)
          for name, chain in (("adam", Chain(Elementwise(memory_class="fixed"))), ("lion", LION),
                              ("muon (momentum 0.5)", Chain(Orthogonal(momentum=0.5))),
                              ("adam hybrid", Chain(Elementwise(memory_class="hybrid"))))
          for kind in ("fixed_tokens", "fixed_batch")),
    )


def run_case(case: Case, tolerance: float) -> dict:
    """A case's engine prediction, claim and measurement, each prediction judged like `Slope.flagged`."""
    found = slope(case.chain, case.quad, case.kind, Condition(1, case.steps), seeds=case.seeds, factors=case.factors)
    lo, hi = (found.ci[0] + (float(found.predicted) if found.predicted is not None else 0.0),
              found.ci[1] + (float(found.predicted) if found.predicted is not None else 0.0))

    def judge(exponent):
        if exponent is None or found.boundary:
            return None
        return "consistent" if lo - tolerance <= exponent <= hi + tolerance else "mismatch"

    return {"case": case.name, "path": case.kind, "engine": None if found.predicted is None else str(found.predicted),
            "engine_reason": found.reason, "boundary": found.boundary, "claim": case.claim, "measured": found.measured,
            "ci": (lo, hi),
            "bend": found.curvature, "bend_ci": found.curvature_ci,
            "engine_verdict": judge(None if found.predicted is None else float(found.predicted)),
            "claim_verdict": judge(case.claimed)}


def precondition_probe(scaling: str, kind: str, steps: int = 64) -> tuple[Fraction, float]:
    """(engine exponent, exact heavy-ball SGD exponent) of the optimal lr along a path on a quadratic of the same
    TrainingScale as "force" but another ``scaling``: whether the TrainingScale fixes the exponent."""
    from tensor_engine import SGD

    quad, base = Quadratic(scaling=scaling, ratio=0.1), Condition(1, steps)
    residual, _ = exact_residual(quad, kind, base)
    conditions = path(kind, base)
    predicted = path_exponent(render(SGD, quad, base, base, quad.training(conditions, base)).rule.lr, kind)
    return predicted, float(predicted) + residual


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


def fuzz(seed: int, attempts: int, tolerance: float, *, steps: int = 32, seeds: int = 16,
         kinds=("fixed_tokens", "fixed_batch")) -> dict:
    """A seeded sweep: each accepted executable chain compared along ``kinds`` on the default quadratic; each
    mismatch shrunk to a minimal chain. Refusals at construction, scheduling or execution are counted by reason; a
    shipped step that fails at run time is kept with its chain."""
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
                result = compare(chain, quad, kind, steps, tolerance, seeds=seeds)
            except (ValueError, NotImplementedError) as error:
                refused[_reason(error)] += 1
                break
            except RuntimeError as error:       # the shipped step failed: a finding, kept with its chain
                crashed.append({"spec": spec, "path": kind, "error": _reason(error)})
                break
            row = {"spec": spec, "name": transform.name, "path": kind, "verdict": result.verdict,
                   "predicted": None if result.large.predicted is None else str(result.large.predicted),
                   "residual": result.large.residual, "ci": result.large.ci, "small_residual": result.small.residual,
                   "reason": result.large.reason, "boundary": result.large.boundary or result.small.boundary,
                   "bend": result.large.curvature}
            if result.verdict == "mismatch":
                fails = lambda s, kind=kind: compare(build(s), quad, kind, steps, tolerance,
                                                     seeds=seeds).verdict == "mismatch"
                row["minimal"] = shrink_chain(spec, fails)
            rows.append(row)
    return {"rows": rows, "refused": dict(refused), "crashed": crashed, "chains": len(found.chains)}

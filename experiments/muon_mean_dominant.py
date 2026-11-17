"""Fixed-memory Muon's mean-dominated batch / duration schedule, executed by the shipped `EngineOptimizer`.

At a dominant filtered mean `sde.schedule` derives lr ~ B/D over D/B steps and reads it through the run with
`run_dominance` (passed: the surrogate's arrival exponent stays within the slope tolerance of 1; failed: the
crossover). Quadratic: frozen, isotropic, with a flat offset (every singular value equal, so every direction carries
the same force; g = h (W - W*) + sigma xi, h ~ D^-1/2).

The rule certifies the arrival cusp's exponent: `arrival` locates the executed cusp (where the run just reaches
W*) at the base and at D/B x16, and its shift reads the arrival lr's exponent (`location_error`); past it a
long run's loss sits on a flat basin set by the overshoot, whose argmin is not the cusp. Below the optimum the
run ends on its straight approach and the rule also keeps the mean log final normalised loss; at and above it the loss
is set after arrival at W* by an overshoot fixed in steps, which no power keeps. That loss statistic: mean-dominated
losses are nearly deterministic (seed sd ~1e-5), so #249's z resolves O(sigma^2 / A^2) corrections far below any
exponent; it reads the shift of the mean against the base point as an lr exponent error, z = (|shift| - margin) / se
with margin the shift an exponent error of half `RESOLUTION` makes over the point's B/D (|S| |log2 (B/D)| `RESOLUTION`
/ 2, S = d mean log loss / d log2 lr measured at the base on common seeds). Its null: the shift's z between base runs
on independent seed streams (`null_z`). The log spread is reported (`spread_z`), not tested: it is a second-order
quantity there. Arms: the rule, lr ~ sqrt(B/D) (the noise-dominant rule), constant lr and the rule times
(B/D)^(+-0.1).

Setups (`SETUPS`): "failing", the O10b measurement's 0.5 per step at the base doubled until the engine reads every
corner mean-dominant at init (`failing_ratio`), where the condition reports the crossover, and "passing", that ratio
doubled until the condition passes on both paths (`passing_ratio`); 32x32 and 32x96, momentum 0.95 (the MUON
preset), the base lr one octave under the surrogate's optimum.

Run: python -m experiments.muon_mean_dominant [--seed-sets N] [--setup NAME]
"""
from __future__ import annotations

import argparse
import functools
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.fuzz.quadratic import GRAPH, Condition, Quadratic, class_betas, layout, losses, ratios, render
from experiments.muon_batch_duration import z_scores
from tensor_engine import Mono, derive_for
from tensor_engine.calculus import Chain, Optimizer, Orthogonal
from tensor_engine.linear_lag import optimum
from tensor_engine.response_correction import declared_filter
from tensor_engine.run_dominance import rule_condition
from tensor_engine.sde import Exposure, TrainingScale
from tensor_engine.torch_optim import EngineOptimizer

MOMENTUM = 0.95                             # the MUON preset's
SEEDS = 32                                  # stacked seeds per run
THRESHOLD = 4.0                             # z above which a point breaks invariance (as `muon_batch_duration`)
NULL_PAIRS = 16
RESOLUTION = Fraction(1, 10)                # the exponent error on B/D the statistic must resolve
STEP = 0.25                                 # log2 lr offset of the sensitivity's central difference
APPROACH = np.arange(-8, 0) / 8             # log2 lr offsets under the surrogate's optimum (`arrival`)
APPROACH_SEEDS = 8
STRAIGHT = 0.9                              # the fraction of the way to W* up to which `arrival` fits the approach
FIT_RESIDUAL = 0.05                         # adopted: the approach model's largest residual over its largest value
NULL_LOCATIONS = 8                          # base-vs-base pairs of `arrival` on independent seed streams
AGREEMENT = 0.01                            # adopted: |executed - surrogate| location error (the readout's constants)
BASE = Condition(16, 64)
PATHS = {"fixed_batch": (Condition(16, 256), Condition(16, 1024)),
         "fixed_tokens": (Condition(4, 256), Condition(1, 1024))}
POINTS = tuple(c for path in PATHS.values() for c in path)


@functools.cache
def flat_offset(rows: int, cols: int) -> torch.Tensor:
    """A unit-RMS offset with every singular value equal (Haar singular vectors, seed 0)."""
    g = torch.Generator().manual_seed(0)
    left = torch.linalg.qr(torch.randn(rows, rows, generator=g, dtype=torch.float64))[0]
    right = torch.linalg.qr(torch.randn(cols, cols, generator=g, dtype=torch.float64))[0]
    rank = min(rows, cols)
    u = left[:, :rank] @ right[:, :rank].T
    return u / u.square().mean().sqrt()


@dataclass(frozen=True)
class FlatQuadratic(Quadratic):
    cols: int = 32

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.n, self.cols)

    def _unit_offset(self) -> torch.Tensor:
        return flat_offset(self.n, self.cols)


CHAIN = Chain(Orthogonal(momentum=MOMENTUM))
FILTER = CHAIN.transform.momentum_filter(None)
BETAS = class_betas(CHAIN, FlatQuadratic(), BASE.steps)     # the rules' and groups' base betas


@dataclass(frozen=True)
class Setup:
    quad: FlatQuadratic
    optimizer: Optimizer = CHAIN    # the parameter's update (`experiments.sphere_mean_dominant`: CHAIN on the sphere)

    def training(self, path: str) -> TrainingScale:
        """Over one path's box: the condition's ranges and the rendering's (the boxes' union reaches B = 1 at D/B x256,
        where A/sigma meets the noise at the setups' ratios and the engine refuses)."""
        return self.quad.training((BASE, *PATHS[path]), BASE)

    def render(self, condition: Condition, path: str, mutant: dict[str, Mono] | None = None):
        return render(self.optimizer, self.quad, condition, BASE, self.training(path), mutant, BETAS)

    @functools.cached_property
    def data(self):
        """The executed parameter's `calculus.TransformRuleData`, as `sde.schedule` reads it."""
        r = derive_for(GRAPH, self.optimizer).params["W_out"]
        return self.optimizer.rule_data_for(r.param, r.geometry)

    @functools.cached_property
    def filter(self):
        """The executed parameter's declared momentum filter at `BETAS`, what the surrogate runs."""
        return declared_filter(self.data, BETAS)

    def condition(self, path: str):
        """`run_dominance.rule_condition` on the executed parameter's rule data over ``path``'s box."""
        return rule_condition(self.data, self.training(path), BETAS, Exposure())

    @functools.cached_property
    def rendered(self):
        return self.render(BASE, "fixed_tokens")

    @functools.cached_property
    def rule(self) -> Mono:
        """The engine's B / D exponents of the lr (determined: the ratios are read where both boxes are)."""
        lr = self.rendered.rule.lr
        return Mono.of(batch=lr.get("batch"), tokens=lr.get("tokens"))

    @functools.cached_property
    def lr0_log2(self) -> float:
        """The base lr's multiplier, one octave under the surrogate's optimal move eta* (`linear_lag.optimum`,
        units sigma / (h sqrt(B)), per-sample sigma 1) mapped through the shipped step's RMS move at the mean."""
        y0 = self.quad.ratio * math.sqrt(BASE.batch)
        eta = optimum(self.filter, y0, BASE.steps, rms=True)
        h = float(self.quad.curvature(1.0).flatten()[0])
        return eta - 1 - math.log2(h * math.sqrt(BASE.batch) * self.step_rms())

    def step_rms(self) -> float:
        """The shipped step's RMS move from the offset, noiseless, at multiplier 1."""
        star = self.quad.target()
        start = (star + self.quad.offset(1.0)).unsqueeze(0)
        p = start.clone().requires_grad_(True)
        optimizer = EngineOptimizer([{**self.rendered.group, "params": [p], **layout(False, self.quad, 1)}])
        p.grad = self.quad.curvature(1.0) * (p.detach() - star)
        optimizer.step()
        return float((p.detach() - start).square().mean().sqrt())


MEASURED_RATIO = 0.5 / math.sqrt(BASE.batch)    # O10b's 0.5 per step at the base


def failing_ratio(setup: Callable[[float], Setup]) -> float:
    """The measurement's ratio doubled until `sde.schedule` reads every corner of both boxes of ``setup`` (at a ratio)
    mean-dominant at init (at the measurement's own ratio the D/B x16 corners are noise-dominant there, and the engine
    refuses)."""
    ratio = MEASURED_RATIO
    while any(setup(ratio).render(BASE, path).undetermined for path in PATHS):
        ratio *= 2
    return ratio


def passing_ratio(setup: Callable[[float], Setup], start: float) -> float:
    """``start`` doubled until the run-long condition passes on both paths' boxes."""
    ratio = start
    while not all(setup(ratio).condition(path).holds for path in PATHS):
        ratio *= 2
    return ratio


def setups(make: Callable[[float, int, int], Setup], shapes) -> dict[str, Setup]:
    """"passing" and "failing" ``make`` (ratio, rows, cols) per (rows, cols) in ``shapes``, the ratios read at 32x32."""
    failing = failing_ratio(lambda ratio: make(ratio, 32, 32))
    passing = passing_ratio(lambda ratio: make(ratio, 32, 32), failing)
    return {f"{name} {rows}x{cols}": make(ratio, rows, cols)
            for name, ratio in (("passing", passing), ("failing", failing)) for rows, cols in shapes}


SETUPS = setups(lambda ratio, rows, cols: Setup(FlatQuadratic(n=rows, cols=cols, ratio=ratio)), ((32, 32), (32, 96)))
RULE = SETUPS["passing 32x32"].rule     # the engine's B / D exponents of the lr
ARMS = {"rule": RULE, "lr ~ sqrt(B/D)": Mono.of(batch="1/2", tokens="-1/2"), "constant lr": Mono(),
        **{f"rule (B/D)^{s * RESOLUTION:+}": RULE + Mono.of(batch=s * RESOLUTION, tokens=-s * RESOLUTION)
           for s in (1, -1)}}


@functools.cache
def _rendered(setup: Setup, arm: str, condition: Condition):
    """The engine's group at ``condition`` with ``arm``'s lr (the rule's group times the arm's ratio)."""
    path = next(path for path, points in PATHS.items() if condition in (BASE, *points))
    rendered = setup.render(condition, path, mutant={"lr": ARMS[arm] - setup.rule})
    if rendered.undetermined:
        raise ValueError(f"the engine refuses the rule at {condition}: {rendered.undetermined}")
    return rendered


@functools.cache
def log_losses(setup: Setup, arm: str, condition: Condition, seed: int, offset: float = 0.0) -> np.ndarray:
    """Log final normalised losses of `SEEDS` shipped runs at ``arm``'s lr times 2^``offset``."""
    rendered = _rendered(setup, arm, condition)
    return np.log(losses(rendered, setup.quad, condition, BASE, "lr", [setup.lr0_log2 + offset], SEEDS, seed)[0])


@functools.cache
def arrival(setup: Setup, arm: str, condition: Condition, seed: int) -> float:
    """The arrival cusp: the log2 lr offset (about the surrogate's optimum, lr0 + 1 octave) at which the straight
    approach reaches W*. Below it the normalised loss is (1 - a 2^g)^2 at offset g (the run stops a fraction a 2^g of
    the way); a is fitted through the origin on the `APPROACH` points up to `STRAIGHT` of the way (started on the
    lowest three; `APPROACH_SEEDS` shipped runs each) and the cusp sits at g = -log2 a. Refused where fewer than three
    points fit or a residual passes `FIT_RESIDUAL`."""
    grid = setup.lr0_log2 + 1 + APPROACH
    loss = losses(_rendered(setup, arm, condition), setup.quad, condition, BASE, "lr", grid, APPROACH_SEEDS, seed)
    x, y = 2.0 ** APPROACH, 1 - np.sqrt(loss.mean(1))
    a = x[:3] @ y[:3] / (x[:3] @ x[:3])
    kept = a * x <= STRAIGHT
    a = x[kept] @ y[kept] / (x[kept] @ x[kept])
    residual = np.abs(y[kept] - a * x[kept]).max() / y[kept].max()
    if kept.sum() < 3 or residual > FIT_RESIDUAL:
        raise ValueError(f"{arm} at {condition}: the straight approach does not fit ({kept.sum()} points, largest "
                         f"residual {residual:.3g})")
    return float(-math.log2(a))


def null_locations(setup: Setup, seed_set: int = 0) -> np.ndarray:
    """`location_error`'s null: the base's arrival on independent seed streams, pairwise, over the x16 points' B/D."""
    first = 2000 * (seed_set + 1)
    return np.array([(arrival(setup, "rule", BASE, first + 2 * i) - arrival(setup, "rule", BASE, first + 2 * i + 1)) / 4
                     for i in range(NULL_LOCATIONS)])


def predicted_error(setup: Setup, condition: Condition) -> float:
    """The surrogate's `location_error` for the rule: its arrival update's exponent between the base and
    ``condition`` (`run_dominance`'s, end to end) minus 1."""
    quad = setup.quad
    points = [(quad.ratio * quad.curvature_scaling.value({"tokens": c.tokens / BASE.tokens}) * math.sqrt(c.batch), c)
              for c in (BASE, condition)]
    update = [optimum(setup.filter, y0, c.steps, rms=True) - math.log2(y0) for y0, c in points]
    scale = math.log2(ratios(condition, BASE)["batch"] / ratios(condition, BASE)["tokens"])
    return (update[1] - update[0]) / scale - 1


def location_error(setup: Setup, arm: str, condition: Condition, seed: int) -> float:
    """The executed arrival cusp's shift from the base's over log2 of the point's B/D ratio: the arrival exponent
    minus ``arm``'s."""
    scale = math.log2(ratios(condition, BASE)["batch"] / ratios(condition, BASE)["tokens"])
    return (arrival(setup, arm, condition, seed) - arrival(setup, arm, BASE, seed)) / scale


def null_z(setup: Setup, seed_set: int = 0) -> np.ndarray:
    """(mean, spread) z between `NULL_PAIRS` disjoint pairs of base runs on independent seed streams."""
    first = 1000 * (seed_set + 1)
    return np.array([z_scores(log_losses(setup, "rule", BASE, first + 2 * i),
                              log_losses(setup, "rule", BASE, first + 2 * i + 1)) for i in range(NULL_PAIRS)])


def sensitivity(setup: Setup, seed_set: int = 0) -> float:
    """S = d mean log final loss / d log2 lr at the base, a central difference on common seeds."""
    up, down = (log_losses(setup, "rule", BASE, seed_set, s * STEP).mean() for s in (1, -1))
    return float((up - down) / (2 * STEP))


@dataclass(frozen=True)
class Shift:
    mean: float             # mean log loss at the point minus the base's
    se: float
    margin: float           # the shift half `RESOLUTION` of exponent error makes there
    spread_z: float

    @property
    def z(self) -> float:
        return (abs(self.mean) - self.margin) / self.se

    @property
    def exponent_error(self) -> float:
        return self.mean / (2 * self.margin / float(RESOLUTION))

    @property
    def exponent_se(self) -> float:
        return self.se / (2 * self.margin / float(RESOLUTION))


def shifts(setup: Setup, arm: str, seed_set: int = 0) -> dict[Condition, Shift]:
    base, s = log_losses(setup, arm, BASE, seed_set), sensitivity(setup, seed_set)
    out = {}
    for c in POINTS:
        x = log_losses(setup, arm, c, seed_set)
        se = math.sqrt(x.var(ddof=1) / len(x) + base.var(ddof=1) / len(base))
        scale = math.log2(ratios(c, BASE)["batch"] / ratios(c, BASE)["tokens"])
        out[c] = Shift(float(x.mean() - base.mean()), se, abs(s * scale) * float(RESOLUTION) / 2, z_scores(x, base)[1])
    return out


def breaks(found: dict[Condition, Shift]) -> bool:
    return max(shift.z for shift in found.values()) > THRESHOLD


def main(argv=None) -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--seed-sets", type=int, default=1)
    args.add_argument("--setup", choices=sorted(SETUPS), default="passing 32x32")
    parsed = args.parse_args(argv)
    torch.set_num_threads(1)
    setup = SETUPS[parsed.setup]
    for path in PATHS:
        c = setup.condition(path)
        print(f"{path}: {c.holds}; {c.reading}")
    print(f"ratio {setup.quad.ratio:g}, base lr multiplier 2^{setup.lr0_log2:.3f}")
    for s in range(parsed.seed_sets):
        null = null_z(setup, s)
        print(f"seed set {s}: null max |z| {np.abs(null).max():.2f}, mean z^2 {(null ** 2).mean(0).round(2)}; "
              f"S {sensitivity(setup, s):.3f}")
        print("arm                   " + "  ".join(f"B{c.batch}K{c.steps}".rjust(30) for c in POINTS) + "  verdict")
        for arm in ARMS:
            found = shifts(setup, arm, s)
            cells = "  ".join(f"z {f.z:+9.1f} e {f.exponent_error:+.4f} sp {f.spread_z:+5.1f}" for f in found.values())
            located = "  ".join(f"{location_error(setup, arm, points[-1], s):+.4f}" for points in PATHS.values())
            print(f"{arm:21} {cells}  {'breaks' if breaks(found) else 'invariant'}; arrival exponent error at x16 "
                  f"{located}")


if __name__ == "__main__":
    main()

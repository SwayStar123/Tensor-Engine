"""Fixed-memory Muon's mean-dominated batch / duration schedule, executed by the shipped `EngineOptimizer`.

At a dominant filtered mean `sde.schedule` derives lr ~ B/D over D/B steps and reads it through the run with
`run_dominance` (passed: the filtered state stays mean-dominant; failed: the crossover). On a frozen isotropic matrix
quadratic with a flat offset (every singular value equal, so every direction carries the same force; g = h (W - W*) +
sigma xi, h ~ D^-1/2) the derived rule predicts the mean log final normalised loss to be the same at every (B, D)
where the condition passes. Mean-dominated losses are nearly deterministic (seed sd ~1e-5), so #249's z resolves
O(sigma^2 / A^2) corrections far below any exponent: the statistic reads the shift of the mean against the base
point as an lr exponent error, z = (|shift| - margin) / se with margin the shift an exponent error of half
`RESOLUTION` makes over the point's B/D (|S| |log2 (B/D)| `RESOLUTION` / 2, S = d mean log loss / d log2 lr measured
at the base on common seeds). Its null: the shift's z between base runs on independent seed streams (`null_z`). The
log spread is reported (`spread_z`), not tested: it is a second-order quantity there. Arms: the rule, lr ~ sqrt(B/D)
(the noise-dominant rule), constant lr and the rule times (B/D)^(+-0.1).

Setups (`SETUPS`): "passing", the per-sample ratio the condition derives (the first power of 2 at which the worst
corner's least filtered SNR reaches `TARGET`), and "failing", the O10b measurement's 0.5 per step at the base doubled
until the engine reads every corner mean-dominant at init (`failing_ratio`), where the condition reports the crossover; 32x32 and 32x96, momentum 0.95 (the MUON preset), the base lr one octave under
the surrogate's optimum.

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

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.fuzz.quadratic import Condition, Quadratic, layout, losses, ratios, render
from experiments.muon_batch_duration import z_scores
from tensor_engine import Mono
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.run_dominance import optimum, run_dominance
from tensor_engine.sde import Exposure, TrainingScale
from tensor_engine.torch_optim import EngineOptimizer

MOMENTUM = 0.95                             # the MUON preset's
SEEDS = 32                                  # stacked seeds per run
THRESHOLD = 4.0                             # z above which a point breaks invariance (as `muon_batch_duration`)
NULL_PAIRS = 16
RESOLUTION = Fraction(1, 10)                # the exponent error on B/D the statistic must resolve
TARGET = 2.0                                # the passing setup's least filtered SNR at its worst corner
STEP = 0.25                                 # log2 lr offset of the sensitivity's central difference
BASE = Condition(16, 64)
PATHS = {"fixed_batch": (Condition(16, 256), Condition(16, 1024)),
         "fixed_tokens": (Condition(4, 256), Condition(1, 1024))}
POINTS = tuple(c for path in PATHS.values() for c in path)
RULE = Mono.of(batch=1, tokens=-1)          # what the engine derives (`Setup.rule` asserts it)
ARMS = {"rule": RULE, "lr ~ sqrt(B/D)": Mono.of(batch="1/2", tokens="-1/2"), "constant lr": Mono(),
        **{f"rule (B/D)^{s * RESOLUTION:+}": RULE + Mono.of(batch=s * RESOLUTION, tokens=-s * RESOLUTION)
           for s in (1, -1)}}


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


@dataclass(frozen=True)
class Setup:
    quad: FlatQuadratic

    def training(self, path: str | None = None) -> TrainingScale:
        """Over one path's box (the condition's ranges), or every point (None)."""
        return self.quad.training((BASE, *(PATHS[path] if path else POINTS)), BASE)

    def condition(self, path: str):
        """`run_dominance` on the executed filter over ``path``'s box."""
        return run_dominance(FILTER, self.training(path), Exposure())

    @functools.cached_property
    def rendered(self):
        return render(CHAIN, self.quad, BASE, BASE, self.training())

    @functools.cached_property
    def lr0_log2(self) -> float:
        """The base lr's multiplier, one octave under the surrogate's optimal move eta* (`run_dominance.optimum`,
        units sigma / (h sqrt(B)), per-sample sigma 1) mapped through the shipped step's RMS move at the mean."""
        y0 = self.quad.ratio * math.sqrt(BASE.batch)
        eta = optimum(FILTER, y0, BASE.steps).log2_lr + math.log2(y0)
        h = float(self.quad.curvature(1.0).flatten()[0])
        return eta - 1 - math.log2(h * math.sqrt(BASE.batch) * self.step_rms())

    def step_rms(self) -> float:
        """The shipped step's RMS move from the offset, noiseless, at multiplier 1."""
        start = self.quad.offset(1.0).unsqueeze(0)
        p = start.clone().requires_grad_(True)
        optimizer = EngineOptimizer([{**self.rendered.group, "params": [p], **layout(False, self.quad, 1)}])
        p.grad = self.quad.curvature(1.0) * p.detach()
        optimizer.step()
        return float((p.detach() - start).square().mean().sqrt())


def ladder_ratio() -> float:
    """The first power of 2 per-sample ratio at the base tokens whose worst corner (y_0 the ratio, 16 K0 steps: B/D
    the base's / 16 on either path) reaches `TARGET` least filtered SNR."""
    k = 0
    while optimum(FILTER, 2.0 ** k, 16 * BASE.steps).snr < TARGET:
        k += 1
    return 2.0 ** k


MEASURED_RATIO = 0.5 / math.sqrt(BASE.batch)    # O10b's 0.5 per step at the base


def failing_ratio() -> float:
    """The measurement's ratio doubled until `sde.schedule` reads every corner of both boxes mean-dominant at init
    (at the measurement's own ratio the D/B x16 corners are noise-dominant there, and the engine refuses)."""
    ratio = MEASURED_RATIO
    while any(render(CHAIN, quad := FlatQuadratic(ratio=ratio), BASE, BASE, Setup(quad).training(path)).undetermined
              for path in PATHS):
        ratio *= 2
    return ratio


SETUPS = {f"{name} {rows}x{cols}": Setup(FlatQuadratic(n=rows, cols=cols, ratio=ratio))
          for name, ratio in (("passing", ladder_ratio()), ("failing", failing_ratio()))
          for rows, cols in ((32, 32), (32, 96))}


@functools.cache
def log_losses(setup: Setup, arm: str, condition: Condition, seed: int, offset: float = 0.0) -> np.ndarray:
    """Log final normalised losses of `SEEDS` shipped runs at ``arm``'s lr (the rule's group times the arm's ratio),
    times 2^``offset``."""
    rendered = render(CHAIN, setup.quad, condition, BASE, setup.training(), mutant={"lr": ARMS[arm] - RULE})
    return np.log(losses(rendered, setup.quad, condition, BASE, "lr", [setup.lr0_log2 + offset], SEEDS, seed)[0])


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
            print(f"{arm:21} {cells}  {'breaks' if breaks(found) else 'invariant'}")


if __name__ == "__main__":
    main()

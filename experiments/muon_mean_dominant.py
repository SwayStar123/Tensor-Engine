"""Fixed-memory Muon's mean-dominated batch / duration rule against the shipped `EngineOptimizer`: the lr optimum's
exponent in B/D, executed and as `run_dominance`'s spectral surrogate reads it.

At a dominant filtered mean `sde.schedule` derives lr ~ B/D and reads it through the run on the surrogate: the final-
loss optimum's exponent per corner of the declared box, passed within the slope tolerance of 1, else 1/2 or
undetermined with the corners' interval. Quadratic: frozen, isotropic, g = h (W - W*) + sigma xi, h ~ D^-1/2 (the
iso-horizon family), its offset a unit-RMS matrix with a declared spectrum (flat, k^-1 or rank one; Haar singular
vectors). `optimum` measures the executed optimum lr: the mean final normalised loss over seeds, common noise across
lrs, a half-octave grid about the surrogate's optimum, a 1/16-octave one about its best point and the least point of
a 1/128-octave one about that (no fit: at the arrival cusp the loss kinks, and a parabola's vertex read it 0.06 octave
high). `executed` reads the least-squares slope of log2 lr* on log2 (B/D) over a corner's
slope points (`run_dominance._slope_points`), the exponent the surrogate reads there.

Run: python -m experiments.muon_mean_dominant [--setup NAME] [--seeds N]
"""
from __future__ import annotations

import argparse
import functools
import math
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.fuzz.quadratic import BASE_EPS, GRAPH, Condition, Quadratic, Rendered, losses, ratios
from tensor_engine import derive_for, parameterize
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.response_correction import box_corners, ranges_of
from tensor_engine.run_dominance import SpectralReadout, _slope_points, run_dominance, spectral_optimum
from tensor_engine.sde import Exposure, TrainingScale
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

MOMENTUM = 0.95                             # the MUON preset's
BETAS = (MOMENTUM, MOMENTUM)
SEEDS = 32                                  # stacked seeds per fine grid point
COARSE_SEEDS = 8
COARSE = np.arange(-6, 6.01, 0.5)           # log2 lr about the surrogate's optimum
FINE = np.arange(-8, 9) / 16                # about the best coarse point
DENSE = np.arange(-8, 9) / 128              # about the best fine point: its least point
AGREEMENT = 0.04                            # adopted: |executed - surrogate| exponent (measured up to 0.031, seeds 0-2)
BASE = Condition(16, 64)
PATHS = {"fixed_batch": (Condition(16, 256), Condition(16, 1024)),
         "fixed_tokens": (Condition(4, 256), Condition(1, 1024))}
CHAINS = {o: Chain(Orthogonal(momentum=MOMENTUM, orthogonaliser=o.value)) for o in Orthogonaliser}
FILTER = CHAINS[Orthogonaliser.NEWTON_SCHULZ].transform.momentum_filter(None)


def profile(kind: str, rank: int) -> np.ndarray:
    k = np.arange(1, rank + 1, dtype=float)
    return {"flat": np.ones_like(k), "k^-1": 1 / k, "rank one": (k == 1).astype(float)}[kind]


@functools.cache
def unit_offset(rows: int, cols: int, kind: str) -> torch.Tensor:
    """A unit-RMS offset with singular values ``profile(kind)`` (Haar singular vectors, seed 0)."""
    g = torch.Generator().manual_seed(0)
    left = torch.linalg.qr(torch.randn(rows, rows, generator=g, dtype=torch.float64))[0]
    right = torch.linalg.qr(torch.randn(cols, cols, generator=g, dtype=torch.float64))[0]
    rank = min(rows, cols)
    u = left[:, :rank] @ torch.diag(torch.tensor(profile(kind, rank))) @ right[:, :rank].T
    return u / u.square().mean().sqrt()


@dataclass(frozen=True)
class SpectralQuadratic(Quadratic):
    cols: int = 32
    kind: str = "flat"

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.n, self.cols)

    def _unit_offset(self) -> torch.Tensor:
        return unit_offset(self.n, self.cols, self.kind)


class NormalisedSteps(EngineOptimizer):
    """The shipped direction rescaled to Frobenius norm sqrt(min(rows, cols)) per matrix: a sphere's normalised step
    without its retraction, which no shipped path runs (`SpectralReadout.normalised`)."""

    def _direction(self, group, state, g, weight):
        u = super()._direction(group, state, g, weight)
        return u * math.sqrt(min(u.shape)) / u.norm()


@dataclass(frozen=True)
class Setup:
    quad: SpectralQuadratic
    orthogonaliser: Orthogonaliser = Orthogonaliser.NEWTON_SCHULZ
    normalised: bool = False

    @property
    def readout(self) -> SpectralReadout:
        rows, cols = self.quad.shape
        return SpectralReadout(self.orthogonaliser, rows, cols, tuple(profile(self.quad.kind, min(rows, cols))),
                               self.normalised)

    @property
    def optimizer(self):
        """The parameter's update (`experiments.sphere_mean_dominant`: on the sphere)."""
        return CHAINS[self.orthogonaliser]

    def training(self, path: str) -> TrainingScale:
        return self.quad.training((BASE, *PATHS[path]), BASE)

    def condition(self, path: str):
        """`run_dominance` on the executed filter and the offset's own spectrum over ``path``'s box."""
        return run_dominance(FILTER, self.training(path), Exposure(), self.readout)

    @functools.cached_property
    def rendered(self) -> Rendered:
        """The engine's base group (no batch / duration factors: `optimum` reads the lr's absolute value)."""
        d = derive_for(GRAPH, self.optimizer)
        rules = parameterize(d, self.optimizer)
        n = self.quad.n
        model = GraphModel(GRAPH, d, rules, Shape({"in": n, "hidden": n, "out": n}, ratios(BASE, BASE), {}))
        groups = param_groups(model, 1.0, BASE_EPS, optimizer=self.optimizer, base_betas=BETAS)
        group = next({k: v for k, v in g.items() if k != "params"} for g in groups if g["name"] == "W_out__0")
        return Rendered(group, rules["W_out"], None)

    def surrogate(self, condition: Condition) -> float:
        """The surrogate's log2 lr* at ``condition`` (lr over the offset's RMS, 1 here)."""
        y0 = self.quad.ratio * self.quad.curvature_scaling.value({"tokens": condition.tokens / BASE.tokens})
        y0 *= math.sqrt(condition.batch)
        return spectral_optimum(FILTER, self.readout, y0, condition.steps) - math.log2(y0)


@functools.cache
def optimum(setup: Setup, condition: Condition, seed: int = 0, seeds: int = SEEDS) -> float:
    """The executed log2 lr* of the mean final normalised loss (module docstring)."""
    lr = math.log2(setup.rendered.group["lr"])
    centre = setup.surrogate(condition) - lr

    def mean_log_loss(grid, count, stream):
        found = losses(setup.rendered, setup.quad, condition, BASE, "lr", grid, count, stream,
                       optimizer_class=NormalisedSteps if setup.normalised else EngineOptimizer)
        return np.log(found.mean(1))
    def least(grid, count, stream):
        best = int(np.argmin(mean_log_loss(grid, count, stream)))
        if not 0 < best < len(grid) - 1:
            raise ValueError(f"{condition}: the executed optimum is at the edge of [{grid[0]:.3g}, {grid[-1]:.3g}]")
        return grid[best]
    fine = least(centre + COARSE, COARSE_SEEDS, 2 * seed) + FINE
    return float(least(least(fine, seeds, 2 * seed + 1) + DENSE, seeds, 2 * seed + 1) + lr)


def corner_points(setup: Setup, path: str) -> list[tuple[dict, list[Condition]]]:
    """Each corner of ``path``'s box and its slope points as executed conditions."""
    training = setup.training(path)
    ranges = ranges_of(training)
    out = []
    for corner in box_corners(training):
        points = [Condition(round(p["batch"]), round(p["tokens"] / p["batch"])) for p in _slope_points(corner, ranges)]
        out.append((corner, points))
    return out


def executed(setup: Setup, points: list[Condition], seed: int = 0) -> float:
    """The executed optimum's exponent over ``points``: the slope of log2 lr* on log2 (B/D)."""
    return float(np.polyfit([math.log2(c.batch / c.tokens) for c in points],
                            [optimum(setup, c, seed) for c in points], 1)[0])


def predicted(setup: Setup, points: list[Condition]) -> float:
    """The surrogate's exponent over ``points`` (`run_dominance._exponent`'s)."""
    return float(np.polyfit([math.log2(c.batch / c.tokens) for c in points],
                            [setup.surrogate(c) for c in points], 1)[0])


SETUPS = {f"{o.value}{' normalised' * normalised} {kind} {rows}x{cols} ratio {ratio:g}":
          Setup(SpectralQuadratic(n=rows, cols=cols, ratio=ratio / math.sqrt(BASE.batch), kind=kind), o, normalised)
          for o in Orthogonaliser for normalised in (False, True) if not normalised or o is Orthogonaliser.NEWTON_SCHULZ
          for kind in ("flat", "rank one", "k^-1") for rows, cols in ((32, 32), (32, 96)) for ratio in (4.0, 2.0)}


def main(argv=None) -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--setup", choices=sorted(SETUPS), default="newton_schulz flat 32x32 ratio 4")
    args.add_argument("--seed", type=int, default=0)
    parsed = args.parse_args(argv)
    torch.set_num_threads(1)
    setup = SETUPS[parsed.setup]
    for path in PATHS:
        c = setup.condition(path)
        print(f"{path}: {c.holds}; {c.reading}")
        for corner, points in corner_points(setup, path):
            print(f"  {corner}: executed {executed(setup, points, parsed.seed):.3f}, surrogate "
                  f"{predicted(setup, points):.3f}")


if __name__ == "__main__":
    main()

"""HyperP's normalised sphere step at a dominant mean, executed: a validation target for a sphere run surrogate.

`muon_mean_dominant`'s quadratic moved onto the per-matrix sphere: the target W* (unit RMS, a scaled n x m partial
isometry, radius sqrt(nm)) and the start W0 = W* rotated by theta_0 towards S W* (S an n x n skew rotation, so
<W*, S W*> = 0 and every point of the geodesic between them has equal singular values: the force stays flat along the
run). g = h (W - W*) + sigma xi with h ~ D^-1/2, h set by the tangent force at W0 (A / sigma is the tangent
gradient's); run by `EngineOptimizer` on Muon inside the sphere (step normalised to lr R, then retracted), at the flat
setups' ratios (named by the flat condition's verdict there). The engine refuses the run-long condition there
(`run_dominance.rule_condition`); the harness reads the executed arrival cusp against the derived B/D exponent.
`controls` compares it with the flat step, the flat step normalised as the sphere's (retraction removed) and the exact
polar factor, against `run_dominance`'s recursion.

Run: python -m experiments.sphere_mean_dominant [--seed-sets N] [--setup NAME] [--controls]
"""
from __future__ import annotations

import argparse
import contextlib
import math
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.muon_mean_dominant import (ARMS, CHAIN, MOMENTUM, PATHS, RATIOS, SHAPES, FlatQuadratic, Setup,
                                            flat_offset, location_error, null_locations, predicted_error)
from tensor_engine.calculus import Chain, Orthogonal, Sphere
from tensor_engine.sde import TrainingScale
from tensor_engine.torch_optim import EngineOptimizer

ANGLE = 0.1                 # theta_0 in radians
SPHERE = Sphere(CHAIN)      # HyperP's per-matrix sphere with normalised steps, Muon inside


def skew_rotation(rows: int) -> torch.Tensor:
    """S with S^T = -S and S S^T = I: 2x2 quarter turns down the diagonal (``rows`` even)."""
    if rows % 2:
        raise ValueError(f"{rows} rows: a skew rotation needs an even size")
    return torch.block_diag(*[torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)] * (rows // 2))


@dataclass(frozen=True)
class SphereQuadratic(FlatQuadratic):
    angle: float = ANGLE

    def __post_init__(self):
        super().__post_init__()
        if self.scaling != "force" or self.spectrum or self.vector:
            raise ValueError("the sphere quadratic is an isotropic matrix at a fixed angle: force scaling, flat "
                             "spectrum")

    def target(self) -> torch.Tensor:
        return flat_offset(self.n, self.cols)

    def _unit_offset(self) -> torch.Tensor:
        star = self.target()
        return (math.cos(self.angle) - 1) * star + math.sin(self.angle) * skew_rotation(self.n) @ star

    def _h0(self) -> float:
        """The curvature whose tangent force at W0 has RMS ``ratio`` (the radial part removed)."""
        offset = self._unit_offset()
        start = self.target() + offset
        tangent = offset - (offset * start).sum() / start.square().sum() * start
        return self.ratio / float(tangent.square().mean().sqrt())

    def training(self, conditions, base, base_relative: bool = False) -> TrainingScale:
        """The flat declaration plus the starting angle (`TrainingScale.start_angle`)."""
        return replace(super().training(conditions, base, base_relative), start_angle=self.angle)


SETUPS = {f"{name} {rows}x{cols}": Setup(SphereQuadratic(n=rows, cols=cols, ratio=ratio), SPHERE)
          for name, ratio in RATIOS.items() for rows, cols in SHAPES}


def controls(seed: int) -> None:
    """The arrival cusp's exponent error at D/B x16 (fixed_batch, 32x32) per normalisation and geometry, beside
    `run_dominance`'s recursion, at both setup ratios, on seed set ``seed``."""
    point = PATHS["fixed_batch"][-1]
    for orthogonaliser in ("newton_schulz", "exact_polar"):
        chain = Chain(Orthogonal(momentum=MOMENTUM, orthogonaliser=orthogonaliser))
        for name, ratio in RATIOS.items():
            arms = {"flat": Setup(FlatQuadratic(n=32, cols=32, ratio=ratio), chain),
                    "sphere": Setup(SphereQuadratic(n=32, cols=32, ratio=ratio), Sphere(chain)),
                    "flat, normalised": Setup(FlatQuadratic(n=32, cols=32, ratio=ratio), Sphere(chain))}
            for arm, setup in arms.items():
                with mock.patch.object(EngineOptimizer, "_retract", lambda *_: None) if arm == "flat, normalised" \
                        else contextlib.nullcontext():
                    error = location_error(setup, "rule", point, seed)
                print(f"seed set {seed} {orthogonaliser:13} {name} (A/sigma {ratio:g}) {arm:16} {error:+.4f}  "
                      f"recursion {predicted_error(setup, point):+.4f}")


def main(argv=None) -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--seed-sets", type=int, default=1)
    args.add_argument("--setup", choices=sorted(SETUPS), default="passing 32x32")
    args.add_argument("--controls", action="store_true")
    parsed = args.parse_args(argv)
    torch.set_num_threads(1)
    if parsed.controls:
        for s in range(parsed.seed_sets):
            controls(s)
        return
    setup = SETUPS[parsed.setup]
    for path in PATHS:
        c = setup.condition(path)
        print(f"{path}: {c.holds}; {c.reading}")
    print(f"ratio {setup.quad.ratio:g}, base lr multiplier 2^{setup.lr0_log2:.3f}, rule {setup.rule}")
    for s in range(parsed.seed_sets):
        print(f"seed set {s}: null sd {null_locations(setup, s).std(ddof=1):.2g}")
        for arm in ARMS:
            for path, points in PATHS.items():
                try:
                    located = f"{location_error(setup, arm, points[-1], s):+.4f}"
                except ValueError as refused:
                    located = str(refused)
                print(f"{arm:21} {path} arrival exponent error at x16 {located}")


if __name__ == "__main__":
    main()

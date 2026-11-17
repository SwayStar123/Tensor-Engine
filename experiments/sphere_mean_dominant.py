"""HyperP's normalised sphere step at a dominant mean, executed: a validation target for a sphere run surrogate.

`muon_mean_dominant`'s flat quadratic moved onto the per-matrix sphere: the target W* (its unit-RMS flat offset, a
scaled n x m partial isometry, radius sqrt(nm)) and the start W0 = W* rotated by theta_0 towards S W* (S an n x n skew
rotation, so <W*, S W*> = 0 and every point of the geodesic between them has equal singular values: the force stays
flat along the run). g = h (W - W*) + sigma xi with h ~ D^-1/2, h set by the tangent force at W0 (A / sigma is the
tangent gradient's); run by `EngineOptimizer` on Muon inside the sphere (step normalised to lr R, then retracted). The
engine leaves the run-long condition unchecked there (`run_dominance.rule_condition`: no sphere surrogate yet, P125 Q3);
`main` measures the executed optimum's exponent per corner beside the flat step's at the same ratio, the data such a
surrogate must reproduce.

Run: python -m experiments.sphere_mean_dominant [--setup NAME] [--seed N]
"""
from __future__ import annotations

import argparse
import functools
import math
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.fuzz.quadratic import BASE_EPS, GRAPH, Condition, Rendered, layout, ratios
from experiments.muon_mean_dominant import (BASE, BETAS, CHAINS, PATHS, SETUPS as FLAT_SETUPS, Setup,
                                            SpectralQuadratic, corner_points, executed, unit_offset)
from tensor_engine import derive_for, parameterize
from tensor_engine.calculus import Sphere
from tensor_engine.run_dominance import rule_condition
from tensor_engine.sde import Exposure, TrainingScale
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

ANGLE = 0.1                 # theta_0 in radians
SMALL_LR = 2.0 ** -10       # where a step's move is linear in its lr (`move_per_lr`)


def skew_rotation(rows: int) -> torch.Tensor:
    """S with S^T = -S and S S^T = I: 2x2 quarter turns down the diagonal (``rows`` even)."""
    if rows % 2:
        raise ValueError(f"{rows} rows: a skew rotation needs an even size")
    return torch.block_diag(*[torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)] * (rows // 2))


@dataclass(frozen=True)
class SphereQuadratic(SpectralQuadratic):
    angle: float = ANGLE

    def __post_init__(self):
        super().__post_init__()
        if self.scaling != "force" or self.spectrum or self.vector or self.kind != "flat":
            raise ValueError("the sphere quadratic is a flat isotropic matrix at a fixed angle")

    def target(self) -> torch.Tensor:
        return unit_offset(self.n, self.cols, self.kind)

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


@functools.cache
def move_per_lr(setup: Setup) -> float:
    """The shipped step's per-entry RMS move from W0 per unit lr, noiseless, at `SMALL_LR`."""
    star = setup.quad.target()
    start = (star + setup.quad.offset(1.0)).unsqueeze(0)
    p = start.clone().requires_grad_(True)
    group = {**setup.rendered.group, "lr": setup.rendered.group["lr"] * SMALL_LR}
    p.grad = setup.quad.curvature(1.0) * (p.detach() - star)
    EngineOptimizer([{**group, "params": [p], **layout(False, setup.quad, 1)}]).step()
    return float((p.detach() - start).square().mean().sqrt()) / SMALL_LR


@dataclass(frozen=True)
class SphereSetup(Setup):
    """`muon_mean_dominant.Setup` with Muon inside HyperP's sphere."""

    @property
    def optimizer(self) -> Sphere:
        return Sphere(CHAINS[self.orthogonaliser])

    @functools.cached_property
    def data(self):
        """The executed parameter's `calculus.TransformRuleData`, as `sde.schedule` reads it."""
        r = derive_for(GRAPH, self.optimizer).params["W_out"]
        return self.optimizer.rule_data_for(r.param, r.geometry)

    @functools.cached_property
    def flat(self) -> Setup:
        """The flat step at the same shape, ratio and orthogonaliser."""
        return Setup(SpectralQuadratic(n=self.quad.n, cols=self.quad.cols, ratio=self.quad.ratio), self.orthogonaliser)

    def surrogate(self, condition: Condition) -> float:
        """The flat surrogate's log2 lr* (in units of the offset's RMS) moved to the sphere's lr: times the sphere
        offset's RMS and the ratio of the two steps' moves per lr. Only where `muon_mean_dominant.optimum` centres its
        search (the sphere has no surrogate of its own)."""
        offset = float(self.quad.offset(1.0).square().mean().sqrt())
        return super().surrogate(condition) + math.log2(offset * move_per_lr(self.flat) / move_per_lr(self))

    def condition(self, path: str):
        """The engine's run-long reading: `run_dominance.rule_condition` on the sphere's rule data."""
        return rule_condition(self.data, self.training(path), BETAS, Exposure())

    @functools.cached_property
    def rendered(self) -> Rendered:
        """The engine's base sphere group (no batch / duration factors, as the flat setup's)."""
        d = derive_for(GRAPH, self.optimizer)
        rules = parameterize(d, self.optimizer)
        n = self.quad.n
        model = GraphModel(GRAPH, d, rules, Shape({"in": n, "hidden": n, "out": n}, ratios(BASE, BASE), {}))
        groups = param_groups(model, 1.0, BASE_EPS, optimizer=self.optimizer, base_betas=BETAS)
        group = next({k: v for k, v in g.items() if k != "params"} for g in groups if g["name"] == "W_out__0")
        return Rendered(group, rules["W_out"], None)


SETUPS = {name: SphereSetup(SphereQuadratic(n=s.quad.n, cols=s.quad.cols, ratio=s.quad.ratio), s.orthogonaliser)
          for name, s in FLAT_SETUPS.items() if s.quad.kind == "flat"}


def main(argv=None) -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--setup", choices=sorted(SETUPS), default="newton_schulz flat 32x32 ratio 4")
    args.add_argument("--seed", type=int, default=0)
    parsed = args.parse_args(argv)
    torch.set_num_threads(1)
    sphere, flat = SETUPS[parsed.setup], FLAT_SETUPS[parsed.setup]
    for path in PATHS:
        print(f"{path}: {sphere.condition(path).reading}")
        for corner, points in corner_points(sphere, path):
            print(f"  {corner}: sphere {executed(sphere, points, parsed.seed):.3f}, flat "
                  f"{executed(flat, points, parsed.seed):.3f}")


if __name__ == "__main__":
    main()

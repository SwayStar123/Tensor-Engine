"""Geometry presets: unit scaling, hypersphere optimizers (HyperP), nGPT, and their synthesis.

The three are independent choices, and any combination is derived by the engine:

* ``stream``: "prenorm" (residual stream grows freely, blocks read it through a norm) or
  "normalized" (nGPT: the stream stays at unit RMS and each block moves it by a learned step,
  h <- Norm(h + a (block(h) - h)); see `Graph.residual(normalized=...)`).
* ``optimizer``: an engine optimizer descriptor. Hypersphere optimizers are `calculus.Assignment`s (data
  below): predicates on each parameter's geometry (`param_geometry`: which fans grow, the input's norm) give it
  an optimizer and optionally a `Manifold`, the sphere it stays on at its init radius: per matrix (HyperP) or
  per row (nGPT), with a normalised step (lr is an angle, HyperP) or the transform's raw step (nGPT).
* ``gauge``: where scale lives. "mup" puts it in init stds; "unit" (unit scaling, u-muP) keeps every
  stored weight at unit scale and moves scale into forward multipliers, so an Adam lr acts as a
  relative step at init. On a sphere the dynamics do not depend on the gauge.

The engine derives each combination's init scales, multipliers, residual steps and learning rates
from the graph; nothing here is tuned per preset.
"""
from __future__ import annotations

from dataclasses import dataclass

from .calculus import ADAM, MUON, Assignment, Manifold, Optimizer
from .param_geometry import both_fans_grow, fixed_fan_in, is_matrix, is_vector
from .parameterize import Gauge, MultiplierFree, UnitInit

SPHERE = Manifold()                                   # per-matrix sphere, normalised steps (lr is an angle)
ROW_SPHERE_RAW = Manifold(per="row", step="raw")      # every row on its sphere, raw steps then retraction

# HyperP (ArchScale): vectors Adam; a fixed fan-in (the one-hot token embedding) off the sphere with Adam;
# both fans growing MuonH; the rest (a fixed fan-out: the head) AdamH
HYPERP = Assignment([(is_vector, ADAM, None), (fixed_fan_in, ADAM, None), (both_fans_grow, MUON, SPHERE),
                     (is_matrix, ADAM, SPHERE)], "hyperp")
# nGPT: every matrix row on the unit sphere, raw Adam steps then retraction
NGPT = Assignment([(is_vector, ADAM, None), (is_matrix, ADAM, ROW_SPHERE_RAW)], "ngpt")
# HyperP's normalised sphere steps for every matrix (MuonH where both fans grow, AdamH elsewhere)
SYNTHESIS = Assignment([(is_vector, ADAM, None), (both_fans_grow, MUON, SPHERE), (is_matrix, ADAM, SPHERE)],
                       "synthesis")


@dataclass(frozen=True)
class Geometry:
    name: str
    optimizer: Optimizer
    stream: str = "prenorm"
    gauge: Gauge = MultiplierFree()

    @property
    def unit(self) -> bool:
        return isinstance(self.gauge, UnitInit)


PRESETS = {
    "mup": Geometry("mup", ADAM),
    "unit": Geometry("unit", ADAM, gauge=UnitInit()),
    "hyperp": Geometry("hyperp", HYPERP),
    # nGPT: normalised stream and its row sphere
    "ngpt": Geometry("ngpt", NGPT, stream="normalized"),
    # all three: nGPT's stream, HyperP's normalised sphere steps (MuonH hidden, AdamH edges), unit gauge
    "synthesis": Geometry("synthesis", SYNTHESIS, stream="normalized", gauge=UnitInit()),
}

"""Geometry presets: unit scaling, hypersphere optimizers (HyperP), nGPT, and their synthesis.

The three are independent choices, and any combination is derived by the engine:

* ``stream``: "prenorm" (residual stream grows freely, blocks read it through a norm) or
  "normalized" (nGPT: the stream stays at unit RMS and each block moves it by a learned step,
  h <- Norm(h + a (block(h) - h)); see `Graph.residual(normalized=...)`).
* ``optimizer``: an engine optimizer descriptor. Hypersphere optimizers are `Sphere(...)`: which
  matrices stay at their init radius, per matrix (HyperP) or per row (nGPT), with a normalised
  step (lr is an angle, HyperP) or the direction's raw step (nGPT).
* ``gauge``: where scale lives. "mup" puts it in init stds; "unit" (unit scaling, u-muP) keeps every
  stored weight at unit scale and moves scale into forward multipliers, so an Adam lr acts as a
  relative step at init. On a sphere the dynamics do not depend on the gauge.

The engine derives each combination's init scales, multipliers, residual steps and learning rates
from the graph; nothing here is tuned per preset.
"""
from __future__ import annotations

from dataclasses import dataclass

from .calculus import ADAM, MUON, Optimizer, Sphere
from .parameterize import Gauge, MultiplierFree, UnitInit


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
    # HyperP (ArchScale): MuonH for hidden matrices, AdamH for the head, token embedding off the sphere
    "hyperp": Geometry("hyperp", Sphere(MUON, edge=ADAM, exclude_input=True)),
    # nGPT: normalised stream, every matrix row on the unit sphere, raw Adam steps then retraction
    "ngpt": Geometry("ngpt", Sphere(ADAM, per="row", step="raw"), stream="normalized"),
    # all three: nGPT's stream, HyperP's normalised sphere steps (MuonH hidden, AdamH edges), unit gauge
    "synthesis": Geometry("synthesis", Sphere(MUON, edge=ADAM), stream="normalized", gauge=UnitInit()),
}

"""Geometry presets: unit scaling, hypersphere optimizers (HyperP), nGPT, and their synthesis.


The three are independent choices, and any combination is derived by the engine:

* ``stream``: "prenorm" (residual stream grows freely, blocks read it through a norm) or
  "normalized" (the engine's nGPT interpretation: the stream stays at unit RMS and each block moves it by a learned step,
  h <- Norm(h + a (block(h) - h))). A label only: the graph carries the choice (`Graph.residual(normalized=...)`) and
  the engine never reads `Geometry.stream`.
* ``optimizer``: an engine optimizer descriptor. Hypersphere optimizers are `calculus.Assignment`s (data
  below): predicates on each parameter's geometry (`param_geometry`: which fans grow, the input's norm) give it
  an optimizer and optionally a `Manifold`, the sphere it stays on at its init radius: per matrix (HyperP) or
  per row (engine nGPT interpretation), with a normalised step (lr is a relative step, HyperP) or the transform's raw step (nGPT).
* ``gauge``: where scale lives. "mup" puts it in init stds; "unit" (unit scaling, u-muP) keeps every
  stored weight at unit scale and moves scale into forward multipliers, so an Adam lr acts as a
  relative step at init. On a sphere the dynamics do not depend on the gauge.

The engine derives each combination's init scales, multipliers, residual steps and learning rates
from the graph; nothing here is tuned per preset.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from .calculus import ADAM, MUON, Assignment, Chain, Elementwise, Manifold, Optimizer
from .param_geometry import both_fans_grow, fixed_fan_in, has_group_dims, is_matrix, is_vector
from .update_norms import Balanced, UnitRMS
from .parameterization import Gauge, MultiplierFree, UnitInit

SPHERE = Manifold()                                   # per-matrix sphere, normalised steps (lr is a relative step)
ROW_SPHERE_RAW = Manifold(per="row", step="raw")      # every row on its sphere, raw steps then retraction

# HyperP (ArchScale): vectors and embeddings Adam, hidden matrices MuonH, head AdamH
# (`docs/papers/hyperp.md:9,40-51`); fan growth is the engine's structural interpretation.
_FIXED_ADAM = Chain(Elementwise(memory_class="fixed"), "fixed_adam")

HYPERP = Assignment([(is_vector, _FIXED_ADAM, None), (fixed_fan_in, ADAM, None), (both_fans_grow, MUON, SPHERE),
                     (is_matrix, ADAM, SPHERE)], "hyperp")
# Engine row-sphere interpretation of nGPT's embedding-axis normalization, with raw Adam steps then retraction
# (`docs/papers/ngpt.md:52-66,70-73`); matrix orientations must be checked separately for exact reproduction.
NGPT = Assignment([(is_vector, ADAM, None), (is_matrix, ADAM, ROW_SPHERE_RAW)], "ngpt")
# Engine interpretation combining HyperP's normalised sphere steps with structural optimizer dispatch.
SYNTHESIS = Assignment([(is_vector, _FIXED_ADAM, None), (both_fans_grow, MUON, SPHERE), (is_matrix, ADAM, SPHERE)],
                       "synthesis")

# Update-RMS-matched Muon (`update_norms.UnitRMS`: 0.2 sqrt(max(n, m)) NS(M)) where both fans grow, AdamW elsewhere,
# one lr for all: Moonlight / Kimi K2 (Kimi K3 adds per-head blocks for Q, K, V: a stacked-matrix transform)
MOONLIGHT = Assignment([(is_vector, ADAM, None), (both_fans_grow, Chain(UnitRMS(gamma=0.2)), None),
                        (is_matrix, ADAM, None)], "moonlight")
# Refine Moonlight structurally: independent matrix blocks are transformed per member, while ordinary growing
# matrices retain its UnitRMS rule. The execution bridge obtains the block axes from `Param.group_dims`.
BLOCK_UNIT_RMS = Assignment([(has_group_dims, Chain(UnitRMS(gamma=0.2)), None),
                             (is_vector, ADAM, None),
                             (both_fans_grow, Chain(UnitRMS(gamma=0.2)), None),
                             (is_matrix, ADAM, None)], "block_unit_rms")


def _balanced_on(side, _param, geometry) -> bool:
    # a tied table balances its token vectors on its lookup side
    return (geometry.lookup_side or geometry.class_readout_side) == side


# V4.1-Flash (docs/papers/deepseek_v41_flash.md §4): AdamW on vectors, the Sinkhorn-balanced update on id-read tables
# and class readouts, RMS-matched Muon on every other matrix (a stack per member). Its no-decay Balanced is a base weight
# decay of 0, no coefficient (`tests/references.py` DEEPSEEK_V41_BALANCED_BASE_DECAY).
DEEPSEEK_V41 = Assignment(
    [(is_vector, ADAM, None)]
    + [(partial(_balanced_on, side), Chain(Balanced(side=side)), None) for side in ("out", "in")]
    + [(is_matrix, Chain(UnitRMS(gamma=0.18)), None)], "deepseek_v41")


@dataclass(frozen=True)
class Geometry:
    """Named optimizer/manifold assignment and rendering gauge.

    ``optimizer`` supplies per-parameter transforms and manifolds; ``gauge`` chooses
    stored-weight versus multiplier scaling; ``stream`` is a label the engine does not read.
    """
    name: str
    optimizer: Optimizer
    stream: str = "prenorm"
    gauge: Gauge = MultiplierFree()

    @property
    def unit(self) -> bool:
        return self.gauge.unit


PRESETS = {
    "mup": Geometry("mup", ADAM),
    "unit": Geometry("unit", ADAM, gauge=UnitInit()),
    "block_unit_rms": Geometry("block_unit_rms", BLOCK_UNIT_RMS),
    "hyperp": Geometry("hyperp", HYPERP),
    # Engine nGPT interpretation; normalized stream.
    "ngpt": Geometry("ngpt", NGPT, stream="normalized"),
    # Engine synthesis: nGPT stream + HyperP sphere steps + unit gauge; not a paper prescription.
    "synthesis": Geometry("synthesis", SYNTHESIS, stream="normalized", gauge=UnitInit()),
}

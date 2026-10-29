"""Weight-relative steps: the step is a multiple of the parameter's own scale (LAMB, LARS, Adafactor's relative step).

`Relative(inner, normalised)`: Q'(G) = s Q(G) / RMS(Q(G)) (``normalised``, a per-tensor trust ratio: LAMB over Adam,
LARS over heavy-ball SGD, 1904.00962 Algorithms 1-2) or s Q(G) (Adafactor's relative step size over its update,
1804.04235 Algorithm 4), with s = RMS(W) clamped to [floor, ceiling] x RMS(W_1), W_1 the stored weight at its first
step. A trust ratio lr ||W||_F u / ||u||_F has Frobenius norm lr ||W||_F, so its RMS is lr RMS(W) whatever the
gradient: degree 0 (scale-invariant), and lr = (stored update) - (stored weight scale), not (stored update) -
entry(gradient). ``entry`` is per unit of s (0 normalised, the inner's otherwise) and `Chain.lr` subtracts the weight's
stored scale (`weight_scale`). A multiplier alpha scales the stored weight and the stored update alike, so a normalised
step's lr does not depend on it.

The clamp's bounds are scales compared with RMS(W), so they must track it: they are executed in units of RMS(W_1). An
absolute bound (LAMB's gamma_l / gamma_u on ||W||_F, Adafactor's eps2 = 1e-3 on RMS(W)) binds once the weight's scale
passes it as the model grows, and the step stops being relative.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

from .assumptions import Stated
from .calculus import Chain, Elementwise, Identity, MemoryClass, Transform, _composed_memory_class
from .exponents import ONE

RELATIVE_WEIGHT_SCALE = Stated(
    "relative step weight scale",
    "A weight-relative step's weight keeps its init's scale while it trains (update <= init on every axis) and moves "
    "slowly against the optimizer's memory, so RMS(W) in the step is a deterministic lr factor in the width, batch and "
    "duration rules. Decoupled decay theta (1 - lr wd) acts before the step, not inside the normalised direction "
    "(LAMB's r + lambda x, 1904.00962 Algorithm 2; LARS's g + beta w, 1708.03888 Algorithm 1), whose direction is "
    "gradient-scale-invariant only at zero decay; here it is at any decay. A step proportional to ||W|| "
    "grows ||W||^2 as decay shrinks it, both in proportion to ||W||^2, so the `weight_decay_equilibrium` radius is "
    "neutral, not restoring: only the clamp holds the norm.")


def weight_scale(r, alpha):
    """The stored weight's trained scale a weight-relative step is a multiple of: its init's (``r.sigma - alpha``), or
    `Undetermined` where it has none the step can start from."""
    from .sde import Undetermined
    if r.sigma is None:
        # its first steps are lr x floor: only their product is fixed, and the floor is executed relative to the init
        return Undetermined("weight-relative step from a zero init: only lr x floor is fixed")
    if not r.mu.le(r.sigma):
        # the step grows the weight geometrically, so it reaches its trained scale in a width-dependent number of steps
        return Undetermined(f"weight-relative step on a weight outgrowing its init (update {r.mu} > init {r.sigma})")
    return r.sigma - alpha


@dataclass(frozen=True)
class Relative(Transform):
    """Weight-relative step over ``inner`` (see module docstring). ``floor`` / ``ceiling``: the clamp on RMS(W), in
    units of RMS(W_1). Normalised, it normalises after the inner's momentum filter, so it imposes fixed memory on the
    inner (declare it: `Elementwise(memory_class="fixed")`); its batch/duration factors are then the underived
    post-filter ones. Structure, rank cap, eps, momentum filter and correlation map are the inner's: a positive scalar
    per tensor changes neither a step's direction nor its action ratio. Vectors run the same step over the inner's
    vector rule (LAMB and LARS rescale every layer)."""
    inner: Transform
    normalised: bool = True
    floor: float = 0.0
    ceiling: float = math.inf
    weight_relative = True
    entrywise = False           # RMS(W) and the normalisation couple the entries

    def __post_init__(self):
        if not (0 <= self.floor <= self.ceiling and self.ceiling > 0):
            raise ValueError(f"transform {self.name}: clamp [{self.floor}, {self.ceiling}] is not 0 <= floor <= "
                             "ceiling, ceiling > 0")
        self.memory_class           # incompatible memories fail at construction

    @property
    def name(self):
        return f"{self.inner.name}_{'trust' if self.normalised else 'relative'}"

    @classmethod
    def variants(cls):
        return (cls(Elementwise(memory_class=MemoryClass.FIXED)), cls(Identity(memory_class=MemoryClass.FIXED)),
                cls(Elementwise(), normalised=False))

    @property
    def memory_class(self):
        return _composed_memory_class(self.name, self.inner, *((MemoryClass.FIXED,) if self.normalised else ()))

    @property
    def executable(self):
        return self.inner.executable

    @property
    def assumes(self):
        return self.inner.assumes + (RELATIVE_WEIGHT_SCALE,)

    def assumptions_for(self, first_update):
        return self.inner.assumptions_for(first_update) + (RELATIVE_WEIGHT_SCALE,)

    @property
    def normalises_after_filter(self):
        return self.normalised or self.inner.normalises_after_filter

    @property
    def second_moment_normalised(self):
        return self.inner.second_moment_normalised and not self.normalised

    @property
    def output_homogeneity(self):
        return (0, 0) if self.normalised else self.inner.output_homogeneity

    @property
    def damping_homogeneity(self):
        return self.inner.damping_homogeneity

    @property
    def stationary_response_degree(self):
        return None if self.normalised else self.inner.stationary_response_degree

    @property
    def null_from_start(self):
        return self.inner.null_from_start

    @property
    def structure(self):
        return self.inner.structure

    @property
    def cap(self):
        return self.inner.cap

    @property
    def spectral(self):
        return self.inner.spectral

    def entry(self, g, fi, fo):
        return ONE if self.normalised else self.inner.entry(g, fi, fo)

    def eps(self, g, fi, fo):
        return self.inner.eps(g, fi, fo)

    def below_damping_degree(self):
        inner = self.inner.below_damping_degree()
        return 0 if self.normalised and inner is not None else inner

    def vectors(self):
        return dataclasses.replace(self, inner=self.inner.vectors())

    def transposed(self):
        return dataclasses.replace(self, inner=self.inner.transposed())

    def resolved(self, geometry):
        return dataclasses.replace(self, inner=self.inner.resolved(geometry))

    def full_rank(self):
        return dataclasses.replace(self, inner=self.inner.full_rank())

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        import torch

        if weight is None:
            raise ValueError(f"transform {self.name}: a weight-relative step needs the weight it updates")
        rms = weight.pow(2).mean().sqrt()
        if "weight_rms" not in state:
            if rms == 0:
                raise ValueError(f"transform {self.name}: zero weight at its first step has no scale to step relative to")
            state["weight_rms"] = rms
        scale = torch.clamp(rms, self.floor * state["weight_rms"], self.ceiling * state["weight_rms"])
        u = self.inner.execute(g, state, t, betas, eps, weight=weight)
        if not self.normalised:
            return u * scale
        size = u.pow(2).mean().sqrt()
        return u * (scale / size) if size > 0 else u        # a zero step has no direction to rescale

    def action_ratio(self, law):
        return self.inner.action_ratio(law)

    def momentum_filter(self, betas):
        return self.inner.momentum_filter(betas)

    def correlation_map(self, rows, cols):
        # the walk takes unit steps (`walk.py`), invisible to a positive per-tensor rescaling: exactly the inner's
        return self.inner.correlation_map(rows, cols)

    def early_steps(self, betas):
        return self.inner.early_steps(betas)

    def null_map_sampler(self):
        return self.inner.null_map_sampler()


LAMB = Chain(Relative(Elementwise(memory_class=MemoryClass.FIXED)), "lamb")
LARS = Chain(Relative(Identity(memory_class=MemoryClass.FIXED)), "lars")

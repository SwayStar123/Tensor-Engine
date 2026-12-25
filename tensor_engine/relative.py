"""Weight-relative steps: a multiple of the parameter's own scale (LAMB, LARS, Adafactor's relative step).

`Relative(inner, normalised)`: Q'(G) = s Q(G) / RMS(Q(G)), a per-tensor trust ratio after the inner's filter (LAMB over
Adam, LARS over heavy-ball SGD as 1904.00962 Alg. 1 restates it; 1708.03888 Alg. 1's ratio of the raw gradient is not
covered), or s Q(G) (Adafactor's relative step size, 1804.04235 Alg. 4); s = RMS(W) clamped to [floor, ceiling] x
RMS(W_1), W_1 the weight at its first step. A trust-ratio step has RMS lr RMS(W) whatever the gradient (degree 0):
lr = stored update - stored weight scale (`calculus._weight_scale`), ``entry`` per unit of s, so a multiplier (scaling
both) leaves it. `started_matrices(chain)` takes the step only where it can start (matrices with a nonzero init).

The clamp is executed in units of RMS(W_1) to track RMS(W); an absolute bound (LAMB's gamma_l / gamma_u on ||W||_F,
Adafactor's eps2 = 1e-3) binds once the weight's scale passes it as the model grows.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

from .assumptions import Stated
from .calculus import Assignment, Chain, Elementwise, Identity, MemoryClass, Wrapper, _inner, scaled_l2
from .exponents import ONE
from .grades import Formed, Grade, Norm, State
from .working_precision import working_dtype
from .errors import FirstStepRefused, UnsupportedMeasurementError

RELATIVE_WEIGHT_SCALE = Stated(
    "relative step weight scale",
    "A weight-relative step's weight keeps its init's scale while it trains (update <= init on every axis) and moves "
    "slowly against the optimizer's memory, so RMS(W) is a deterministic lr factor in the width, batch and duration "
    "rules; the inner's filter, correlation map and action ratio carry over as RMS(Q(G_t)) concentrates (large "
    "tensors). Decay is decoupled, before the step (LAMB and LARS put it inside the direction). A step proportional "
    "to ||W|| grows ||W||^2 as decay shrinks it, both in proportion to ||W||^2, so no radius is restoring: decay takes "
    "the init reading of `weight_decay_equilibrium` (lr wd = lr^2) whatever the radius asked.")


@dataclass(frozen=True)
class Relative(Wrapper):
    """Weight-relative step over ``inner`` (see module docstring). ``floor`` / ``ceiling``: the clamp on RMS(W), in
    units of RMS(W_1). Normalised, its batch/duration schedule is the inner's at the lr whose step RMS is
    its own (`sde.TRUST_RATIO_SCHEDULE`), on the inner's declared memory. The rest is the inner's: a positive scalar per tensor changes neither a step's direction nor its action
    ratio. Vectors run the same step over the inner's vector rule (LAMB and LARS rescale every layer)."""
    normalised: bool = True
    floor: float = 0.0
    ceiling: float = math.inf
    weight_relative = True
    entrywise = False           # RMS(W) and the normalisation couple the entries
    own_assumptions = (RELATIVE_WEIGHT_SCALE,)
    scalar_multiple = True
    covariant = _inner("covariant")     # its clamp is in units of RMS(W_1)

    @property
    def scalar_reads_step(self):
        return self.normalised      # the trust ratio divides by RMS(Q(G))

    def __post_init__(self):
        super().__post_init__()
        if not (0 <= self.floor <= self.ceiling and self.ceiling > 0):
            raise ValueError(f"transform {self.name}: clamp [{self.floor}, {self.ceiling}] is not 0 <= floor <= "
                             "ceiling, ceiling > 0")
        if self.inner.weight_relative and not self.normalised:
            raise ValueError(f"transform {self.name}: a relative step over a weight-relative one scales by RMS(W) "
                             "twice")

    @property
    def step_size_fixed(self):
        return self.normalised or self.inner.step_size_fixed    # the trust ratio sets RMS(step) = s

    @property
    def clip_premise(self):
        return None if self.normalised else self.inner.clip_premise     # normalised: the RMS is divided out

    @property
    def name(self):
        return f"{self.inner.name}_{'trust' if self.normalised else 'relative'}"

    @classmethod
    def reads(cls, law):
        """The trust ratio ||W||_F Q / ||Q||_F (RMS(W) Q / RMS(Q)) over the one transform that reads Q's law."""
        from .calculus import transform_classes
        from .step_law import Read
        inner = law.trust_ratio()
        if inner is None:
            return None
        reads = [read for other in transform_classes()
                 if other is not cls and "reads" in vars(other) and (read := other.reads(inner)) is not None]
        if len(reads) != 1:
            return None
        return Read(cls(reads[0].transform), reads[0].betas, reads[0].eps)

    @property
    def trust_ratio_of(self):
        return self.inner if self.normalised else None

    @classmethod
    def variants(cls):
        from .update_norms import Clipped     # Adafactor's own update (Alg. 4) under its relative step size
        return (cls(Elementwise(memory_class=MemoryClass.FIXED)), cls(Identity(memory_class=MemoryClass.FIXED)),
                cls(Clipped(), normalised=False))

    @property
    def normalises_after_filter(self):
        return self.normalised or self.inner.normalises_after_filter

    @property
    def linear(self):
        return not self.normalised and self.inner.linear     # s is the weight's, no function of the gradient

    @property
    def second_moment_sized(self):
        # The trust ratio divides out the inner step's size, while keeping its state.
        return self.inner.second_moment_sized and not self.normalised

    @functools.cached_property
    def output(self):
        """s Q / RMS(Q) or s Q, s = clamp(RMS(W)) in units of RMS(W_1): the weight's grade."""
        inner = self.inner.output
        scale = State("RMS(W)", Grade(weight=1))
        return scale * inner / Norm(inner, "RMS(Q)", whole=True) if self.normalised else scale * inner

    @property
    def centred_response(self):
        return not self.normalised and self.inner.centred_response

    def entry(self, g, fi, fo):
        return ONE if self.normalised else self.inner.entry(g, fi, fo)

    def below_damping_degree(self):
        inner = self.inner.below_damping_degree()
        return 0 if self.normalised and inner is not None else inner

    def full_rank_rms(self, rows, cols):
        # per unit of s, as ``entry``: the trust ratio's RMS is s whatever the inner's step
        return 1.0 if self.normalised else self.inner.full_rank_rms(rows, cols)

    def first_step(self, law, betas):
        """The inner's first step Q times s = RMS(W_1) clamp(1, floor, ceiling), W_1 the init (a first step from it takes
        no decay, `step_constants`), whose RMS is read as the law's stored init std (E RMS(W_1)^2 = std^2, which
        RMS(W_1) concentrates at); normalised, over RMS(Q) = ||Q||_F / sqrt(numel) read on the inner's expected size
        (exact where it is fixed, as the sign step's sqrt(nonzero); else the ratio of expectations, as
        `UnitRMS(by="actual")`). A vector's law carries no init scale, and a zero weight has none to step relative to."""
        from .step_constants import StepResponse
        if law.stored_std <= 0:
            raise FirstStepRefused(f"first-step coefficients of transform {self.name}: no init scale in the "
                                   f"gradient law ({'a zero init' if law.matrix else 'a vector parameter'})")
        inner = self.inner.first_step(law, betas)
        factor = law.stored_std * min(max(1.0, self.floor), self.ceiling)
        if self.normalised:
            factor *= math.sqrt(law.numel) / inner.fro if inner.fro > 0 else 0.0
        return StepResponse(factor * inner.gain, factor * inner.fro)

    def unit_ball(self):
        """None: s Q / RMS(Q) is the LMO of a ball whose radius is the weight's own scale s (LARS: a Frobenius ball),
        which no `UnitBall` (a radius fixed by the shape) holds; over Adam, a preconditioner's step."""
        return None

    def execute(self, g, state, t, betas, eps, *, weight=None):
        import torch

        if weight is None:
            raise ValueError(f"transform {self.name}: a weight-relative step needs the weight it updates")
        rms = scaled_l2(weight.to(working_dtype(Formed.FLOAT32, weight.dtype)), mean=True)[1].reshape(())
        if "weight_rms" not in state:
            if rms == 0:
                raise UnsupportedMeasurementError(f"transform {self.name}: zero weight at its first step has no scale "
                                                  "to step relative to")
            state["weight_rms"] = rms
        scale = torch.clamp(rms, self.floor * state["weight_rms"], self.ceiling * state["weight_rms"])
        u = self._inner_step(g, state, t, betas, eps, weight)
        if not self.normalised:
            return u * scale
        return scaled_l2(u, mean=True)[0] * scale       # a zero step stays zero (no host sync)


# Both papers put their decay inside the normalised direction; here decay is decoupled and acts before the step (which
# reads RMS(W) after the decay factor), so these are the papers' optimizers at zero decay.
LAMB = Chain(Relative(Elementwise(memory_class=MemoryClass.FIXED)), "lamb")       # 1904.00962 Algorithm 2
# 1904.00962 Algorithm 1's restatement of LARS (ratio after the momentum filter), not 1708.03888 Algorithm 1 (local lr of
# the raw gradient, then momentum), which is not covered
LARS = Chain(Relative(Identity(memory_class=MemoryClass.FIXED)), "lars")


def started_matrices(chain: Chain) -> Assignment:
    """``chain``'s weight-relative step on the matrices it can start from (a nonzero init); vectors and zero-initialised
    matrices run its inner transform. A choice, not the papers' (their TeX rescales every layer and is silent on a zero
    weight), as implementations commonly make it."""
    inner = Chain(chain.transform.inner)
    return Assignment([(lambda param, geometry: param.is_matrix and not param.zero_init, chain, None),
                       (lambda param, geometry: True, inner, None)], f"{chain.name}_matrices")

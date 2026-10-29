"""Transforms that change the linear filter applied to the gradient sequence (`linear_filter.Filter`).

* `AdEMAMix`: Adam whose numerator adds a slow EMA (Pagliardini et al. 2024): its filter is a sum of two geometric
  tails, its exponents Adam's.
* `Corrected`: MARS's gradient correction (Yuan et al. 2024) on any inner transform: a two-tap prefilter of the
  gradient sequence, composed with the inner's filter; its exponents are the inner's.

Registered with `calculus` on import (`Transform.__init_subclass__`).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

from .assumptions import Stated, Structure
from .calculus import Chain, Elementwise, MemoryClass, Transform, _bias_correction, _linear_map
from .exponents import ONE
from .linear_filter import Filter

ADEMAMIX_CLOCK = Stated(
    "ademamix slow clock",
    "The slow EMA is a first-moment filter on the declared memory class's first-moment clock: 1 - beta3 = "
    "(1 - beta1) / memory with memory O(1) (slow: both ~ B/D; hybrid, fixed: O(1)), alpha is O(1), and the alpha / "
    "beta3 warmup spans a fixed fraction of the steps; the numerator's moment scales are then Adam's in every class.")
ADEMAMIX_SLOW_BOUND = Stated(
    "ademamix slow-moment bound",
    "Entries are O(1) by degree-0 homogeneity (the numerator is linear in the gradients, sqrt(v) + eps of degree 1) "
    "provided the slow part alpha |m2| / sqrt(v_hat) stays O(1). At step t it is at most alpha (1 - beta3) "
    "sqrt((1 - beta2^t) / (1 - beta2)) sum_{k<t} (beta3 / sqrt(beta2))^k, a bound uniform in t only if "
    "beta3^2 < beta2; the paper's (beta2, beta3) = (0.999, 0.9999) is not, so a gradient v has forgotten and m2 has "
    "not can make a step arbitrarily large.")
MARS_APPROXIMATE = Stated(
    "mars approximate correction",
    "The executed correction is MARS-approx's, c_t = g_t + gain (g_t - g_{t-1}) (g_0 = 0): a two-tap prefilter with "
    "O(1) gain at every scale and taps summing to 1, so the inner transform's exponents hold on c_t (white gradient "
    "noise gains the constant factor (1 + gain)^2 + gain^2 in power), and the paper's gamma = gain (1 - beta1) / "
    "beta1 scales as 1 - beta1. Not executed: the exact form (a second gradient at the previous weights on the current "
    "batch) and the clip of ||c_t||_2 at the absolute threshold 1 (a norm over all parameters, which would have to "
    "track that norm's scale).")


@dataclass(frozen=True)
class AdEMAMix(Transform):
    """(m1 / (1 - beta1^t) + alpha m2) / (sqrt(v / (1 - beta2^t)) + eps) with Adam's m1 and v and the uncorrected slow
    EMA m2 <- beta3 m2 + (1 - beta3) g. ``memory``: the slow EMA's memory in units of the fast one's, 1 - beta3 =
    (1 - beta1) / memory, so beta3 runs on the first-moment clock (`ADEMAMIX_CLOCK`; the paper's beta3 = 0.9999 at
    beta1 = 0.9 is 1000). ``warmup``: the paper's T_alpha = T_beta3 in steps (0: none; `mixture`). Exponents and
    vectors are Adam's."""
    alpha: float = 5.0
    memory: float = 1000.0
    warmup: int = 0
    memory_class: MemoryClass = MemoryClass.SLOW
    executable = True
    entrywise = True
    structure = Structure.SIGN
    second_moment_normalised = True
    output_homogeneity = (1, -1)
    damping_homogeneity = (0, 1)
    stationary_response_degree = 0

    def __post_init__(self):
        try:
            object.__setattr__(self, "memory_class", MemoryClass(self.memory_class))
        except ValueError:
            raise ValueError(f"transform {self.name}: unknown memory class {self.memory_class!r}") from None
        if self.memory < 1 or self.warmup < 0:
            raise ValueError(f"AdEMAMix memory {self.memory} (>= 1: the slow EMA) and warmup {self.warmup} (>= 0)")

    @property
    def name(self):
        return "ademamix"

    @classmethod
    def variants(cls):
        return (cls(),)

    @property
    def _adam(self) -> Elementwise:
        return Elementwise(memory_class=self.memory_class)

    @property
    def assumes(self):
        return self._adam.assumes + (ADEMAMIX_CLOCK, ADEMAMIX_SLOW_BOUND)

    def assumptions_for(self, first_update):
        return self._adam.assumptions_for(first_update) + (ADEMAMIX_CLOCK, ADEMAMIX_SLOW_BOUND)

    def entry(self, g, fi, fo):
        return ONE          # degree 0: the numerator is linear in the gradients, sqrt(v) + eps of degree 1

    def eps(self, g, fi, fo):
        return self._adam.eps(g, fi, fo)        # added to Adam's sqrt(v_hat)

    def below_damping_degree(self):
        return 1

    def vectors(self):
        return self

    def action_ratio(self, law):
        return self._adam.action_ratio(law)

    def mixture(self, t: int, beta1: float) -> tuple[float, float]:
        """(alpha_t, beta3_t) at step t: the paper's schedulers over ``warmup`` steps, alpha_t = alpha min(t / T, 1)
        and beta3_t = min(exp(ln b1 ln b3 / ((1 - t/T) ln b3 + (t/T) ln b1)), b3) (its half-life linear in t from
        beta1's); past the warmup, alpha and beta3 = 1 - (1 - beta1) / memory."""
        beta3 = 1 - (1 - beta1) / self.memory
        if t >= self.warmup:
            return self.alpha, beta3
        if beta1 <= 0:
            raise ValueError("the beta3 warmup starts at beta1 > 0")
        mu = t / self.warmup
        start, end = math.log(beta1), math.log(beta3)
        return self.alpha * mu, min(math.exp(start * end / ((1 - mu) * end + mu * start)), beta3)

    def execute(self, g, state, t, betas, eps):
        import torch

        b1, b2 = betas
        alpha, b3 = self.mixture(t, b1)
        if "m" not in state:
            state["m"] = torch.zeros_like(g)
            state["slow"] = torch.zeros_like(g)
            state["v"] = torch.zeros_like(g)
        state["m"].mul_(b1).add_(g, alpha=1 - b1)
        state["slow"].mul_(b3).add_(g, alpha=1 - b3)
        state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
        m_correction = _bias_correction(state, "m", b1)
        v_correction = _bias_correction(state, "v", b2)
        return (state["m"] / m_correction + alpha * state["slow"]) / ((state["v"] / v_correction).sqrt() + eps)

    def momentum_filter(self, betas):
        alpha, b3 = self.mixture(self.warmup, betas[0])     # stationary: past the warmup
        return Filter.ema(betas[0]) + Filter.ema(b3).scaled(alpha)

    def correlation_map(self, rows, cols):
        return _linear_map(rows, cols)


@dataclass(frozen=True)
class Corrected(Transform):
    """The inner transform run on MARS-approx's corrected gradient c_t = (1 + gain) g_t - gain g_{t-1}: its filter is
    the inner's convolved with (1 + gain, -gain), every exponent the inner's (`MARS_APPROXIMATE`). MARS-AdamW is
    Corrected(Elementwise()) (its second moment is of c_t too), MARS-Lion Corrected(Elementwise(damped=False)) at
    betas (beta1, beta1). ``gain``: the paper's gamma beta1 / (1 - beta1), here its gamma = 0.025 at beta1 = 0.95."""
    inner: Transform = Elementwise()
    gain: float = 0.475

    @property
    def name(self):
        return f"mars_{self.inner.name}"

    @classmethod
    def variants(cls):
        return (cls(),)

    @property
    def executable(self):
        return self.inner.executable

    @property
    def entrywise(self):
        return self.inner.entrywise

    @property
    def memory_class(self):
        return self.inner.memory_class

    @property
    def normalises_after_filter(self):
        return self.inner.normalises_after_filter

    @property
    def second_moment_normalised(self):
        return self.inner.second_moment_normalised

    @property
    def output_homogeneity(self):
        return self.inner.output_homogeneity

    @property
    def damping_homogeneity(self):
        return self.inner.damping_homogeneity

    @property
    def stationary_response_degree(self):
        return self.inner.stationary_response_degree

    @property
    def structure(self):
        return self.inner.structure

    @property
    def cap(self):
        return self.inner.cap

    @property
    def spectral(self):
        return self.inner.spectral

    @property
    def assumes(self):
        return self.inner.assumes + (MARS_APPROXIMATE,)

    def assumptions_for(self, first_update):
        return self.inner.assumptions_for(first_update) + (MARS_APPROXIMATE,)

    def entry(self, g, fi, fo):
        return self.inner.entry(g, fi, fo)      # c_t's entries have the gradient's exponent: O(1) taps

    def eps(self, g, fi, fo):
        return self.inner.eps(g, fi, fo)

    def below_damping_degree(self):
        return self.inner.below_damping_degree()

    def vectors(self):
        return dataclasses.replace(self, inner=self.inner.vectors())

    def transposed(self):
        return dataclasses.replace(self, inner=self.inner.transposed())

    def resolved(self, geometry):
        return dataclasses.replace(self, inner=self.inner.resolved(geometry))

    def action_ratio(self, law):
        return self.inner.action_ratio(law)

    def execute(self, g, state, t, betas, eps):
        self._executed()
        previous = state.get("previous")
        corrected = (1 + self.gain) * g if previous is None else (1 + self.gain) * g - self.gain * previous
        state["previous"] = g.clone()
        return self.inner.execute(corrected, state.setdefault("inner", {}), t, betas, eps)

    def momentum_filter(self, betas):
        return self.inner.momentum_filter(betas).convolved((1 + self.gain, -self.gain))

    def correlation_map(self, rows, cols):
        return self.inner.correlation_map(rows, cols)

    def null_map_sampler(self):
        return self.inner.null_map_sampler()


ADEMAMIX = Chain(AdEMAMix(), "ademamix")
MARS = Chain(Corrected(), "mars")

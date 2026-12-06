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

from .assumptions import Stated
from .calculus import Chain, Elementwise, Momentum, Orthogonal, Transform, Wrapper, _inner
from .linear_filter import Filter, Part

ADEMAMIX_CLOCK = Stated(
    "ademamix slow clock",
    "The slow EMA is a first-moment filter on the declared memory class's first-moment clock: 1 - beta3 = "
    "(1 - beta1) / memory with memory O(1) (slow: both ~ B/D; hybrid, fixed: O(1)), alpha is O(1), and the alpha / "
    "beta3 warmup spans a fixed fraction of the steps; the numerator's moment scales are then Adam's in every class.")
ADEMAMIX_SLOW_BOUND = Stated(
    "ademamix slow-moment bound",
    "Entries are O(1) (degree 0) provided alpha |m2| / (sqrt(v_hat) + eps) stays O(1) for the gradients training "
    "produces (carried for alpha > 0; alpha = 0 is Adam's step). For the per-entry second moment "
    "(`Elementwise.moment` entry) at fixed betas with 0 < beta2 < 1, the unmultiplied slow term "
    "|m2| / (sqrt(v_hat) + eps) is bounded uniformly over time and every gradient history iff beta3^2 < beta2 "
    "(`ademamix_slow_moment`; for eps > 0 on the executed step, whose 0 / 0 at eps = 0 and a zero state is nan, the "
    "Lean division being total), which the paper's (0.9, 0.999, 0.9999) breaks. Outside that domain nothing is "
    "claimed: beta2 = 0 (v_hat = g^2, so the slow term m2 / (|g| + eps) is g / (|g| + eps), bounded, "
    "only at beta3 = 0; at beta3 > 0 a spike's m2 outlives it over a divisor eps, unbounded) and the factored and block estimators "
    "(whose denominator at an entry reads other entries' history: beta3^2 < beta2 does not bound the slow term) are "
    "stated, not decided. On a slow clock the bound's constant grows as the gaps shrink, Adam's too "
    "(`ADEMAMIX_CLOCK`).",
    special_cases=("ademamix_slow_moment",),
)
MARS_APPROXIMATE = Stated(
    "mars approximate correction",
    "Executed: MARS-approx's c_t = g_t + gain (g_t - g_{t-1}), c_1 = g_1 (x_1 = x_0, mars main.tex:460); from step 2 "
    "a two-tap prefilter, O(1) gain, taps summing to 1: the inner's exponents hold on c_t (white noise gains (1 + "
    "gain)^2 + gain^2 in power), gamma = gain (1 - beta1) / beta1 ~ 1 - beta1. Not executed: the exact form (a second "
    "gradient at the previous weights) and the clip of ||c_t||_2 at an absolute 1 (a norm over all parameters, whose "
    "scale it would have to track). MARS-Lion is the paper's box only at group betas (beta1, beta1).")


@dataclass(frozen=True)
class AdEMAMix(Wrapper):
    """(m_hat + alpha m2) / (sqrt(v_hat) + eps): the inner step, a numerator linear in g over its divisor
    (`Transform.numerator_linear`, its `moments`), with the uncorrected slow EMA m2 <- beta3 m2 + (1 - beta3) g added
    to its numerator. ``memory``: the slow EMA's memory in units of the
    fast one's, 1 - beta3 = (1 - beta1) / memory, so beta3 runs on the first-moment clock (`ADEMAMIX_CLOCK`; the
    paper's beta3 = 0.9999 at beta1 = 0.9 is 1000). ``warmup``: the paper's T_alpha = T_beta3 in steps (0: none;
    `mixture`). The numerator stays linear in the gradients, so the rest is the inner's."""
    inner: Transform = Elementwise()
    alpha: float = 5.0
    memory: float = 1000.0
    warmup: int = 0

    @property
    def own_assumptions(self):
        return (ADEMAMIX_CLOCK, ADEMAMIX_SLOW_BOUND) if self.alpha > 0 else ()   # alpha = 0: Adam's step, no slow term

    covariant = _inner("covariant")     # its numerator stays linear in the gradients
    numerator_linear = True

    def __post_init__(self):
        if not self.inner.numerator_linear:
            raise ValueError(f"AdEMAMix over {self.inner.name}: the slow EMA is added to a numerator linear in g")
        if self.memory < 1 or self.warmup < 0 or self.alpha < 0:
            raise ValueError(f"AdEMAMix memory {self.memory} (>= 1: the slow EMA), warmup {self.warmup} (>= 0) and "
                             f"alpha {self.alpha} (>= 0: the slow EMA adds to the numerator)")
        super().__post_init__()

    @property
    def name(self):
        return f"ademamix_{self.inner.name}"

    @property
    def row_blocks(self):
        return self.inner.row_blocks  # a numerator linear in each entry's own gradients

    @classmethod
    def variants(cls):
        return (cls(),)

    def mixture(self, t: int, beta1: float) -> tuple[float, float]:
        """(alpha_t, beta3_t) at step t: the paper's schedulers over ``warmup`` steps, alpha_t = alpha min(t / T, 1)
        and beta3_t = min(exp(ln b1 ln b3 / ((1 - t/T) ln b3 + (t/T) ln b1)), b3) (its half-life linear in t from
        beta1's); past the warmup, alpha and beta3 = 1 - (1 - beta1) / memory. At alpha = 0 the slow term is unused
        and there is no warmup to run."""
        beta3 = 1 - (1 - beta1) / self.memory
        if t >= self.warmup or self.alpha == 0:
            return self.alpha, beta3
        if beta1 <= 0:
            raise ValueError("the beta3 warmup starts at beta1 > 0")
        mu = t / self.warmup
        start, end = math.log(beta1), math.log(beta3)
        return self.alpha * mu, min(math.exp(start * end / ((1 - mu) * end + mu * start)), beta3)

    def unit_ball(self):
        """None: Adam's divisor, a preconditioner, not a norm."""
        return None

    def moments(self, g, state, betas, eps):
        """The inner's (numerator, divisor) with alpha_t times the slow EMA added to the numerator, at the step its
        state counts (`Elementwise.moments`'s bias-correction steps)."""
        import torch

        numerator, divisor = self.inner.moments(g, state.setdefault("inner", {}), betas, eps)
        state["slow_steps"] = state.get("slow_steps", 0) + 1
        alpha, b3 = self.mixture(state["slow_steps"], betas[0])
        if "slow" not in state:
            state["slow"] = torch.zeros_like(g)
        state["slow"].mul_(b3).add_(g, alpha=1 - b3)
        return numerator + alpha * state["slow"], divisor

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        numerator, divisor = self.moments(g, state, betas, eps)
        return numerator / divisor

    def stored_second_moment(self, state):
        return self.inner.stored_second_moment(state.get("inner", {}))

    def ratio_form(self, betas):
        """The inner's with the slow EMA's uncorrected part added to its numerator; None through a warmup, whose
        alpha_t and beta3_t move (no fixed filter)."""
        form = self.inner.ratio_form(betas)
        if form is None or (self.warmup and self.alpha):
            return None
        return dataclasses.replace(form, numerator=self.momentum_parts(betas))

    @property
    def one_use_direction(self):
        return self.inner.one_use_direction      # its first step is the inner's times 1 + alpha_1 (1 - beta3_1)

    @property
    def keeps_sign(self):
        return self.inner.keeps_sign             # (1 + alpha_1 (1 - beta3_1)) g over the inner's positive divisor

    def first_step(self, law, betas):
        """The bias-corrected fast numerator is g at t = 1 and the uncorrected slow one (1 - beta3_1) g: the inner's
        first step times 1 + alpha_1 (1 - beta3_1)."""
        from .step_constants import StepResponse
        alpha, beta3 = self.mixture(1, betas[0])
        inner = self.inner.first_step(law, betas)
        factor = 1 + alpha * (1 - beta3)
        return StepResponse(factor * inner.gain, factor * inner.fro)

    def momentum_parts(self, betas):
        alpha, b3 = self.mixture(self.warmup, betas[0])     # stationary: past the warmup
        slow = (Part(Filter.ema(b3).scaled(alpha)),) if alpha else ()      # uncorrected
        return self.inner.momentum_parts(betas) + slow


@dataclass(frozen=True)
class Corrected(Wrapper):
    """The inner transform run on MARS-approx's corrected gradient c_t = (1 + gain) g_t - gain g_{t-1} (c_1 = g_1): its
    stationary filter is the inner's convolved with (1 + gain, -gain), the rest the inner's (`MARS_APPROXIMATE`). The
    paper's three instances are its variants (`MARS`: Adam's second moment is of c_t too, `MARS_LION`,
    `MARS_SHAMPOO`). ``gain``: the paper's gamma beta1 / (1 - beta1), here its gamma = 0.025 at beta1 = 0.95 (every
    MARS model: GPT-2 main.tex:2175, CIFAR :1950)."""
    inner: Transform = Elementwise()
    gain: float = 0.475
    own_assumptions = (MARS_APPROXIMATE,)
    scalar_multiple = True      # the inner's map on its own input, the corrected gradient c_t
    covariant = _inner("covariant")     # c_t is linear in the gradients

    @property
    def name(self):
        return f"mars_{self.inner.name}"

    @property
    def linear(self):
        return self.inner.linear      # a linear prefilter of the inner's input

    @property
    def row_blocks(self):
        return self.inner.row_blocks  # c_t is entry by entry

    @classmethod
    def variants(cls):
        return (cls(), cls(Elementwise(damped=False)), cls(Orthogonal(form=Momentum.EMA)))

    def first_step(self, law, betas):
        return self.inner.first_step(law, betas)       # c_1 = g_1: the first step is uncorrected

    def _corrected(self, g, state):
        """c_t, updating ``state``'s previous gradient."""
        previous = state.get("previous")
        corrected = g if previous is None else (1 + self.gain) * g - self.gain * previous
        state["previous"] = g.clone()
        return corrected

    def execute(self, g, state, t, betas, eps, *, weight=None):
        return self._inner_step(self._corrected(g, state), state, t, betas, eps, weight)

    def unit_ball(self):
        """The inner's: the step is the inner's map on c_t."""
        return self.inner.unit_ball()

    @property
    def rules_read_lmo(self):
        return self.inner.rules_read_lmo

    @property
    def monotonicity(self):
        return self.inner.monotonicity      # the inner's map on c_t

    def filtered(self, g, state, betas):
        return super().filtered(self._corrected(g, state), state, betas)

    def momentum_parts(self, betas):
        prefilter = (1 + self.gain, -self.gain)
        return tuple(Part(part.filter.convolved(prefilter), part.corrected) for part in self.inner.momentum_parts(betas))

    def zero_state_term(self, betas):
        """c_1 = g_1 is the stationary c_1 minus gain g_1: gain times the inner's filter, plus the inner's own term."""
        term = self.inner.momentum_filter(betas).scaled(self.gain)
        inner = self.inner.zero_state_term(betas)
        return term if inner is None else term + inner


ADEMAMIX = Chain(AdEMAMix(), "ademamix")
MARS = Chain(Corrected(), "mars")                                         # MARS-AdamW (main.tex:455-473)
# MARS-Lion (main.tex:493-508): sign of the EMA of c_t, the Lion step run at betas (beta1, beta1): the paper's box only
# with those group betas (the group's to set)
MARS_LION = Chain(Corrected(Elementwise(damped=False)), "mars_lion")
# MARS-Shampoo (main.tex:578-591): U V^T of the EMA of c_t, no clip; Newton-Schulz as its SVD solver (:593-594)
MARS_SHAMPOO = Chain(Corrected(Orthogonal(form=Momentum.EMA)), "mars_shampoo")

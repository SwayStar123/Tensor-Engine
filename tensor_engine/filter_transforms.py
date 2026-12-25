"""Transforms that change the linear filter applied to the gradient sequence (`linear_filter.Filter`).

* `AdEMAMix`: Adam whose numerator adds a slow EMA (Pagliardini et al. 2024): its filter is a sum of two geometric
  tails, its exponents Adam's.
* `Corrected`: MARS's gradient correction (Yuan et al. 2024) on any inner transform: a two-tap prefilter of the
  gradient sequence, composed with the inner's filter; its exponents are the inner's.
* `ScheduledNesterov`: NAdam (Dozat 2016, torch.optim.NAdam): Adam whose numerator mixes g and its EMA under a
  step-indexed momentum schedule; its width exponents Adam's, on fixed memory.

Registered with `calculus` on import (`Transform.__init_subclass__`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .assumptions import Stated
from .calculus import (ADAM_RESPONSE_SCOPE, Chain, Elementwise, MemoryClass, Momentum, Orthogonal, ResponseScope,
                       StepForm, Transform, Wrapper, _inner)
from .claims import (ADAM_SDE_CENTRING, ADAM_SDE_CROSS_COVARIANCE, ADAM_SDE_INTEGRATED_COVARIANCE,
                     ADAM_SDE_MIXTURE_COVARIANCE_EFREE, ADAM_SDE_MIXTURE_EFREE, ADAM_SDE_MIXTURE_LINEAR_RESPONSE,
                     ADAM_SDE_MIXTURE_TIE, ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_SCALED_LINEAR_RESPONSE,
                     ADAM_SDE_SCALED_SUSCEPTIBILITY_BOUNDS, ADAM_SDE_SCALED_VAR_M_LOWER, ADAM_SDE_SUSCEPTIBILITY)
from .linear_filter import Filter

ADEMAMIX_CLOCK = Stated(
    "ademamix slow clock",
    "The slow EMA is a first-moment filter on the declared memory class's first-moment clock: 1 - beta3 = "
    "(1 - beta1) / memory with memory O(1) (slow: both ~ B/D; hybrid, fixed: O(1)), alpha is O(1), and the alpha / "
    "beta3 warmup spans a fixed fraction of the steps; the numerator's moment scales are then Adam's in every class.")
MARS_APPROXIMATE = Stated(
    "mars approximate correction",
    "Executed: MARS-approx's c_t = g_t + gain (g_t - g_{t-1}), c_1 = g_1 (x_1 = x_0, mars main.tex:460); from step 2 "
    "a two-tap prefilter, O(1) gain, taps summing to 1: the inner's exponents hold on c_t (white noise gains (1 + "
    "gain)^2 + gain^2 in power), gamma = gain (1 - beta1) / beta1 ~ 1 - beta1. Not executed: the exact form (a second "
    "gradient at the previous weights) and the clip of ||c_t||_2 at an absolute 1 (a norm over all parameters, whose "
    "scale it would have to track). MARS-Lion is the paper's box only at group betas (beta1, beta1).")


@dataclass(frozen=True)
class AdEMAMix(Wrapper):
    """(m_hat + alpha m2) / (sqrt(v_hat) + eps): the inner Adam-family step (`Elementwise.moments`) with the uncorrected
    slow EMA m2 <- beta3 m2 + (1 - beta3) g added to its numerator. ``memory``: the slow EMA's memory in units of the
    fast one's, 1 - beta3 = (1 - beta1) / memory, so beta3 runs on the first-moment clock (`ADEMAMIX_CLOCK`; the
    paper's beta3 = 0.9999 at beta1 = 0.9 is 1000). ``warmup``: the paper's T_alpha = T_beta3 in steps (0: none;
    `mixture`). The numerator stays linear in the gradients, so the rest is the inner's."""
    inner: Elementwise = Elementwise()
    alpha: float = 5.0
    memory: float = 1000.0
    warmup: int = 0

    @property
    def own_assumptions(self):
        return (ADEMAMIX_CLOCK,) if self.alpha > 0 else ()   # alpha = 0: Adam's step, no slow term

    covariant = _inner("covariant")     # its numerator stays linear in the gradients

    def step_bounds(self, betas):
        # one combined numerator (`step_bound`: never above the two terms' separate bounds summed)
        return ((self.momentum_filter(betas), self.inner.second_moment_filter(betas)),)

    def __post_init__(self):
        if not (isinstance(self.inner, Elementwise) and self.inner.damped):
            raise ValueError(f"AdEMAMix over {self.inner.name}: the slow EMA is added to an Adam-family numerator")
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

    def slow_beta(self, beta1: float) -> float:
        """beta3 past the warmup, as executed: 1 - (1 - beta1) / memory."""
        return 1 - (1 - beta1) / self.memory

    def mixture(self, t: int, beta1: float) -> tuple[float, float]:
        """(alpha_t, beta3_t) at step t: the paper's schedulers over ``warmup`` steps, alpha_t = alpha min(t / T, 1)
        and beta3_t = min(exp(ln b1 ln b3 / ((1 - t/T) ln b3 + (t/T) ln b1)), b3) (its half-life linear in t from
        beta1's); past the warmup, alpha and beta3 = 1 - (1 - beta1) / memory. At alpha = 0 the slow term is unused
        and there is no warmup to run."""
        beta3 = self.slow_beta(beta1)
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

    def step_map(self, law):
        """The inner's: its first step is the inner's times 1 + alpha_1 (1 - beta3_1) (`first_step`)."""
        return self.inner.step_map(law)

    def execute(self, g, state, t, betas, eps, *, weight=None):
        import torch

        self._executed()
        alpha, b3 = self.mixture(t, betas[0])
        numerator, divisor = self.inner.moments(g, state.setdefault("inner", {}), betas, eps)
        if "slow" not in state:
            state["slow"] = torch.zeros_like(g)
        state["slow"].mul_(b3).add_(g, alpha=1 - b3)
        return (numerator + alpha * state["slow"]) / divisor

    @property
    def centring_claims(self):
        # Adam's step at (beta1, beta2) plus alpha (1 - beta3^t) times Adam's at (beta3, beta2) (`adam_sde_mixture_tie`):
        # nonnegative rows of sum 1 + alpha (1 - beta3^t); a warmup's changing beta3 is not tied
        tied = self.inner.step_form is StepForm.ADAM and self.warmup == 0
        return (ADAM_SDE_MIXTURE_TIE, ADAM_SDE_CENTRING) if tied else ()

    @property
    def response_claims(self):
        if not self.centring_claims:
            return ()
        return self.centring_claims + (
            ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_SUSCEPTIBILITY, ADAM_SDE_SCALED_SUSCEPTIBILITY_BOUNDS,
            ADAM_SDE_SCALED_LINEAR_RESPONSE, ADAM_SDE_MIXTURE_LINEAR_RESPONSE, ADAM_SDE_MIXTURE_EFREE,
            ADAM_SDE_INTEGRATED_COVARIANCE, ADAM_SDE_MIXTURE_COVARIANCE_EFREE, ADAM_SDE_CROSS_COVARIANCE,
            ADAM_SDE_SCALED_VAR_M_LOWER)

    @property
    def response_scope(self):
        if not self.centring_claims:
            return None
        return ResponseScope(
            proved="at a frozen parameter with constant f, s over the window and eps = e s co-scaled with the noise: "
                   "centring; R'(0) = J with the scaled susceptibility's lower bound, its upper bound A/e (A = 1 + "
                   "alpha (1 - beta3^t), vacuous at the shipped e) and the e-free J <= (1 + alpha) sqrt(3 K1) from "
                   "step 3; the r^2 remainder, e-free for |r| <= 1 from step 7 ((1 + alpha)(K1 + 2 sqrt(2 K3)), "
                   "adam_sde_mixture_efree) and with 1/e^2 constants, linear in 1 + alpha, at steps 1-6 and for "
                   "|r| > 1; Var M_K >= K; the integrated covariance at r = 0, e-free as sqrt(Var S_K) <= (1 + alpha) "
                   "((3 K2)^(1/4) sqrt(6K) + 8/bmin^(3/2)) (adam_sde_mixture_covariance_efree), its two-sided bounds "
                   "keeping 1/e^2 and (sqrt 3 + e)^-2 constants (K1, K2, K3: the beta2 row's negative moments, "
                   "adam_sde_ema_neg_moment)",
            gaps="Paper proofs only (docs/research/adam_sde_theorem.md): the covariance for r != 0 near 0, the "
                 "Var M_K asymptotics beyond Var M_K >= K (D3 for the fast rows; the slow rows add at most alpha to "
                 "each W_k), the sharp (1 - beta2) log N regime (C5, C6). Not derived: the horizon increment's "
                 "exponents (adam_sde_limit_classes is Adam's rows, not the mixture's), the beta-clock exponents (no "
                 "claim derives 1 - beta ~ B/D; the frozen model is indifferent to the clocks, they come from the "
                 "memory class), the moving-parameter SDE limit, non-Gaussian innovations.",
            window=ADAM_RESPONSE_SCOPE.window,
            window_why="the remainder constants are uniform in t for beta2 > 0 (adam_sde_mixture_linear_response, "
                       "adam_sde_mixture_efree; the beta2 row alone sets the denominator), linear in 1 + alpha, with "
                       "no condition on beta1 or beta3",
            window_holds=ADAM_RESPONSE_SCOPE.window_holds)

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

    def momentum_filter(self, betas):
        alpha, b3 = self.mixture(self.warmup, betas[0])     # stationary: past the warmup
        return self.inner.momentum_filter(betas) + Filter.ema(b3).scaled(alpha)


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

    def momentum_filter(self, betas):
        return self.inner.momentum_filter(betas).convolved((1 + self.gain, -self.gain))

    def zero_state_term(self, betas):
        """c_1 = g_1 is the stationary c_1 minus gain g_1: gain times the inner's filter, plus the inner's own term."""
        term = self.inner.momentum_filter(betas).scaled(self.gain)
        inner = self.inner.zero_state_term(betas)
        return term if inner is None else term + inner


NADAM_DECAY = 0.004      # torch.optim.NAdam's default momentum_decay psi
NADAM_SCHEDULE = Stated(
    "nadam momentum schedule",
    "Executed: NAdam's [(1 - mu_t) / (1 - P_t) g + mu_{t+1} / (1 - P_{t+1}) m] / (sqrt(v_hat) + eps), mu_t = beta1 (1 "
    "- 0.96^(psi t) / 2), P_t = mu_1 ... mu_t, m Adam's uncorrected EMA (torch.optim.NAdam). The rules read the "
    "stationary step (P -> 0, mu -> beta1, or beta1 / 2 at psi = 0): (1 - mu) g + mu m. mu_t's transient spans "
    "~1 / (psi ln(1/0.96)) steps at any betas (psi alone sets it); m's uncorrected 1 - beta1^t start spans ~1 / (1 - "
    "beta1) steps, a fixed count only at a fixed beta1: the memory is fixed. Each executed weight lies between half and 1 / (1 - beta1) times the stationary one at lag k "
    ">= 1 (mu_{t+1} in [beta1 / 2, beta1], P_{t+1} <= beta1) and the g weight in [1 - beta1, 1 + beta1]: the "
    "Nesterov filter (1 + beta1, beta1^(k+1)) bounds it above, and a growing bound grows its step too.")


@dataclass(frozen=True)
class ScheduledNesterov(Wrapper):
    """NAdam: the inner Adam step's numerator replaced by (1 - mu_t) / (1 - P_t) g + mu_{t+1} / (1 - P_{t+1}) m under
    the schedule mu_t = beta1 (1 - 0.96^(psi t) / 2), ``decay`` psi (torch's momentum_decay; `NADAM_SCHEDULE`). Every
    weight is positive and at most the Nesterov filter's (1 + beta1 on g, beta1^(k + 1) at lag k): its step bound.
    Degree 0 with eps on sqrt(V): the inner's width exponents, on fixed memory."""
    inner: Elementwise = Elementwise(memory_class=MemoryClass.FIXED)
    decay: float = NADAM_DECAY
    imposed_memory = (MemoryClass.FIXED,)   # its transients are fixed in steps (`NADAM_SCHEDULE`)
    own_assumptions = (NADAM_SCHEDULE,)
    covariant = _inner("covariant")         # its numerator stays linear in the gradients

    def __post_init__(self):
        inner = self.inner
        if not (isinstance(inner, Elementwise) and inner.damped and inner.plain_step):
            raise ValueError(f"ScheduledNesterov over {inner.name}: NAdam's numerator replaces Adam's per-entry one")
        if self.decay < 0:
            raise ValueError(f"ScheduledNesterov decay {self.decay}: psi >= 0 (0 holds mu_t at beta1 / 2)")
        super().__post_init__()

    @property
    def name(self):
        return "nadam" if self.decay == NADAM_DECAY else f"nadam_decay{self.decay}"     # a non-default psi named

    @property
    def row_blocks(self):
        return self.inner.row_blocks

    @classmethod
    def variants(cls):
        return (cls(),)

    def mu(self, t: int, beta1):
        """mu_t, the momentum at step t."""
        return beta1 * (1 - 0.5 * 0.96 ** (t * self.decay))

    def step_map(self, law):
        return self.inner.step_map(law)     # its first step is the inner's times `first_step`'s factor

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        inner = state.setdefault("inner", {})
        _, divisor = self.inner.moments(g, inner, betas, eps)
        mu, following = self.mu(t, betas[0]), self.mu(t + 1, betas[0])
        product = state["product"] = state.get("product", 1.0) * mu
        return ((1 - mu) / (1 - product) * g + following / (1 - product * following) * inner["m"]) / divisor

    @classmethod
    def reads(cls, law):
        """[(1 - mu_t) / (1 - P_t) g + mu_{t+1} / (1 - P_t mu_{t+1}) m] / (sqrt(v_hat) + eps) over Adam's EMAs and the
        per-tensor product P_t = P_{t-1} mu_t from mu_1 (`execute`), at the decay psi its schedule `mu` runs on."""
        from types import SimpleNamespace
        from .step_law import Read, lift, root
        products = [s for s in law.states.values() if not s.entry and s.new != law.t]
        if (read := Elementwise.adam_moments(law)) is None or read[2] is not read[1] or len(products) != 1:
            return None
        (m, v, b1, b2), (product,), t = (*read[:2], *read[3:]), products, law.t
        for decay in [*(e for e, _ in law.settings.values()), lift(0)]:
            def mu(at):
                return cls.mu(SimpleNamespace(decay=decay), at, b1)
            if not (law.same(product.next, product.old * mu(law.states_count + 1)) and law.same(product.first, mu(1))):
                continue
            numerator = (1 - mu(t)) / (1 - product.new) * law.g + mu(t + 1) / (1 - product.new * mu(t + 1)) * m.new
            eps = law.bound(lambda eps: numerator / (root(v.new / (1 - b2 ** t)) + eps))
            if eps is not None:
                return Read(cls(decay=float(law.value(decay))), (b1, b2), eps)
        return None

    def first_step(self, law, betas):
        """m_1 = (1 - beta1) g and P_1 = mu_1: the inner's first step times 1 + mu_2 (1 - beta1) / (1 - mu_1 mu_2)."""
        from .step_constants import StepResponse
        mu, following = self.mu(1, betas[0]), self.mu(2, betas[0])
        inner = self.inner.first_step(law, betas)
        factor = 1 + following * (1 - betas[0]) / (1 - mu * following)
        return StepResponse(factor * inner.gain, factor * inner.fro)

    def momentum_filter(self, betas):
        """The stationary numerator (1 - mu) g + mu m, mu = beta1 (beta1 / 2 at psi = 0), m the EMA of beta1."""
        mu = betas[0] if self.decay else betas[0] / 2
        return Filter.geometric(1 - mu + mu * (1 - betas[0]), mu * (1 - betas[0]), betas[0])

    def step_bounds(self, betas):
        return ((Momentum.NESTEROV.filter(betas[0]), self.inner.second_moment_filter(betas)),)


ADEMAMIX = Chain(AdEMAMix(), "ademamix")
MARS = Chain(Corrected(), "mars")                                         # MARS-AdamW (main.tex:455-473)
# MARS-Lion (main.tex:493-508): sign of the EMA of c_t, the Lion step run at betas (beta1, beta1): the paper's box only
# with those group betas (the group's to set)
MARS_LION = Chain(Corrected(Elementwise(damped=False)), "mars_lion")
# MARS-Shampoo (main.tex:578-591): U V^T of the EMA of c_t, no clip; Newton-Schulz as its SVD solver (:593-594)
MARS_SHAMPOO = Chain(Corrected(Orthogonal(form=Momentum.EMA)), "mars_shampoo")

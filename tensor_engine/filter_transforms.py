"""Transforms that change the linear filter applied to the gradient sequence (`linear_filter.Filter`).

* `AdEMAMix`: Adam whose numerator adds a slow EMA (Pagliardini et al. 2024): its filter is a sum of two geometric
  tails, its exponents Adam's.
* `Corrected`: MARS's gradient correction (Yuan et al. 2024) on any inner transform: a two-tap prefilter of the
  gradient sequence, composed with the inner's filter; its exponents are the inner's.
* `ScheduledNesterov`: NAdam (Dozat 2016, torch.optim.NAdam): Adam whose numerator mixes g and its EMA under a
  step-indexed momentum schedule; its width exponents Adam's, on fixed memory.
* `Rectified`: RAdam (Liu et al. 2020, torch.optim.RAdam): bias-corrected momentum steps while the second moment's
  variance estimate rho_t is at most 5, then Adam's step times the rectification r_t rising to 1.
* `Accumulated`: Adagrad (Duchi et al. 2011, torch.optim.Adagrad): the gradient over the root of its undecayed sum of
  squares, t^-1/2 times a uniform-mean RMSprop step (`Transform.step_clock`).

Registered with `calculus` on import (`Transform.__init_subclass__`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .assumptions import Stated
from .calculus import (ADAM_RESPONSE_SCOPE, Chain, Elementwise, Identity, MemoryClass, Momentum, OneUseDirection,
                       Orthogonal, ResponseScope, SecondMoment, StepForm, Transform, Wrapper, _inner)
from .claims import (ADAM_SDE_CENTRING, ADAM_SDE_CROSS_COVARIANCE, ADAM_SDE_INTEGRATED_COVARIANCE,
                     ADAM_SDE_MIXTURE_COVARIANCE_EFREE, ADAM_SDE_MIXTURE_EFREE, ADAM_SDE_MIXTURE_LINEAR_RESPONSE,
                     ADAM_SDE_MIXTURE_TIE, ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_SCALED_LINEAR_RESPONSE,
                     ADAM_SDE_SCALED_SUSCEPTIBILITY_BOUNDS, ADAM_SDE_SCALED_VAR_M_LOWER, ADAM_SDE_SUSCEPTIBILITY)
from .damped import consumed
from .linear_filter import Filter
from .update_norms import PostSecondMoment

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
    decay: float | None = None    # None: `NADAM_DECAY`, unnamed
    imposed_memory = (MemoryClass.FIXED,)   # its transients are fixed in steps (`NADAM_SCHEDULE`)
    own_assumptions = (NADAM_SCHEDULE,)
    bias_corrected = False  # not the inner's: m's partial sum 1 - beta1^t is divided by the schedule's 1 - P_(t+1)
    covariant = _inner("covariant")         # its numerator stays linear in the gradients

    def __post_init__(self):
        inner = self.inner
        if not (isinstance(inner, Elementwise) and inner.damped and inner.plain_step):
            raise ValueError(f"ScheduledNesterov over {inner.name}: NAdam's numerator replaces Adam's per-entry one")
        if self.psi < 0:
            raise ValueError(f"ScheduledNesterov decay {self.decay}: psi >= 0 (0 holds mu_t at beta1 / 2)")
        super().__post_init__()

    @property
    def name(self):
        return "nadam" if self.decay is None else f"nadam_decay{self.decay}"     # a given psi is named

    @property
    def psi(self) -> float:
        return NADAM_DECAY if self.decay is None else self.decay

    @property
    def row_blocks(self):
        return self.inner.row_blocks

    @classmethod
    def variants(cls):
        return (cls(),)

    def mu(self, t: int, beta1):
        """mu_t, the momentum at step t."""
        return beta1 * (1 - 0.5 * 0.96 ** (t * self.psi))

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
                return cls.mu(SimpleNamespace(psi=decay), at, b1)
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
        mu = betas[0] if self.psi else betas[0] / 2
        return Filter.geometric(1 - mu + mu * (1 - betas[0]), mu * (1 - betas[0]), betas[0])

    def step_bounds(self, betas):
        return ((Momentum.NESTEROV.filter(betas[0]), self.inner.second_moment_filter(betas)),)


RECTIFIED_THRESHOLD = 5.0       # torch.optim.RAdam rectifies where rho_t > 5
RADAM_TRANSIENT = Stated(
    "radam rectification transient",
    "Executed: torch.optim.RAdam's lr m_hat while rho_t = rho_inf - 2 t beta2^t / (1 - beta2^t) <= 5 (rho_inf = 2 / (1 "
    "- beta2) - 1; rho_t ~ t as beta2 -> 1, so about the first 5 steps), then lr r_t m_hat / (sqrt(v_hat) + eps / "
    "sqrt(1 - beta2^t)), r_t = sqrt((rho_t - 4)(rho_t - 2) rho_inf / ((rho_inf - 4)(rho_inf - 2) rho_t)) in (0, 1] "
    "rising to 1 over ~1 / (1 - beta2) steps. The rules read the steady step (r = 1: Adam's) for every step past the "
    "first, whose map is the executed lr g (m_hat_1 = g, `Transform.first_step_transform`). The un-rectified steps "
    "number about 5 at any beta2 near 1 (rho_t ~ t - t^2 (1 - beta2) / 6), a count fixed in steps: steps 2 to the "
    "switch are lr m_hat, of gradient degree 1 like the first, read as the steady step (an Adam step of the first's "
    "order only where the gradient's entries are O(1)): the first step's derived change, not the steady one, is "
    "theirs. The r_t warm-up runs on Adam's bias-correction clock with r_t in (0, 1], so it moves no exponent; the "
    "memory is held fixed, as NAdam's fixed-count transient (`NADAM_SCHEDULE`), since the rules derive no transient "
    "whose length moves with the horizon.")

ADAGRAD_ACCUMULATION = Stated(
    "adagrad accumulation",
    "torch.optim.Adagrad (lr_decay = 0, initial_accumulator_value = 0) steps lr g / (sqrt(S_t) + eps), S_t the sum of "
    "the t gradients' squares = t V_t, V_t their uniform mean: lr t^-1/2 g / (sqrt(V_t) + t^-1/2 eps). Each step is a "
    "degree-0 per-entry division (|u| <= 1) with eps tracking sqrt(S_t), so the width exponents are the uncorrected "
    "RMSprop's, its first step Sign(g) exactly. Along duration, read at a fixed fraction s = t / K of the run, V_t's gap "
    "1 / t moves with the horizon (hybrid memory, whose limit reads a constant rate: here the rate 1 / s, a profile "
    "fixed in normalised time, read as the iso-horizon rule's clocks are; the early steps it weights are not shown to "
    "match across K) and the step carries t^-1/2 (`sde.STEP_CLOCK_READING`). The s^-1/2 start is integrable for the "
    "drift only: the per-step variance goes as lr_t^2 ~ 1 / t and sum 1 / t ~ log K, so the accumulated gradient noise "
    "is log K times its RMSprop reading's (in variance) and spread over every scale of t; no exponent carries the log. "
    "It holds no beta: a rendered beta2 is the clock's, not a setting.")


def rho(t: int, beta2: float) -> float:
    """rho_t, the length of the approximated simple moving average at step t."""
    return 2 / (1 - beta2) - 1 - 2 * t * beta2 ** t / (1 - beta2 ** t)


@dataclass(frozen=True)
class Rectified(Wrapper):
    """RAdam: the inner Adam step times r_t where rho_t > 5 (`rho`), its bias-corrected momentum m_hat before
    (`RADAM_TRANSIENT`). Its first step is lr g (plain SGD's map, `first_step_transform`); its steady step and width
    exponents are the inner's, on fixed memory."""
    inner: Elementwise = Elementwise(memory_class=MemoryClass.FIXED)
    imposed_memory = (MemoryClass.FIXED,)   # its transients are fixed in steps at a fixed beta2
    own_assumptions = (RADAM_TRANSIENT,)
    covariant = _inner("covariant")         # r_t and the switch read t and beta2 only
    step_form = StepForm.SGD                # m_hat_1 = g: the first-step readings' lr G
    one_use_direction = OneUseDirection.GRADIENT
    keeps_sign = True

    def __post_init__(self):
        inner = self.inner
        if not (isinstance(inner, Elementwise) and inner.damped and inner.plain_step):
            raise ValueError(f"Rectified over {inner.name}: RAdam rectifies Adam's per-entry step")
        super().__post_init__()

    @property
    def name(self):
        return "radam"

    @property
    def row_blocks(self):
        return self.inner.row_blocks

    @classmethod
    def variants(cls):
        return (cls(),)

    @property
    def first_step_transform(self):
        return Identity(memory_class=MemoryClass.FIXED, form=None)

    @staticmethod
    def rho_limit(beta2: float) -> float:
        """rho_inf; refused where rho_t, rising to it, never passes the threshold."""
        rho_inf = 2 / (1 - beta2) - 1
        if rho_inf <= RECTIFIED_THRESHOLD:
            raise ValueError(f"betas[1]={beta2}: rho_inf = 2 / (1 - beta2) - 1 <= 5, so every step is the "
                             "un-rectified lr m_hat, bias-corrected momentum SGD, which no transform executes")
        return rho_inf

    @staticmethod
    def rectification(t: int, beta2: float) -> float | None:
        """r_t at step t; None while rho_t <= 5 (the step is m_hat)."""
        rho_inf, rho_t = Rectified.rho_limit(beta2), rho(t, beta2)
        if rho_t <= RECTIFIED_THRESHOLD:
            return None
        return math.sqrt((rho_t - 4) * (rho_t - 2) * rho_inf / ((rho_inf - 4) * (rho_inf - 2) * rho_t))

    @classmethod
    def reads(cls, law):
        """m_hat, times r_t sqrt(1 - beta2^t) / (sqrt(v) + eps) where rho_t > 5 (`execute`)."""
        from .step_law import Read, fn, root, where
        if (read := Elementwise.adam_moments(law)) is None or read[2] is not read[1]:
            return None
        m, v, _, b1, b2 = read
        t = law.t
        rho_inf = 2 / (1 - b2) - 1
        rho_t = rho_inf - 2 * t * b2 ** t / (1 - b2 ** t)
        rect = ((rho_t - 4) * (rho_t - 2) * rho_inf / ((rho_inf - 4) * (rho_inf - 2) * rho_t)) ** Fraction(1, 2)
        m_hat = m.new / (1 - b1 ** t)

        def step(eps):
            adaptive = (1 - b2 ** t) ** Fraction(1, 2) / (root(v.new) + eps)
            return m_hat * where(fn("positive", rho_t - RECTIFIED_THRESHOLD), rect * adaptive, 1)
        if (eps := law.bound(step)) is None:
            return None
        cls.rho_limit(law.value(b2))
        return Read(cls(), (b1, b2), eps)


    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        # torch divides by (sqrt(v) + eps) / sqrt(1 - beta2^t): Adam's divisor at eps / sqrt(1 - beta2^t)
        numerator, divisor = self.inner.moments(g, state.setdefault("inner", {}), betas,
                                                eps / math.sqrt(1 - betas[1] ** t))
        rectified = self.rectification(t, betas[1])
        return numerator if rectified is None else rectified * numerator / divisor

    def first_step(self, law, betas):
        return self.first_step_transform.first_step(law, betas)

    def step_map(self, law):
        return self.first_step_transform.step_map(law)

    def unit_ball(self):
        """None: Adam's divisor, a preconditioner, not a norm."""
        return None


@dataclass(frozen=True)
class Accumulated(PostSecondMoment):
    """Adagrad: Q(G) / (sqrt(S) + eps), S <- S + Q(G)^2 per entry, never decayed (`ADAGRAD_ACCUMULATION`). Every
    exponent and its first step are `PostSecondMoment`'s at beta = 0 (V_1 = Q^2, |u| <= 1); its memory is the run's."""
    inner: Identity = Identity(memory_class=MemoryClass.FIXED, form=None)
    beta: float = 0.0
    step_clock = (Fraction(-1, 2), Fraction(1, 2))
    memory_class = MemoryClass.HYBRID       # S's uniform mean on the horizon clock; no first moment

    def __post_init__(self):
        plain = isinstance(self.inner, Identity) and self.inner.form is None     # no buffer: its class is moot
        if not plain or self.beta or SecondMoment(self.block) is not SecondMoment.ENTRY:
            raise ValueError(f"Accumulated over {self.inner.name}, block {self.block}, beta {self.beta}: Adagrad sums "
                             "the plain gradient's squares per entry")
        super().__post_init__()

    @property
    def name(self):
        return "adagrad"

    @classmethod
    def variants(cls):
        return (cls(),)

    @property
    def imposed_memory(self):
        return ()

    @property
    def own_assumptions(self):
        return super().own_assumptions + (ADAGRAD_ACCUMULATION,)

    @classmethod
    def reads(cls, law):
        """The plain gradient over the root of its undecayed sum of squares, plus eps."""
        from .step_law import Read, root
        if len(law.entries) != 1 or (read := law.moment(law.entries[0], 2)) is None:
            return None
        if not (law.same(read[0], 1) and law.same(read[1], 1)):
            return None
        eps = law.bound(lambda eps: law.g / (root(law.entries[0].new) + eps))
        return None if eps is None else Read(cls(), eps=eps)


    def execute(self, g, state, t, betas, eps, *, weight=None):
        import torch

        self._executed()
        if "sum" not in state:
            state["sum"] = torch.zeros_like(g)
        state["sum"].addcmul_(g, g)
        root = state["sum"].sqrt()
        return g / (root + consumed(eps, self._root, root, rows=True))


ADEMAMIX = Chain(AdEMAMix(), "ademamix")
MARS = Chain(Corrected(), "mars")                                         # MARS-AdamW (main.tex:455-473)
# MARS-Lion (main.tex:493-508): sign of the EMA of c_t, the Lion step run at betas (beta1, beta1): the paper's box only
# with those group betas (the group's to set)
MARS_LION = Chain(Corrected(Elementwise(damped=False)), "mars_lion")
# MARS-Shampoo (main.tex:578-591): U V^T of the EMA of c_t, no clip; Newton-Schulz as its SVD solver (:593-594)
MARS_SHAMPOO = Chain(Corrected(Orthogonal(form=Momentum.EMA)), "mars_shampoo")

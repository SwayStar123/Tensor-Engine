"""Transforms whose step map changes with the step index: their first steps run another transform's map
(`Transform.first_step_transform`), their later ones the steady map the width rules read.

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
from .calculus import Elementwise, Identity, MemoryClass, OneUseDirection, SecondMoment, StepForm, Wrapper, _inner
from .damped import consumed
from .update_norms import PostSecondMoment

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

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        # torch divides by (sqrt(v) + eps) / sqrt(1 - beta2^t): Adam's divisor at eps / sqrt(1 - beta2^t)
        numerator, divisor = self.inner.moments(g, state.setdefault("inner", {}), betas,
                                                eps / math.sqrt(1 - betas[1] ** t))
        rectified = self.rectification(t, betas[1])
        return numerator if rectified is None else rectified * numerator / divisor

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

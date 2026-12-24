"""Transforms whose step map changes with the step index: their first steps run another transform's map
(`Transform.first_step_transform`), their later ones the steady map the width rules read.

* `Rectified`: RAdam (Liu et al. 2020, torch.optim.RAdam): bias-corrected momentum steps while the second moment's
  variance estimate rho_t is at most 5, then Adam's step times the rectification r_t rising to 1.

Registered with `calculus` on import (`Transform.__init_subclass__`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .assumptions import Stated
from .calculus import Elementwise, Identity, MemoryClass, OneUseDirection, StepForm, Wrapper, _inner

RECTIFIED_THRESHOLD = 5.0       # torch.optim.RAdam rectifies where rho_t > 5
RADAM_TRANSIENT = Stated(
    "radam rectification transient",
    "Executed: torch.optim.RAdam's lr m_hat while rho_t = rho_inf - 2 t beta2^t / (1 - beta2^t) <= 5 (rho_inf = 2 / (1 "
    "- beta2) - 1; rho_t ~ t as beta2 -> 1, so about the first 5 steps), then lr r_t m_hat / (sqrt(v_hat) + eps / "
    "sqrt(1 - beta2^t)), r_t = sqrt((rho_t - 4)(rho_t - 2) rho_inf / ((rho_inf - 4)(rho_inf - 2) rho_t)) in (0, 1] "
    "rising to 1 over ~1 / (1 - beta2) steps. The rules read the steady step (r = 1: Adam's) for every step past the "
    "first, whose entry is the executed lr g (m_hat_1 = g, `Transform.first_step_transform`). Steps 2 to the switch "
    "are lr m_hat, a convex combination of the gradients so far, of the first's order where the gradient's scale holds "
    "over those steps; they and the rectified warm-up are a fixed count of steps only at a fixed beta2: the memory is "
    "fixed. The un-rectified steps are at most the steady step's size only where the gradient's entries are O(1) per "
    "unit of its entry: the derived first-step change says where they are not.")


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
    def rectification(t: int, beta2: float) -> float | None:
        """r_t at step t; None while rho_t <= 5 (the step is m_hat)."""
        rho_inf, rho_t = 2 / (1 - beta2) - 1, rho(t, beta2)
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

    def first_step(self, law, betas):
        return self.first_step_transform.first_step(law, betas)

    def step_map(self, law):
        return self.first_step_transform.step_map(law)

    def unit_ball(self):
        """None: Adam's divisor, a preconditioner, not a norm."""
        return None

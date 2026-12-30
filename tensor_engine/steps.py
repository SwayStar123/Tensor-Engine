"""Step leaves: piecewise-constant scalar functions phi(x) = slope x + r(x), r bounded, phi' = 0 off the breakpoints
(torch's autograd: zero gradient). The verified core holds each leaf's slope and residual range with their proofs
(`core.step_leaf`, `Core/Step.lean`); one rule reads them all (`defn.rules.step`). Comparisons, indicator algebra, sign
and where are definitions over the four indicators (`aten_lowering`)."""
from __future__ import annotations

import math
from dataclasses import dataclass


def positive(x):
    """1[x > 0] in x's dtype; each indicator is 0 at NaN."""
    return (x > 0).to(x.dtype)


def negative(x):
    return (x < 0).to(x.dtype)


def nonnegative(x):
    return (x >= 0).to(x.dtype)


def nonpositive(x):
    return (x <= 0).to(x.dtype)


@dataclass(frozen=True)
class Step:
    slope: int          # the rule's arm: 0 (bounded) or 1 (the identity plus a bounded residual); the core's must agree
    torch: str          # the executed function's dotted path
    spacing: float | None = None    # every breakpoint is a multiple of it; None: its one breakpoint is 0

    def breakpoints(self, bound: float) -> tuple[float, ...]:
        """Its breakpoints in [-bound, bound] (a superset: every multiple of ``spacing``)."""
        if self.spacing is None:
            return (0.0,)
        n = math.floor(bound / self.spacing)
        return tuple(k * self.spacing for k in range(-n, n + 1))

    @property
    def image(self) -> tuple[int, int]:
        """Its flat pieces and breakpoints around 0 (`Core/ScalarBounds.lean`'s `Hazard.image`): every piece is flat."""
        breaks = len(self.breakpoints(self.spacing or 0.0))
        return breaks + 1, breaks


STEPS = {
    **{fn: Step(0, f"tensor_engine.steps.{fn}") for fn in ("positive", "negative", "nonnegative", "nonpositive")},
    # floor, ceil and trunc jump at integers, round at half-integers
    **{fn: Step(1, f"torch.{fn}", 0.5) for fn in ("floor", "ceil", "round", "trunc")},
}

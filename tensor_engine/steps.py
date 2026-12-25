"""Step leaves: piecewise-constant scalar functions phi(x) = slope x + r(x), r bounded, phi' = 0 off the breakpoints
(torch's autograd: zero gradient). The verified core holds each leaf's slope and residual range with their proofs
(`core.step_leaf`, `Core/Step.lean`); one rule reads them all (`defn.rules.step`). Comparisons, indicator algebra, sign
and where are definitions over the four indicators (`aten_lowering`)."""
from __future__ import annotations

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


STEPS = {
    **{fn.__name__: Step(0, f"{__name__}.{fn.__name__}") for fn in (positive, negative, nonnegative, nonpositive)},
    **{fn: Step(1, f"torch.{fn}") for fn in ("floor", "ceil", "round", "trunc")},
}

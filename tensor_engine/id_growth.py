"""How an id law's probabilities scale as its table grows: one Rényi exponent function, read by every row reader.

For ids over V rows with probabilities pi_k, sum_k pi_k^(1 + theta) = Theta(V^-tau(theta)) up to `IdGrowth.log`
(claims.ZIPF_RENYI_EXPONENT). The Zipf family pi_k = k^-s / H_V has, for every real theta,

    tau(theta) = (1 + theta) (1 - s)_+ - (1 - s (1 + theta))_+,

concave and piecewise linear with one kink at s (1 + theta) = 1; for theta >= 0 it is min(theta, (1 + theta)(1 - s)_+).
The readers are slopes and values of tau: the top row's share -tau'(+inf), the rarest row's -tau'(-inf), the
mass-typical row's the subdifferential -d tau(0) (an interval at s = 1: no exponent), two uses' collision -tau(1).
Uniform ids are s = 0, tau(theta) = theta. torch-free."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import ClassVar

ZERO, UNIT = Fraction(0), Fraction(1)


def _positive(x: Fraction) -> Fraction:
    return max(x, ZERO)


@dataclass(frozen=True)
class IdGrowth:
    """The Zipf exponent ``zipf`` = s >= 0 the ids keep as their table grows (0: uniform). Every reader returns the
    exponent of the table's size."""
    zipf: Fraction = ZERO
    declares: ClassVar = {"id growth": ("zipf",)}     # `assumptions.supplied`

    def __post_init__(self):
        try:
            s = Fraction(self.zipf)
        except (TypeError, ValueError):
            raise ValueError(f"IdGrowth.zipf must be a fraction, not {self.zipf!r}") from None
        if s < 0:
            raise ValueError(f"IdGrowth.zipf = {s} must be nonnegative")
        object.__setattr__(self, "zipf", s)

    @property
    def uniform(self) -> bool:
        return self.zipf == 0

    def tau(self, theta) -> Fraction:
        """The Rényi exponent at ``theta`` > -1."""
        power = 1 + Fraction(theta)
        if power <= 0:
            raise ValueError(f"tau({theta}): the Rényi sum's power 1 + theta must be positive")
        return power * _positive(1 - self.zipf) - _positive(1 - self.zipf * power)

    def log(self, theta) -> Fraction:
        """The power of ln V beside V^-tau(theta): -(1 + theta) at s = 1, +1 at s (1 + theta) = 1 off it, else 0
        (and 0 at theta = 0, where the sum is one)."""
        power = 1 + Fraction(theta)
        if power == 1:
            return ZERO
        if self.zipf == 1:
            return -power
        return UNIT if self.zipf * power == 1 else ZERO

    def critical(self, theta) -> bool:
        """Whether tau's exponent at ``theta`` holds only up to a power of ln V (`log`)."""
        return self.log(theta) != 0

    @property
    def top(self) -> Fraction:
        """The most frequent row's share: -tau'(+inf) = -(1 - s)_+ (1 / ln V beside it at s = 1)."""
        return -_positive(1 - self.zipf)

    @property
    def rarest(self) -> Fraction:
        """The least frequent row's share: -tau'(-inf) = -max(1, s) (1 / ln V beside it at s = 1)."""
        return -max(UNIT, self.zipf)

    @property
    def typical(self) -> tuple[Fraction, Fraction]:
        """The share of a row drawn from the law itself, in probability: -d tau(0), the ends (low, high) of an
        interval. A point off s = 1; at s = 1 the exponent is uniform over [-1, 0], so there is none."""
        if self.zipf == 1:
            return self.rarest, self.top
        return (self.rarest,) * 2 if self.zipf < 1 else (self.top,) * 2

    @property
    def collision(self) -> Fraction:
        """The chance two independent uses hold one id, sum_k pi_k^2: -tau(1)."""
        return -self.tau(1)

    @property
    def table_rms(self) -> Fraction:
        """The RMS over the rows of a quantity proportional to each row's share: -(1 + tau(1)) / 2."""
        return -(1 + self.tau(1)) / 2

    @property
    def rarest_deficit(self) -> Fraction:
        """The rarest row's share below the top row's, rarest - top = -s: how far below maximal the rarest rows move
        under a step sized for the top row."""
        return self.rarest - self.top

    def law(self, size: int) -> tuple[float, ...]:
        """The family's law over ``size`` rows, pi_k = k^-s / H (`DataLaw.tokens` at a build)."""
        weights = [k ** -float(self.zipf) for k in range(1, size + 1)]
        total = math.fsum(weights)
        return tuple(w / total for w in weights)

    def describe(self) -> str:
        return "uniform ids" if self.uniform else f"Zipf ids, exponent s = {self.zipf}"


UNIFORM = IdGrowth()

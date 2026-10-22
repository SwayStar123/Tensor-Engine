"""Classify particle sums with a family-wise self-normalized test.

The bound requires independent sign-symmetric null terms. Callers must provide a
structural proof of that premise; unsupported laws reject.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

ALPHA = 0.05            # family-wise false-alarm rate of a run: the chance that any zero-mean sum is read as a growing term
FIRST_BUDGET = 4096     # entries the first epoch of a run may test
GROWTH = 16             # each epoch's budget over the last's (the overshoot, at most GROWTH, costs sqrt(ln GROWTH) in z)


@dataclass(frozen=True)
class SymmetricNull:
    """A sign symmetry derived from an odd Gaussian source in the integrand."""

    source: str


def symmetric_null(parity: dict) -> SymmetricNull | None:
    """Return the sign-symmetry proof carried by an odd parity, if any."""
    source = next((name for name, value in parity.items() if value == -1), None)
    return None if source is None else SymmetricNull(source)


def threshold(tests: int, alpha: float) -> float:
    """z with ``tests`` * 2 exp(-z^2 / 2) = alpha: the self-normalised statistic of any one of ``tests`` zero-mean sums
    of independent symmetric terms exceeds it with probability at most alpha / tests, so with probability at least
    1 - alpha none does (union bound). It grows like sqrt(2 ln(tests / alpha)): 5.9 for 1e6 tests at alpha = 0.05."""
    return math.sqrt(2 * math.log(2 * max(tests, 1) / alpha))


def resolution_floor(z: float, terms: int) -> float:
    """The smallest ratio of a sum's per-term mean to per-term standard deviation that is told from zero: the statistic
    of a sum whose terms all equal mu has |T| = sqrt(m) mu / sqrt(mu^2 + sigma^2), above z only if mu / sigma >=
    z / sqrt(m - z^2) (and never when m <= z^2: the statistic cannot exceed sqrt(m), the sum is not resolvable at all)."""
    return math.inf if terms <= z * z else z / math.sqrt(terms - z * z)


class Resolution:
    """The tests of one run: how many entries were tested and how many were not told from zero, the epoch spending
    (module docstring), the thresholds used, and the floor of each tensor's sums (the largest over its tests: the weakest
    mean it can resolve)."""

    def __init__(self, alpha: float = ALPHA):
        self.alpha = alpha
        self.epoch, self.budget, self.used = 0, FIRST_BUDGET, 0
        self.families = self.tested = self.unresolved = 0
        self.z_min, self.z_max = math.inf, 0.0
        self.floors: dict[str, float] = {}

    def level(self, entries: int) -> float:
        """The threshold of a family of ``entries`` tests, which the current epoch holds (a later one if it is full)."""
        while self.used + entries > self.budget:
            self.epoch, self.budget, self.used = self.epoch + 1, self.budget * GROWTH, 0
        self.used += entries
        return threshold(self.budget, self.alpha / 2 ** (self.epoch + 1))

    def resolved(self, name: str, total, second, terms: int, proof: SymmetricNull | None):
        """Return entries separated from zero under a proved symmetric-null law."""
        if proof is None:
            raise ValueError(f"cannot resolve null sum {name!r}: no supported law was proved structurally")
        z = self.level(total.numel())
        mask = total.abs() >= z * second.clamp_min(0).sqrt()
        self.families += 1
        self.tested += mask.numel()
        self.unresolved += int((~mask).sum())
        self.z_min, self.z_max = min(self.z_min, z), max(self.z_max, z)
        self.floors[name] = max(self.floors.get(name, 0.0), resolution_floor(z, terms))
        return mask

    def __str__(self) -> str:
        if not self.tested:
            return "no sum tested"
        return (f"{self.unresolved} of {self.tested} entries of {self.families} sums not told from zero-mean sums "
                f"(z between {self.z_min:.1f} and {self.z_max:.1f}; family-wise false-alarm bound {self.alpha:g} "
                "for independent symmetric null terms)")

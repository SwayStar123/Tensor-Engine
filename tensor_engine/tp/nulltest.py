"""Which sums of the limit are told from zero, and how many are tested: the null test of the law-of-large-numbers sums.

A sum over the particles of a growing dim is base * mean: one power of r per dim. When its mean is exactly zero (an
integrand odd under an init source, or zero by a rule parity cannot see, e.g. Stein's E[g x] = sigma^2 E[g'] for a
gradient against the activation it is a function of) the sampled mean is Monte Carlo noise that the
power of r would turn into a spurious larger order of the limit. Parity removes the zeros it can prove, and a normaliser's
radial identity those of a weighted sum against the vector it normalises (`tape.Tape._weighted`, never sampled); the rest
is tested. For an entry S = sum_v x_v of m terms the statistic is self-normalised,

    T = S / sqrt(sum_v x_v^2),

whose null law does not depend on the terms' scale or tails: for independent terms symmetric about zero (Gaussian ones in
particular) P(|T| >= z) <= 2 exp(-z^2 / 2) for every m (Efron 1969). An entry with |T| < z is not told from a zero-mean sum
at this particle count: it is taken as one, its CLT fluctuation (r^(power / 2)) kept, and what it hides is bounded by
the *resolution floor*, the smallest ratio of the terms' mean to their standard deviation that is told from zero, about z / sqrt(m).

The threshold z is derived, not chosen. A run tests many entries (a family: the entries of one sum), and its
family-wise false-alarm rate, the probability that any zero-mean entry is read as a growing term, is held at ALPHA. The
number of entries a run will test is not known when the first is, so the tests are spent in epochs of growing budget: epoch
k holds up to B_k = FIRST_BUDGET GROWTH^k entries and is run at level ALPHA / 2^(k+1), so each of its entries is tested
at z_k with 2 exp(-z_k^2 / 2) = ALPHA / (2^(k+1) B_k); by the union bound the false alarms of epoch k have probability at
most ALPHA / 2^(k+1) and those of the run at most ALPHA, whatever the number of epochs it reaches (`Resolution`).
This probability guarantee is conditional on every null integrand satisfying independence and sign symmetry. The
calculator also tests general nonlinear/training-dependent integrands whose zero mean does not establish those
conditions; there the threshold is a resolution heuristic, not a certified false-alarm bound. In particular, a
centered Bernoulli variable with unequal probabilities is zero mean but not sign symmetric.

For a run of N tests the threshold is that of the epoch holding them, between sqrt(2 ln(2 N / ALPHA)) and the same at
GROWTH times N, 5.9 to 6.6 at N = 1e6.

A second test reads whole rows (`compare`'s ``robust``): is a row's leading term the limit's, or particle error? Its
mean-square coefficient at N particles has E q(N) = theta + w / N + O(1 / N^2) (theta the limit's, 0 for a residue).
The null is a resolved term, theta >= w / N (a smaller theta is not told from a residue at this N by any test). Over K
independent seed pairs at N and N / lam, L = (lam + 1) q(N) - 2 q(N / lam) has E L = (lam - 1)(theta - w / N); the row
is particle error when L's one-sided Student t falls below the t_(K-1) quantile at ALPHA / (rows tested). The level is
approximate: it assumes independent seeds, L near Gaussian and the O(1 / N^2) term negligible (at lam = 4 a positive
u / N^2 adds -27 u / N^2 to E L: anti-conservative). At a boundary row of the shipped path (`test_tp_limit`: per
entry, a fixed term of mean square theta = w / N, from held-out seeds, plus the dropout logits' residue) u / N^2 is
under 2% of w / N and the rate is 2 of 60 at nominal 0.05 (t sd 0.83 against Student's 1.07; 3 of 60, sd 1.11, for a
constant term); the level at the per-row quantile ALPHA / (rows tested) is not measured.
"""
from __future__ import annotations

import math

from scipy.stats import t as student

ALPHA = 0.05            # family-wise false-alarm rate of a run: the chance that any zero-mean sum is read as a growing term
FIRST_BUDGET = 4096     # entries the first epoch of a run may test
GROWTH = 16             # each epoch's budget over the last's (the overshoot, at most GROWTH, costs sqrt(ln GROWTH) in z)


def threshold(tests: int, alpha: float) -> float:
    """z with ``tests`` * 2 exp(-z^2 / 2) = alpha: the self-normalised statistic of any one of ``tests`` zero-mean sums
    of independent symmetric terms exceeds it with probability at most alpha / tests, so with probability at least
    1 - alpha none does (union bound). It grows like sqrt(2 ln(tests / alpha)): 5.9 for 1e6 tests at alpha = 0.05."""
    return math.sqrt(2 * math.log(2 * max(tests, 1) / alpha))


def particle_t(full: list[float], fewer: list[float], lam: float) -> float:
    """The Student t of L (module docstring) over seed pairs: ``full`` and ``fewer`` a row's coefficients over
    independent seeds at N and N / ``lam`` particles (-infinity for a negative mean the seeds agree on exactly)."""
    stats = [(lam + 1) * a * a - 2 * b * b for a, b in zip(full, fewer, strict=True)]
    k = len(stats)
    if k < 2:
        raise ValueError("the particle-noise test needs at least two seed pairs")
    mean = sum(stats) / k
    spread = math.sqrt(sum((x - mean) ** 2 for x in stats) / (k - 1))
    if spread == 0:
        return -math.inf if mean < 0 else math.inf if mean > 0 else 0.0
    return mean / (spread / math.sqrt(k))


def particle_dominated(full: list[float], fewer: list[float], lam: float, tests: int, alpha: float = ALPHA) -> bool:
    """Whether the particle error is told to dominate a row's term (`particle_t`), ``tests`` the rows tested with it."""
    return particle_t(full, fewer, lam) < -student.ppf(1 - alpha / tests, len(full) - 1)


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

    def resolved(self, name: str, total, second, terms: int):
        """The mask of entries of ``total`` (sums of ``terms`` terms, ``second`` the sums of their squares) told from
        zero, as one family of the run (tensors of ``name``). The advertised false-alarm bound requires independent
        symmetric null terms; this method does not verify those assumptions for the caller's integrand."""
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
                "only for independent symmetric null terms; heuristic otherwise)")

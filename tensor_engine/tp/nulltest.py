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

A second test reads whole rows (`compare`'s ``robust``): is a mismatch's leading term the limit's, or particle error
(`particle_t`)? Its level rests on Student's law for the seed means and on a negligible O(1 / N^2) term, which two
particle counts cannot identify; its t shift falls like 1 / N. At a boundary dropout row it called 14 of 120 at 64
particles per unit (anti-conservative at nominal 0.05) and 11 of 120 at 128 (P(X >= 11 | 120, 0.05) = 0.038;
findings_log 2026-11-11): 128 is the smallest count tried with an observed rate not far from nominal, not a derived
boundary. Below it `compare` leaves the test's noise calls unresolved. A family of several mismatches takes
Bonferroni's ALPHA / m, a level measured only at one row.
"""
from __future__ import annotations

import math
from fractions import Fraction

import torch
from scipy.stats import t as student

SUPPORTED_PARTICLES = 128   # least particles per unit of base size (`tape.Layout`) at which `compare` decides `particle_t`'s calls
ALPHA = 0.05            # family-wise false-alarm rate of a run: the chance that any zero-mean sum is read as a growing term
FIRST_BUDGET = 4096     # entries the first epoch of a run may test
GROWTH = 16             # each epoch's budget over the last's (the overshoot, at most GROWTH, costs sqrt(ln GROWTH) in z)


def threshold(tests: int, alpha: float) -> float:
    """z with ``tests`` * 2 exp(-z^2 / 2) = alpha: the self-normalised statistic of any one of ``tests`` zero-mean sums
    of independent symmetric terms exceeds it with probability at most alpha / tests, so with probability at least
    1 - alpha none does (union bound). It grows like sqrt(2 ln(tests / alpha)): 5.9 for 1e6 tests at alpha = 0.05."""
    return math.sqrt(2 * math.log(2 * max(tests, 1) / alpha))


def particle_t(full: list[float], fewer: list[float], lam: float) -> float:
    """Welch's t of D = (lam + 1) mean q(N) - 2 mean q(N / lam), ``full`` and ``fewer`` a row's coefficients (q their
    squares) over independent seeds at N and N / ``lam`` particles, the two sides' counts free (-infinity for a
    negative D the seeds agree on exactly). With E q(N) = theta + w / N + u / N^2 + ... (theta the limit's mean square,
    0 for a residue), E D = (lam - 1)(theta - w / N) + (lam + 1 - 2 lam^2) u / N^2: the null, a resolved term, is
    theta >= w / N (a positive u makes the test anti-conservative, its t shifted by (lam + 1 - 2 lam^2) u / N^2 over
    D's standard error, which falls like 1 / N; u is not identifiable from the two counts: at the boundary E D is that
    term). The fewer-particle side carries most of D's
    variance and costs about 1 / lam of a full run, so it takes more seeds (`compare.FEWER_SEEDS`)."""
    if min(len(full), len(fewer)) < 2:
        raise ValueError("the particle-noise test needs at least two seeds per particle count")
    sides = [[scale * c * c for c in side] for scale, side in ((lam + 1, full), (2, fewer))]
    means = [sum(side) / len(side) for side in sides]
    se2 = sum(sum((x - m) ** 2 for x in side) / (len(side) - 1) / len(side) for side, m in zip(sides, means))
    d = means[0] - means[1]
    if se2 == 0:
        return -math.inf if d < 0 else math.inf if d > 0 else 0.0
    return d / math.sqrt(se2)


def particle_threshold(full: int, fewer: int, tests: int, alpha: float = ALPHA) -> float:
    """`particle_dominated` calls a row at t below minus this: Student's t quantile at alpha / ``tests`` with
    min(``full``, ``fewer``) - 1 degrees of freedom (Welch's conservative choice: the smaller side's)."""
    return float(student.ppf(1 - alpha / tests, min(full, fewer) - 1))


def particle_dominated(full: list[float], fewer: list[float], lam: float, tests: int, alpha: float = ALPHA) -> bool:
    """Whether the particle error is told to dominate a row's term (`particle_t`), ``tests`` the rows of its family."""
    return particle_t(full, fewer, lam) < -particle_threshold(len(full), len(fewer), tests, alpha)


def resolution_floor(z: float, terms: int) -> float:
    """The smallest ratio of a sum's per-term mean to per-term standard deviation that is told from zero: the statistic
    of a sum whose terms all equal mu has |T| = sqrt(m) mu / sqrt(mu^2 + sigma^2), above z only if mu / sigma >=
    z / sqrt(m - z^2) (and never when m <= z^2: the statistic cannot exceed sqrt(m), the sum is not resolvable at all)."""
    return math.inf if terms <= z * z else z / math.sqrt(terms - z * z)


class Resolution:
    """The tests of one run: how many entries were tested and how many were not told from zero, the epoch spending
    (module docstring), the thresholds used, and the floor of each tensor's sums per training state (``step``, set by
    the run: theta_step's forward and backward; the largest over its tests: the weakest mean it can resolve), and the
    largest order of the limit at which one of their entries was told from zero (``told``: a mean the limit detected)."""

    def __init__(self, alpha: float = ALPHA):
        self.alpha = alpha
        self.epoch, self.budget, self.used = 0, FIRST_BUDGET, 0
        self.families = self.tested = self.unresolved = 0
        self.z_min, self.z_max = math.inf, 0.0
        self.step = 0
        self.floors: dict[tuple[str, str, int], float] = {}
        self.told: dict[tuple[str, str, int], Fraction] = {}
        self.roundoff: dict[str, int] = {}      # per tensor: CLT-sum entries read as roundoff of an exact zero

    def level(self, entries: int) -> float:
        """The threshold of a family of ``entries`` tests, which the current epoch holds (a later one if it is full)."""
        while self.used + entries > self.budget:
            self.epoch, self.budget, self.used = self.epoch + 1, self.budget * GROWTH, 0
        self.used += entries
        return threshold(self.budget, self.alpha / 2 ** (self.epoch + 1))

    def resolved(self, kind: str, name: str, total, second, terms: int, order: Fraction | None = None):
        """The mask of entries of ``total`` (sums of ``terms`` terms, ``second`` the sums of their squares) told from
        zero, as one family of the run (``kind`` "tensor": a gradient sum into a tape node, ``name@layer`` or a
        parameter's ``name__layer``; "forward": a forward reduction's value, ``name@layer``; "param": an update
        applied to an input, ``name__layer``); ``order``: the power of r their law of large numbers carries, recorded in
        ``told`` (None: not recorded). The advertised false-alarm bound requires
        independent symmetric null terms; this method does not verify those assumptions for the caller's integrand."""
        z = self.level(total.numel())
        mask = total.abs() >= z * second.clamp_min(0).sqrt()
        self.families += 1
        self.tested += mask.numel()
        self.unresolved += int((~mask).sum())
        self.z_min, self.z_max = min(self.z_min, z), max(self.z_max, z)
        key = (kind, name, self.step)
        self.floors[key] = max(self.floors.get(key, 0.0), resolution_floor(z, terms))
        if order is not None and bool(mask.any()):
            self.told[key] = max(self.told.get(key, -math.inf), order)
        return mask

    def nonzero(self, name: str, total, second, terms: int):
        """The mask of entries of ``total`` (sums of ``terms`` terms, ``second`` the sums of their squares) that a CLT
        sum keeps: the others are within the summation's roundoff bound eps * terms * sum |x| <= eps * terms *
        sqrt(terms * second) of zero, an exact zero (a centred tensor's sum), counted per tensor ``name``."""
        mask = total.abs() > torch.finfo(total.dtype).eps * terms * (terms * second.clamp_min(0)).sqrt()
        zeroed = int((~mask).sum())
        if zeroed:
            self.roundoff[name] = self.roundoff.get(name, 0) + zeroed
        return mask

    def __str__(self) -> str:
        zeroed = (f"; {sum(self.roundoff.values())} CLT-sum entries read as roundoff of an exact zero in "
                  f"{', '.join(sorted(self.roundoff))}") if self.roundoff else ""
        if not self.tested:
            return "no sum tested" + zeroed
        return (f"{self.unresolved} of {self.tested} entries of {self.families} sums not told from zero-mean sums "
                f"(z between {self.z_min:.1f} and {self.z_max:.1f}; family-wise false-alarm bound {self.alpha:g} "
                "only for independent symmetric null terms; heuristic otherwise)" + zeroed)

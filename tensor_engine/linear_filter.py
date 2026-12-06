"""The linear filter an optimizer's step applies to the gradient sequence (`calculus.Transform.momentum_filter`).

The weight of the gradient k steps back is finitely many leading taps plus a sum of geometric tails,

    h_k = taps[k] + [k >= 1] sum_i c_i r_i^k        (taps[k] = 0 past their end).

One tap and one tail is an EMA, heavy ball, Nesterov or Lion's sign argument; several tails mix EMAs (AdEMAMix); a
finite prefilter adds taps (MARS's correction, `Filter.convolved`). The form is closed under sums, scaling and finite
prefilters, and so are its second-order statistics under white input: the output's lag autocorrelation is again of
this form (`Filter.autocorrelation`), and the truncated filter's (state starting at zero) cross-correlations are
closed form (`Filter.truncated_cross`). `step_correlation` consumes both. A step's first moment is a sum of `Part`s,
each bias-corrected or not on its own (AdEMAMix: a corrected fast EMA plus an uncorrected slow one).
"""
from __future__ import annotations

import functools
import itertools
import math
import numbers
import operator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .symbolic_betas import Gaps


def _value(x):
    """A real coefficient as a float; a symbolic one (`symbolic_betas.Gaps`, exact betas) as it is."""
    if isinstance(x, Gaps):
        return x
    if not isinstance(x, numbers.Real):
        raise TypeError(f"a filter coefficient {x!r} is neither real nor a gap function")
    return float(x)


@dataclass(frozen=True)
class Filter:
    """h_k as above; ``tails`` are (c_i, r_i) pairs with |r_i| < 1 (a tail with c = 0 or r = 0 is dropped). The
    coefficients are floats, or exact functions of symbolic betas (`symbolic_betas`), on which only its construction
    (sums, scaling, `convolved`) runs."""
    taps: tuple[float, ...]
    tails: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        if not self.taps:
            raise ValueError("a filter has at least its leading tap h_0")
        tails = tuple((_value(c), _value(r)) for c, r in self.tails if c != 0 and r != 0)
        if any(isinstance(r, float) and abs(r) >= 1 for _, r in tails):
            raise ValueError(f"filter {self}: a geometric tail with |r| >= 1 is not summable")
        taps = tuple(_value(x) for x in self.taps)
        while len(taps) > 1 and taps[-1] == 0:
            taps = taps[:-1]
        object.__setattr__(self, "taps", taps)
        object.__setattr__(self, "tails", tails)

    @classmethod
    def geometric(cls, a: float, c: float, r: float) -> Filter:
        """h_0 = a, h_k = c r^k (k >= 1)."""
        return cls((a,), ((c, r),))

    @classmethod
    def ema(cls, beta: float) -> Filter:
        """An EMA m <- beta m + (1 - beta) g: h_k = (1 - beta) beta^k."""
        return cls.geometric(1 - beta, 1 - beta, beta)

    def __call__(self, k):
        """h_k for an integer or an integer array k >= 0."""
        k = np.asarray(k)
        tail = sum((c * np.power(r, k) for c, r in self.tails), np.zeros(k.shape))
        out = np.array(self.taps + (0.0,))[np.minimum(k, len(self.taps))] + np.where(k >= 1, tail, 0.0)
        return float(out) if out.ndim == 0 else out

    def __add__(self, other: Filter) -> Filter:
        n = max(len(self.taps), len(other.taps))
        taps = tuple(a + b for a, b in zip(self.taps + (0.0,) * n, other.taps + (0.0,) * n))[:n]
        tails = {r: c for c, r in self.tails}
        for c, r in other.tails:
            tails[r] = tails.get(r, 0.0) + c
        return Filter(taps, tuple((c, r) for r, c in tails.items()))

    def scaled(self, factor: float) -> Filter:
        return Filter(tuple(factor * x for x in self.taps), tuple((factor * c, r) for c, r in self.tails))

    def convolved(self, prefilter: tuple[float, ...]) -> Filter:
        """This filter applied to sum_m p_m g_{t-m}: (p * h)_k. Each tail keeps its ratio (c' = c sum_m p_m r^-m from
        k = len(p) on); the first len(p) - 1 steps get the tail's missing terms as taps."""
        taps = [0.0] * (len(self.taps) + len(prefilter) - 1)
        for m, p in enumerate(prefilter):
            for k, f in enumerate(self.taps):
                taps[m + k] += p * f
        tails = []
        for c, r in self.tails:
            tails.append((c * sum(p * r ** -m for m, p in enumerate(prefilter)), r))
            for k in range(1, len(prefilter)):
                taps[k] -= sum(prefilter[m] * c * r ** (k - m) for m in range(k, len(prefilter)))
        return Filter(tuple(taps), tuple(tails))

    @property
    def dc_gain(self) -> float:
        """sum_k h_k = sum(taps) + sum_i c_i r_i / (1 - r_i): the response to a constant input."""
        return sum(self.taps) + sum(c * r / (1 - r) for c, r in self.tails)

    @property
    def slowest(self) -> float:
        """The largest tail ratio |r| (0: a finite filter): the filter's memory is ~1 / (1 - slowest) steps."""
        return max((abs(r) for _, r in self.tails), default=0.0)

    def _tail(self, k: int) -> float:
        return sum(c * r ** k for c, r in self.tails) if k >= 1 else 0.0

    def autocorrelation(self) -> Filter:
        """rho_d = C(d) / C(0), C(d) = sum_k h_k h_{k+d}: the lag autocorrelation of the filter's output under white
        input, itself a filter of this form (rho_0 = 1). With f the taps, T the tails and F_j = sum_k f_k r_j^k,
        C(d >= 1) = sum_k f_k f_{k+d} + sum_{k >= 1} T(k) f_{k+d} + sum_j c_j r_j^d (F_j + sum_i c_i s_ij) and
        C(0) = sum_k f_k^2 + 2 sum_j c_j (F_j - f_0) + sum_ij c_i c_j s_ij, s_ij = r_i r_j / (1 - r_i r_j). One tap
        and tail (h_0 = a, h_k = c r^k): rho_d = kappa r^d, kappa = (a c + c^2 s) / (a^2 + c^2 s)."""
        f, tails = self.taps, self.tails
        weights = [sum(x * r ** k for k, x in enumerate(f)) for _, r in tails]
        s = [[ri * rj / (1 - ri * rj) for _, rj in tails] for _, ri in tails]
        c0 = (sum(x * x for x in f) + 2 * sum(c * (w - f[0]) for (c, _), w in zip(tails, weights))
              + sum(ci * cj * s[i][j] for i, (ci, _) in enumerate(tails) for j, (cj, _) in enumerate(tails)))
        if c0 <= 0:
            raise ValueError(f"filter {self}: zero output power")
        finite = [sum(f[k] * f[k + d] for k in range(len(f) - d)) + sum(self._tail(k) * f[k + d]
                                                                          for k in range(1, len(f) - d))
                  for d in range(1, len(f))]
        lags = [(cj * w + sum(cj * ci * s[i][j] for i, (ci, _) in enumerate(tails))) / c0
                for j, ((cj, _), w) in enumerate(zip(tails, weights))]
        return Filter((1.0, *(x / c0 for x in finite)), tuple(zip(lags, (r for _, r in tails))))

    def truncated_cross(self, i: np.ndarray, d: np.ndarray) -> np.ndarray:
        """P(i, d) = sum_{m <= i} h_m h_{m+d} (i, d >= 0 broadcast): the inner product of the filter's outputs at steps i
        and i + d under unit white input, the state starting at zero before step 0 (`step_correlation.filter_gram`).
        The tails' products sum in closed form: sum_{1 <= m <= i} (r_p r_q)^m = r_p r_q (1 - (r_p r_q)^i) /
        (1 - r_p r_q)."""
        i, d = np.broadcast_arrays(np.asarray(i, dtype=float), np.asarray(d))
        f = self.taps
        out = np.zeros(i.shape)
        for m, fm in enumerate(f):                      # leading taps against taps and tails (m + d >= 1 for a tail)
            live = i >= m
            partner = np.array(f + (0.0,))[np.minimum(m + d, len(f))]
            tail = sum((c * np.power(r, m + d) for c, r in self.tails), np.zeros(i.shape))
            out += np.where(live, fm * (partner + np.where(m + d >= 1, tail, 0.0)), 0.0)
        for m in range(1, len(f)):                      # tails against the leading taps they reach
            partner = np.array(f + (0.0,))[np.minimum(m + d, len(f))]
            out += np.where(i >= m, self._tail(m) * partner, 0.0)
        for cq, rq in self.tails:                       # tails against tails
            pairs = sum((cp * rp * rq * (1 - np.power(rp * rq, i)) / (1 - rp * rq) for cp, rp in self.tails),
                        np.zeros(i.shape))
            out += cq * np.power(rq, d) * pairs
        return out

    def exact_power_sum(self, p: int) -> Fraction | None:
        """sum_k |h_k|^p of the float coefficients as exact rationals where it is closed form: past the taps, |h_k|^p
        is h_k^p for an even p, and tails of one sign with positive ratios keep h_k of one sign, so the sum is
        sum over p-tuples of tails of prod c (prod r)^L / (1 - prod r), L = len(taps), with |c| for the one-sign
        tails; None otherwise."""
        start = len(self.taps)
        even = p % 2 == 0
        if self.tails and not (even or all(r > 0 for _, r in self.tails)
                               and len({c > 0 for c, _ in self.tails}) == 1):
            return None
        tails = [(Fraction(c), Fraction(r)) for c, r in self.tails]
        head = sum((abs(Fraction(self.taps[k]) + (sum((c * r ** k for c, r in tails), Fraction(0)) if k else 0))
                    ** p for k in range(start)), Fraction(0))
        tail = Fraction(0)
        for combo in itertools.product(tails, repeat=p):
            ratio = math.prod(r for _, r in combo)
            tail += math.prod(c if even else abs(c) for c, _ in combo) * ratio ** start / (1 - ratio)
        return head + tail

    def power_sum(self, p: int) -> float:
        """sum_k |h_k|^p: `exact_power_sum` where closed form, else summed until the tails fall below float
        resolution."""
        if (exact := self.exact_power_sum(p)) is not None:
            return float(exact)
        r = self.slowest
        n = len(self.taps) + (0 if r == 0 else math.ceil(math.log(np.finfo(float).eps) / (p * math.log(r))))
        return float(np.sum(np.abs(self(np.arange(n + 1))) ** p))


@dataclass(frozen=True)
class Part:
    """One component of a step's first moment (`calculus.Transform.momentum_parts`): its stationary filter and whether
    the executed state is divided by that filter's partial sum (bias correction)."""
    filter: Filter
    corrected: bool = False

    @property
    def first_weight(self):
        """The weight of g_1 in its executed state at step 1 from a zero state: 1 corrected (h_0 / h_0), else h_0."""
        return 1 if self.corrected else self.filter.taps[0]


def total(parts: tuple[Part, ...]) -> Filter:
    """The filter of the sum of ``parts``."""
    return functools.reduce(operator.add, (part.filter for part in parts[1:]), parts[0].filter)


def first_weight(parts: tuple[Part, ...]):
    """The weight of g_1 in the executed sum of ``parts`` at step 1."""
    return sum((part.first_weight for part in parts), 0)

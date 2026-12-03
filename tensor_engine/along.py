"""Second moments of a tensor's entries along its fixed-size feature axes, which `step_constants.Stat` carries where
entries along such an axis are not independent: copies of one tensor (mHC's streams), their mixings and writes, a
Sinkhorn matrix, a gate's shared mean."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np

from . import certified
from .assumptions import Stated
from .checks import Passed

UNDERIVED_MEAN = Stated(
    "underived mean read zero",
    "a mean no rule derives is read zero: a sum adds such a summand as orthogonal to the others (the cross term of the "
    "means, 2 E a E b, read zero; it is zero where another summand's mean is a derived zero, which states nothing), "
    "and a LayerNorm's centring of such entries removes no mean^2 from their mean square")

# the largest flattened fixed-axes size whose covariance (its square) is built; a larger one is refused
ALONG_ENTRIES = 1 << 12


@dataclass(frozen=True)
class Along:
    """A tensor's entries over its fixed-size feature axes (flattened in dims order), per unit mean square: every entry
    has mean ``mean`` (E y / RMS; None: not derived) and the fluctuations covariance ``cov`` (None: independent,
    (1 - mean^2) I), the same at every coordinate of its other feature axes, along which entries are independent. At
    two uses the fluctuations are read as correlated by the tensor's fluctuation use correlation (`fluctuation`),
    separable from ``cov``: exact for copies of one tensor and for independent entries."""
    mean: float | None = None
    cov: np.ndarray | None = field(default=None, compare=False)

    def second(self, size: int) -> np.ndarray:
        """E[y_a y_b] / E y^2 over the ``size`` flattened entries."""
        if self.mean is None:
            raise ValueError("second moments along fixed axes need the entries' mean")
        cov = (1.0 - self.mean ** 2) * np.eye(size) if self.cov is None else self.cov
        if cov.shape != (size, size):
            raise ValueError(f"a covariance of shape {cov.shape} over {size} fixed entries")
        return self.mean ** 2 + cov

    def fluctuation_cov(self, size: int) -> np.ndarray:
        """The fluctuations' covariance per unit mean square (``cov``, or the independent one)."""
        return self.second(size) - self.mean ** 2


INDEPENDENT = Along(0.0)        # independent zero-mean entries


def centred(along: Along | None) -> bool:
    """Whether the entries are derived independent and zero-mean along the fixed axes."""
    return along is not None and along.cov is None and along.mean == 0


def structured(along: Along | None) -> bool:
    """Whether entries along the fixed axes may be correlated beyond a shared mean (an explicit or underived
    covariance)."""
    return along is None or along.cov is not None


def or_inputs(along: Along | None, alongs) -> Along | None:
    """The first step's reading of a rule's ``along``: where none is derived, independent entries (their mean not
    derived) where every input's ``alongs`` are independent, else not derived (todo O20 c)."""
    if along is not None:
        return along
    return None if any(structured(a) for a in alongs) else Along()


def flipped(along: Along | None, factor: float) -> Along | None:
    """The along of ``factor`` times a tensor of ``along``: a negative factor flips the mean."""
    return replace(along, mean=-along.mean) if factor < 0 and along is not None and along.mean else along


def fixed_dims(dims) -> tuple:
    """The dims of fixed size (no scaling), in order."""
    return tuple(d for d in dims if not d.size.powers)


def fixed_size(dims, ctx) -> int:
    """The flattened size of ``dims``' fixed axes at the context's shape."""
    return ctx.numel(fixed_dims(dims))


def checked_entries(size: int) -> Passed:
    """Whether an explicit covariance over ``size`` fixed entries is within `ALONG_ENTRIES`."""
    return size <= ALONG_ENTRIES


def elementwise_size(op, alongs, ctx) -> int:
    """The fixed entries an entrywise ``op``'s operand alongs combine over (operands of the output's dims): 1 where none
    carries a covariance (no matrix is built), else the output's."""
    return fixed_size(op.output.dims, ctx) if any(structured(a) for a in alongs) else 1


def of_second(second: np.ndarray, mean: float) -> tuple[float, Along]:
    """(the mean square per entry, its `Along`) of an unnormalised second-moment matrix E[y_a y_b] and mean E y."""
    ms = float(np.mean(np.diag(second)))
    if ms <= 0.0:
        return 0.0, INDEPENDENT
    m = mean / math.sqrt(ms)
    return ms, Along(m, None if len(second) == 1 else second / ms - m * m)     # one entry: nothing to correlate


def rounded(second: np.ndarray, terms: np.ndarray, n: int) -> np.ndarray:
    """The coordinates of a second-moment matrix whose mean square is within Higham's rounding bound gamma_n = n eps /
    (1 - n eps) of ``terms`` (its diagonal's absolute terms, ``n`` the products each sums): a cancelled sum's rounding,
    not a value (its inputs taken exact)."""
    gamma = n * np.finfo(float).eps / (1.0 - n * np.finfo(float).eps)
    return np.diag(second) <= gamma * np.diag(terms)


def cancelled(second: np.ndarray, terms: np.ndarray, n: int) -> np.ndarray:
    """``second`` with its `rounded` coordinates set to exactly 0."""
    kept = ~rounded(second, terms, n)
    return second * np.outer(kept, kept)


def fluctuation(u: np.ndarray, mean: float) -> np.ndarray:
    """The fluctuations' correlation at two uses from the entries' ``u`` and their mean ratio (a deterministic tensor's
    has no fluctuation to correlate: ones)."""
    m2 = mean ** 2
    return (np.asarray(u) - m2) / (1.0 - m2) if m2 < 1.0 else np.ones_like(np.asarray(u, dtype=float))


def product(a: Along | None, b: Along | None, size: int) -> Along | None:
    """The along of the entrywise product of independent tensors over the same ``size`` fixed entries."""
    if a is None or b is None:
        return None
    mean = 0.0 if 0.0 in (a.mean, b.mean) else None if None in (a.mean, b.mean) else a.mean * b.mean
    if a.cov is None and b.cov is None:
        return Along(mean)
    if a.mean is None or b.mean is None:
        return None
    return of_second(a.second(size) * b.second(size), mean)[1]


def summed(parts: list[tuple[Along | None, float]], size: int) -> Along | None:
    """The along of a sum of independent tensors (each part: its along and RMS) over the same ``size`` fixed entries:
    second moments add, with the cross terms of their means. The mean ratio and the deterministic case are decided on
    the exact rationals of the floats (rounded once); the fluctuations' covariance is summed in floats, apart from the
    exact squared summed mean, with the RMS scaled by a common power of 2 (the along is scale-free), so no square
    underflows or overflows on its own."""
    if any(a is None for a, _ in parts):
        return None
    means = [a.mean for a, _ in parts]
    if None in means:
        return Along() if all(a.cov is None for a, _ in parts) else None
    mean = sum(Fraction(m) * Fraction(r) for m, (_, r) in zip(means, parts))
    if all(a.cov is None for a, _ in parts):
        ms = _mean_square(parts)
        return Along(certified.times(mean, [(ms, Fraction(-1, 2))]) if ms > 0 else 0.0)
    if mean != 0 and all(abs(m) == 1 and (a.cov is None or not a.cov.any()) for m, (a, _) in zip(means, parts)):
        return Along(math.copysign(1.0, mean), np.zeros((size, size)))     # deterministic parts: so is the sum
    scale = -max(math.frexp(r)[1] for _, r in parts)
    rms = [math.ldexp(r, scale) for _, r in parts]
    total = sum(Fraction(m) * Fraction(r) for m, r in zip(means, rms))
    # the fluctuations and the squared summed mean apart: a small covariance never rides on cancelling mean terms
    fluctuations = sum(r * r * (float(1 - Fraction(m) ** 2) * np.eye(size) if a.cov is None else a.cov)
                       for (a, _), m, r in zip(parts, means, rms))
    ms = Fraction(float(np.mean(np.diag(fluctuations)))) + total ** 2
    if ms <= 0:
        return INDEPENDENT
    mean = certified.times(total, [(ms, Fraction(-1, 2))])
    return Along(mean, None if size == 1 else fluctuations / float(ms))


def _mean_square(parts: list[tuple[Along, float]]) -> Fraction:
    """The exact mean square of a sum of independent tensors with derived means (each part: its along and RMS)."""
    mean = sum(Fraction(a.mean) * Fraction(r) for a, r in parts)
    return sum(Fraction(r) ** 2 * (1 - Fraction(a.mean) ** 2) for a, r in parts) + mean ** 2


def sum_rms(parts: list[tuple[Along, float]]) -> float:
    """The RMS of a sum of independent tensors with derived means (each part: its along and RMS), rounded once."""
    ms = _mean_square(parts)
    return certified.product([(ms, Fraction(1, 2))]) if ms > 0 else 0.0


def sum_across(parts: list[tuple[Along, float]], rms: float, rho: float) -> tuple[float, float]:
    """(RMS, correlation across positions) of a sum of two independent tensors with derived means (each part: its along
    and RMS) from its orthogonal reading (``rms``, ``rho``): both gain the cross term of the means, 2 E a E b."""
    total, cross = sum_rms(parts), 2.0 * math.prod(a.mean * r for a, r in parts)
    if not cross:
        return total, rho
    return total, max(-1.0, min(1.0, (rho * rms * rms + cross) / total ** 2)) if total else 0.0


def summand_cosines(parts: list[tuple[Along | None, float]]) -> list[tuple[float | None, bool]]:
    """(cos^2, oblique) between each independent summand x_i of y = sum x_i and y, per coordinate (each part: its along
    and RMS): cos^2 = (E x_i^2 + E x_i (E y - E x_i))^2 / (E x_i^2 E y^2), the cross term from the derived means
    (ms_i / ms_y where at most one summand may have a nonzero mean: no cross term); ``oblique`` where the cross term is
    nonzero, so y's direction is not x_i's plus an orthogonal part. cos^2 None where a cross term is not derived."""
    from .errors import FirstStepRefused
    means = [None if a is None else a.mean for a, _ in parts]
    squares = [Fraction(r) ** 2 for _, r in parts]          # exact throughout, rounded once per cos^2
    if sum(m is None or m != 0 for m in means) <= 1:
        ms = sum(squares)
        return [(float(square / ms) if ms > 0 else 0.0, False) for square in squares]
    if None in means:
        return [(None, False)] * len(parts)
    shares = [Fraction(m) * Fraction(r) for m, (_, r) in zip(means, parts)]
    total = sum(shares)
    ms = sum(square * (1 - Fraction(m) ** 2) for square, m in zip(squares, means)) + total ** 2
    out = []
    for share, square in zip(shares, squares):
        cross = share * (total - share)
        cosine = (square + cross) ** 2 / (square * ms) if square > 0 and ms > 0 else Fraction(0)
        if cosine > 1:          # Cauchy-Schwarz: a correlation of independent summands with their sum
            raise FirstStepRefused(f"a summand's squared cosine with its sum is {float(cosine):.6g} > 1: the "
                                   "summands' derived moments are inconsistent")
        out.append((float(cosine), cross != 0))
    return out

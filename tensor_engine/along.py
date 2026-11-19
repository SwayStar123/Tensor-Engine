"""Second moments of a tensor's entries along its fixed-size feature axes, which `step_constants.Stat` carries where
entries along such an axis are not independent: copies of one tensor (mHC's streams), their mixings and writes, a
Sinkhorn matrix, a gate's shared mean."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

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


def structured(along: Along | None) -> bool:
    """Whether entries along the fixed axes may be correlated beyond a shared mean (an explicit or underived
    covariance)."""
    return along is None or along.cov is not None


def fixed_dims(dims) -> tuple:
    """The dims of fixed size (no scaling), in order."""
    return tuple(d for d in dims if not d.size.powers)


def fixed_size(dims, ctx) -> int:
    """The flattened size of ``dims``' fixed axes at the context's shape."""
    return ctx.numel(fixed_dims(dims))


def identical_axes(along: Along | None, dims, ctx) -> frozenset[int]:
    """Indices of fixed axes with zero mean square difference between adjacent entries."""
    fixed = [(i, d) for i, d in enumerate(dims) if not d.size.powers]
    if along is None or not fixed:
        return frozenset()
    if along.cov is None:
        return frozenset(i for i, d in fixed if along.mean in (-1.0, 1.0) or ctx.size(d) == 1)
    grid = np.arange(len(along.cov)).reshape(tuple(ctx.size(d) for _, d in fixed))
    diagonal = np.diag(along.cov)
    identical = []
    for axis, (i, _) in enumerate(fixed):
        entries = np.moveaxis(grid, axis, 0)
        a, b = entries[:-1], entries[1:]
        total = diagonal[a] + diagonal[b]
        if np.all(np.abs(total - 2 * along.cov[a, b]) <= 8 * np.finfo(float).eps * total):
            identical.append(i)
    return frozenset(identical)


def checked_entries(size: int) -> bool:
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
    second moments add, with the cross terms of their means."""
    if any(a is None for a, _ in parts):
        return None
    means = [a.mean for a, _ in parts]
    if None in means:
        return Along() if all(a.cov is None for a, _ in parts) else None
    mean = sum(m * r for m, (_, r) in zip(means, parts))
    if all(a.cov is None for a, _ in parts):
        total = sum_rms(parts)
        return Along(mean / total if total > 0 else 0.0)
    second = sum(r * r * a.second(size) for a, r in parts) + (mean ** 2 - sum((m * r) ** 2 for m, (_, r) in zip(
        means, parts)))
    return of_second(second, mean)[1]


def sum_rms(parts: list[tuple[Along, float]]) -> float:
    """The RMS of a sum of independent tensors with derived means (each part: its along and RMS)."""
    mean = sum(a.mean * r for a, r in parts)
    return math.sqrt(sum(r * r * (1.0 - a.mean ** 2) for a, r in parts) + mean ** 2)


def summand_cosines(parts: list[tuple[Along | None, float]]) -> list[tuple[float | None, bool]]:
    """(cos^2, oblique) between each independent summand x_i of y = sum x_i and y, per coordinate (each part: its along
    and RMS): cos^2 = (E x_i^2 + E x_i (E y - E x_i))^2 / (E x_i^2 E y^2), the cross term from the derived means
    (ms_i / ms_y where at most one summand may have a nonzero mean: no cross term); ``oblique`` where the cross term is
    nonzero, so y's direction is not x_i's plus an orthogonal part. cos^2 None where a cross term is not derived."""
    from .errors import FirstStepRefused
    means = [None if a is None else a.mean for a, _ in parts]
    if sum(m is None or m != 0.0 for m in means) <= 1:
        ms = sum(r * r for _, r in parts)
        return [(r * r / ms if ms > 0 else 0.0, False) for _, r in parts]
    if None in means:
        return [(None, False)] * len(parts)
    total = sum(m * r for m, (_, r) in zip(means, parts))
    ms = sum_rms(parts) ** 2
    out = []
    for m, (_, r) in zip(means, parts):
        cross = m * r * (total - m * r)
        cosine = (r * r + cross) ** 2 / (r * r * ms) if r > 0 and ms > 0 else 0.0
        if cosine > 1.0 + 1e-9:         # Cauchy-Schwarz: a correlation of independent summands with their sum
            raise FirstStepRefused(f"a summand's squared cosine with its sum is {cosine:.6g} > 1: the summands' "
                                   "derived moments are inconsistent")
        out.append((min(cosine, 1.0), cross != 0.0))
    return out

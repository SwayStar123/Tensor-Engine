"""Second moments of a tensor's entries along its fixed-size feature axes, which `step_constants.Stat` carries where
entries along such an axis are not independent: copies of one tensor (mHC's streams), their mixings and writes, a
Sinkhorn matrix, a gate's shared mean."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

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
    # independent entries' law: standard normal draws -> entry values over the RMS (None: not derived)
    law: Callable[[np.ndarray], np.ndarray] | None = field(default=None, compare=False)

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
GAUSSIAN = Along(0.0, law=lambda z: z)        # independent zero-mean Gaussian entries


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


@dataclass(frozen=True)
class Energy:
    """A tensor's per-use mean square over its feature coordinates, in the width limit, over its mean: ``samples`` its
    law on a fixed quasi-random draw of the gates it varies with (None: concentrated, as a normalisation reads it);
    ``scale`` the draw's per-use scalar S (E S^2 = 1) where the tensor is S times one of concentrated energy independent
    of it (None: not of that form); ``derived`` False where it varies by a law not derived."""
    samples: np.ndarray | None = field(default=None, compare=False)
    scale: np.ndarray | None = field(default=None, compare=False)
    derived: bool = True


CONCENTRATED = Energy()
UNDERIVED_ENERGY = Energy(derived=False)
DRAWS = 1 << 12                 # the quasi-random draws an energy's law is read on


def gate_draws(name: str, count: int) -> np.ndarray:
    """``DRAWS`` x ``count`` standard normals: scrambled Sobol, seeded by ``name`` (independent across the ops)."""
    import zlib

    from scipy.stats import norm, qmc
    points = qmc.Sobol(count, scramble=True, seed=zlib.crc32(name.encode())).random(DRAWS)
    return norm.ppf(np.clip(points, 1e-12, 1 - 1e-12))


def _normalised(energy: np.ndarray, scale: np.ndarray | None = None) -> Energy:
    mean = float(energy.mean())
    return Energy(energy / mean, None if scale is None else scale / math.sqrt(mean))


def copied_energy(x, entries: int, name: str) -> Energy:
    """The energy of ``entries`` independent entries of ``x`` (a `step_constants.Stat`, its law `Along.law`) copied
    along growing axes: the mean of their squares; not derived for correlated entries or a law not derived."""
    if structured(x.along) or x.along.law is None:
        return UNDERIVED_ENERGY
    return _normalised(np.mean(x.along.law(gate_draws(name, entries)) ** 2, axis=1))


def read_energy(w, entries: int, name: str) -> Energy:
    """The energy of sum_o w_o v for ``entries`` independent weights of law ``w.along.law`` and copies v of one
    concentrated vector: S^2 with S the weights' sum."""
    if structured(w.along) or w.along.law is None:
        return UNDERIVED_ENERGY
    total = np.sum(w.along.law(gate_draws(name, entries)), axis=1)
    return _normalised(total ** 2, total)


def shifted_energy(x, c: float) -> Energy:
    """The energy of x + c: concentrated for x of concentrated energy; for x = S v (`Energy.scale`) with v's mean
    derived, S^2 ms_v + 2 c S mu_v + c^2 per use."""
    e = x.energy
    if e.derived and e.samples is None:
        return CONCENTRATED
    if e.scale is None or x.along is None or x.along.mean is None:
        return UNDERIVED_ENERGY
    mean_scale = float(e.scale.mean())
    if mean_scale == 0.0:
        return UNDERIVED_ENERGY
    mu = x.along.mean * x.rms / mean_scale           # E x = E S mu_v, and ms_v = E x^2 (E S^2 = 1)
    return _normalised(e.scale ** 2 * x.rms ** 2 + 2 * c * mu * e.scale + c * c)


def product_energy(a: Energy, b: Energy) -> Energy:
    """The energy of the entrywise product of independent tensors: the product of their energies on independent
    draws."""
    if not (a.derived and b.derived):
        return UNDERIVED_ENERGY
    if a.samples is None or b.samples is None:
        return b if a.samples is None else a
    scale = None if a.scale is None or b.scale is None else a.scale * b.scale
    return _normalised(a.samples * b.samples, scale)


def summed_energy(parts: list[tuple[Energy, Along | None, float]]) -> Energy:
    """The energy of a sum of independent tensors (each part: its energy, along and RMS): their energies add where
    the cross term concentrates (at most one part of a mean not known zero varies per use); not derived otherwise."""
    if all(e.derived and e.samples is None for e, _, _ in parts):
        return CONCENTRATED
    meaned = [a is None or a.mean is None or a.mean != 0.0 for _, a, _ in parts]
    varying = [not e.derived or e.samples is not None for e, _, _ in parts]
    if not all(e.derived for e, _, _ in parts) or (sum(meaned) > 1 and any(m and v for m, v in zip(meaned, varying))):
        return UNDERIVED_ENERGY
    return _normalised(sum(r * r * (1.0 if e.samples is None else e.samples) for e, _, r in parts))

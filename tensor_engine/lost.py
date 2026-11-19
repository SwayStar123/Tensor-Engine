"""Moments of the directions removed from a gradient, in its tensor's fixed-row coordinates."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .along import ALONG_ENTRIES
from .errors import FirstStepRefused


@dataclass(frozen=True, eq=False)
class Lost:
    """Removed moments relative to a conditionally isotropic base, including the ambient covariance deficit."""

    cross: np.ndarray | None = field(default=None, repr=False)
    self_: np.ndarray | None = field(default=None, repr=False)
    deficit: np.ndarray | None = field(default=None, repr=False)
    own_only: bool = False

    @property
    def empty(self) -> bool:
        return self.cross is None

    @property
    def kept(self) -> float:
        return 1.0 if self.deficit is None else 1.0 - float(np.diag(self.deficit).mean())

    def covariance(self, sigma: np.ndarray) -> np.ndarray:
        return sigma if self.deficit is None else sigma - self.deficit


def supported(rows: int) -> bool:
    return rows * rows <= ALONG_ENTRIES


def unmapped(lost: Lost | None) -> Lost | None:
    """An underived map can carry an empty loss when it creates no directions of its own."""
    return lost if lost is not None and lost.empty else None


def directed_terms(lost: Lost, sigma: np.ndarray, gram: np.ndarray):
    """The four contributions before cancellation, in probe coordinates."""
    base = np.einsum("fs,qp->fqsp", sigma, gram)
    if lost.empty:
        return (base,)

    def probe(moment):
        return np.einsum("pq,fpst,tu->fqsu", gram, moment, gram, optimize=True)

    cross = probe(lost.cross)
    return base, -cross, -cross.transpose(2, 3, 0, 1), probe(lost.self_)


def directed(lost: Lost, sigma: np.ndarray, gram: np.ndarray) -> np.ndarray:
    """Second moments of the gradient against all fixed-row probes."""
    return sum(directed_terms(lost, sigma, gram))


def mapped(lost: Lost | None, left: np.ndarray, right: np.ndarray, *, own: bool = False) -> Lost | None:
    if lost is None or lost.empty:
        return lost
    if (lost.own_only and not own) or not supported(max(left.shape[0], right.shape[0])):
        return None
    out = transformed(lost, lambda a: np.einsum("fi,qj,sk,pl,ijkl->fqsp", left, right, left, right, a,
                                               optimize=True))
    return replace(out, deficit=None if lost.deficit is None else left @ lost.deficit @ left.T)


def transformed(lost: Lost, transform) -> Lost:
    return replace(lost, cross=transform(lost.cross), self_=transform(lost.self_))


def directions(gram: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Group directions as columns of flattened coordinate vectors, unit under the Gram."""
    diagonal = np.eye(len(gram))[:, :, None] * groups[:, None, :]
    norm = np.sqrt(np.einsum("fqk,qp,fpk->k", diagonal, gram, diagonal))
    return (diagonal / np.where(norm > 0, norm, 1.0)).reshape(gram.size, -1)


def shares(lost: Lost, sigma: np.ndarray, gram: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """The directed second moment along each group direction."""
    z = _probes(gram, unit)
    base = np.einsum("ik,ik->k", unit, _covariance(sigma, gram, z))
    if lost.empty:
        return base
    cross, self_ = (np.einsum("ik,ij,jk->k", z, a.reshape(gram.size, gram.size), z, optimize=True)
                    for a in (lost.cross, lost.self_))
    moment = base - 2 * cross + self_
    rounding = (2 * gram.size + 3) * np.finfo(float).eps
    tolerance = rounding / (1 - rounding) * (np.abs(base) + 2 * np.abs(cross) + np.abs(self_))
    if np.any(moment < -tolerance):
        raise FirstStepRefused("lost directions give a negative variance along a normalised group")
    return np.where(moment <= tolerance, 0.0, moment)


def normalised(lost: Lost, sigma: np.ndarray, gram: np.ndarray, groups: np.ndarray, t, width: float, *,
               variance: float = 0.0, centre: float = 0.0) -> Lost:
    """Add K(b - l) to the lost part before applying the group gains."""
    if not (np.any(t) or variance or centre):
        return lost
    unit = directions(gram, groups)
    z = _probes(gram, unit)
    u = unit * t
    base = _covariance(sigma, gram, z)
    shape = (*gram.shape, *gram.shape)
    a, b = (0.0, 0.0) if lost.empty else (lost.cross.reshape(gram.size, gram.size),
                                          lost.self_.reshape(gram.size, gram.size))
    az, bz, atz = (0.0, 0.0, 0.0) if lost.empty else (a @ z, b @ z, a.T @ z)
    cross = (base - az) @ u.T
    both = 0.0 if lost.empty else (atz - bz) @ u.T
    projected = z.T @ (base - az - atz + bz)
    self_ = both + np.transpose(both) + u @ projected @ u.T
    if variance:
        self_ += variance * (unit @ projected @ unit.T)
    deficit = np.einsum("fqsp,qp->fs", (cross + cross.T - self_).reshape(shape), gram) / width
    deficit += centre * lost.covariance(sigma)
    if lost.deficit is not None:
        deficit += lost.deficit
    return Lost((a + cross).reshape(shape), (b + self_).reshape(shape), deficit, lost.own_only)


def _probes(gram, unit):
    return np.einsum("qp,fpk->fqk", gram, unit.reshape(*gram.shape, -1)).reshape(unit.shape)


def _covariance(sigma, gram, z):
    return np.einsum("fs,sqk->fqk", sigma, z.reshape(*gram.shape, -1)).reshape(z.shape)


def merged(parts, weights) -> Lost:
    def combine(field):
        terms = [w * a for p, w in zip(parts, weights) if (a := getattr(p, field)) is not None]
        return sum(terms) if terms else None

    return Lost(combine("cross"), combine("self_"), combine("deficit"), any(p.own_only for p in parts))

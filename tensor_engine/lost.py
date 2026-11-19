"""Moments of the directions removed from a gradient, in its tensor's fixed-row coordinates."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .along import ALONG_ENTRIES


@dataclass(frozen=True, eq=False)
class Lost:
    """Base–lost cross moment and lost–lost moment, indexed by (row, probe row) twice."""

    cross: np.ndarray | None = field(default=None, repr=False)
    self_: np.ndarray | None = field(default=None, repr=False)

    @property
    def empty(self) -> bool:
        return self.cross is None and self.self_ is None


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
        return 0.0 if moment is None else np.einsum("pq,fpst,tu->fqsu", gram, moment, gram, optimize=True)

    cross = probe(lost.cross)
    return base, -cross, -np.transpose(cross, (2, 3, 0, 1)) if lost.cross is not None else 0.0, probe(lost.self_)


def directed(lost: Lost, sigma: np.ndarray, gram: np.ndarray) -> np.ndarray:
    """Second moments of the gradient against all fixed-row probes."""
    return sum(directed_terms(lost, sigma, gram))


def mapped(lost: Lost | None, left: np.ndarray, right: np.ndarray, ratio: float = 1.0) -> Lost | None:
    """Apply V -> left V right.T on both moment factors."""
    return transformed(lost, max(left.shape[0], right.shape[0]),
                       lambda a: ratio * np.einsum("fi,qj,sk,pl,ijkl->fqsp", left, right, left, right, a,
                                                   optimize=True))


def transformed(lost: Lost | None, rows: int, transform) -> Lost | None:
    """Apply the same pairwise coordinate transform to both moments."""
    if lost is None or not supported(rows):
        return None
    return Lost(*(None if a is None else transform(a) for a in (lost.cross, lost.self_)))


def directions(gram: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Group directions as columns of flattened coordinate vectors, unit under the Gram."""
    diagonal = np.eye(len(gram))[:, :, None] * groups[:, None, :]
    norm = np.sqrt(np.einsum("fqk,qp,fpk->k", diagonal, gram, diagonal))
    return (diagonal / np.where(norm > 0, norm, 1.0)).reshape(gram.size, -1)


def shares(lost: Lost, sigma: np.ndarray, gram: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """The directed second moment along each group direction."""
    z = _probes(gram, unit)
    base = np.einsum("ik,ik->k", unit, _covariance(sigma, gram, z))
    cross, self_ = (0.0 if a is None else np.einsum("ik,ij,jk->k", z, a.reshape(gram.size, gram.size), z,
                                                   optimize=True) for a in (lost.cross, lost.self_))
    return np.maximum(0.0, base - 2 * cross + self_)


def normalised(lost: Lost, sigma: np.ndarray, gram: np.ndarray, groups: np.ndarray, r) -> Lost:
    """Compose the group projections in units of the unchanged base covariance."""
    if not np.any(r):
        return lost
    unit = directions(gram, groups)
    z = _probes(gram, unit)
    u = unit * r
    base = _covariance(sigma, gram, z)
    shape = (*gram.shape, *gram.shape)
    cross = base @ u.T
    self_ = u @ (z.T @ base) @ u.T
    if lost.cross is not None:
        a = lost.cross.reshape(gram.size, gram.size)
        kept = a - (a @ z) @ u.T
        cross += kept
        both = u @ (z.T @ kept)
        self_ += both + both.T
    if lost.self_ is not None:
        b = lost.self_.reshape(gram.size, gram.size)
        kept = b - (b @ z) @ u.T
        self_ += kept - u @ (z.T @ kept)
    return Lost(cross.reshape(shape), self_.reshape(shape))


def _probes(gram, unit):
    return np.einsum("qp,fpk->fqk", gram, unit.reshape(*gram.shape, -1)).reshape(unit.shape)


def _covariance(sigma, gram, z):
    return np.einsum("fs,sqk->fqk", sigma, z.reshape(*gram.shape, -1)).reshape(z.shape)


def merged(parts, weights) -> Lost | None:
    """Independent paths add their lost moments in proportion to their energy."""
    if any(p is None for p in parts):
        return None

    def combine(field):
        terms = [w * a for p, w in zip(parts, weights) if (a := getattr(p, field)) is not None]
        return sum(terms) if terms else None

    return Lost(combine("cross"), combine("self_"))

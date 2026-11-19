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
    origins: frozenset = field(default=frozenset(), repr=False)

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


def _apply_axis(moment, matrix, axis):
    return np.moveaxis(np.tensordot(matrix, moment, axes=(1, axis)), 0, axis)


def directed_terms(lost: Lost, sigma: np.ndarray, gram: np.ndarray):
    """The four contributions before cancellation, in probe coordinates."""
    base = sigma[:, None, :, None] * gram[None, :, None, :]
    if lost.empty:
        return (base,)

    def probe(moment):
        return _apply_axis(_apply_axis(moment, gram.T, 3), gram.T, 1)

    cross = -probe(lost.cross)
    return base, cross, cross.transpose(2, 3, 0, 1), probe(lost.self_)


def directed_bound(lost: Lost, sigma: np.ndarray, gram: np.ndarray) -> np.ndarray:
    """`directed` over the factors' absolute values: the sum of its products' magnitudes, which bounds its rounding."""
    absolute = lost if lost.empty else replace(lost, cross=-np.abs(lost.cross), self_=np.abs(lost.self_))
    return sum(directed_terms(absolute, np.abs(sigma), np.abs(gram)))


def directed(lost: Lost, sigma: np.ndarray, gram: np.ndarray) -> np.ndarray:
    """Second moments of the gradient against all fixed-row probes."""
    return sum(directed_terms(lost, sigma, gram))


def mapped(lost: Lost | None, left: np.ndarray | None, right: np.ndarray | None) -> Lost | None:
    """Map the row and probe axes, with None leaving that pair of axes in place."""
    if lost is None or lost.empty:
        return lost
    rows = lost.cross.shape[0] if left is None else left.shape[0]
    probes = lost.cross.shape[1] if right is None else right.shape[0]
    if lost.own_only or not supported(max(rows, probes)):
        return None

    def transform(a):
        if right is not None:
            a = _apply_axis(_apply_axis(a, right, 3), right, 1)
        if left is not None:
            a = _apply_axis(_apply_axis(a, left, 2), left, 0)
        return a

    deficit = lost.deficit
    if deficit is not None and left is not None:
        deficit = left @ deficit @ left.T
    return replace(transformed(lost, transform), deficit=deficit)


def permuted(lost: Lost, order: np.ndarray) -> Lost:
    """Apply the same permutation to the rows and their probes."""
    indices = np.ix_(order, order, order, order)
    deficit = None if lost.deficit is None else lost.deficit[np.ix_(order, order)]
    return replace(transformed(lost, lambda a: a[indices]), deficit=deficit)


def rescaled(lost: Lost, left: np.ndarray, right: np.ndarray) -> Lost:
    """Apply diagonal gains to the rows and probes."""
    if lost.empty:
        return lost
    pair = np.outer(left, right)
    deficit = None if lost.deficit is None else left[:, None] * lost.deficit * left
    return replace(transformed(lost, lambda a: a * pair[:, :, None, None] * pair), deficit=deficit)


def transformed(lost: Lost, transform) -> Lost:
    return replace(lost, cross=transform(lost.cross), self_=transform(lost.self_))


class Projection:
    """Products shared by the group variance and the normalisation update."""

    def __init__(self, lost: Lost, sigma: np.ndarray, gram: np.ndarray, groups: np.ndarray):
        self.lost, self.sigma, self.gram = lost, sigma, gram
        # Each group's direction is diagonal, so only the Gram diagonal enters its norm.
        norm = np.sqrt(gram.diagonal() @ np.square(groups, dtype=float))
        diagonal = groups / np.where(norm > 0, norm, 1.0)
        unit = np.zeros((*gram.shape, groups.shape[1]))
        rows = np.arange(len(gram))
        unit[rows, rows] = diagonal
        shape = (gram.size, groups.shape[1])
        z = diagonal[:, None, :] * gram.T[:, :, None]
        self.unit, self.z = unit.reshape(shape), z.reshape(shape)
        self.base = np.einsum("fs,sqk->fqk", sigma, z).reshape(shape)
        self.cross, self.self_ = 0.0, 0.0
        self.cross_probe, self.self_probe = 0.0, 0.0
        if not lost.empty:
            self.cross = lost.cross.reshape(gram.size, gram.size)
            self.self_ = lost.self_.reshape(gram.size, gram.size)
            self.cross_probe, self.self_probe = self.cross @ self.z, self.self_ @ self.z

    def base_shares(self) -> np.ndarray:
        return np.einsum("ik,ik->k", self.unit, self.base)

    def shares(self) -> np.ndarray:
        """The directed second moment along each group direction."""
        base = self.base_shares()
        if self.lost.empty:
            return base
        cross, self_ = (np.einsum("ik,ik->k", self.z, a) for a in (self.cross_probe, self.self_probe))
        moment = base - 2 * cross + self_
        rounding = (2 * self.gram.size + 3) * np.finfo(float).eps
        tolerance = rounding / (1 - rounding) * (np.abs(base) + 2 * np.abs(cross) + np.abs(self_))
        if np.any(moment < -tolerance):
            raise FirstStepRefused("lost directions give a negative variance along a normalised group")
        return np.where(moment <= tolerance, 0.0, moment)

    def normalised(self, t, width: float, origin, *, variance: float = 0.0, centre: float = 0.0) -> Lost:
        """Add K(b - l) to the lost part before applying the group gains."""
        lost, gram = self.lost, self.gram
        if not (np.any(t) or variance or centre):
            return lost
        u = self.unit * t
        shape = (*gram.shape, *gram.shape)
        transpose_probe = 0.0 if lost.empty else self.cross.T @ self.z
        residual = self.base - self.cross_probe
        cross = residual @ u.T
        both = 0.0 if lost.empty else (transpose_probe - self.self_probe) @ u.T
        projected = self.z.T @ (residual - transpose_probe + self.self_probe)
        self_ = both + np.transpose(both) + u @ projected @ u.T
        if variance:
            self_ += variance * (self.unit @ projected @ self.unit.T)
        deficit = np.einsum("fqsp,qp->fs", (cross + cross.T - self_).reshape(shape), gram) / width
        deficit += centre * lost.covariance(self.sigma)
        if lost.deficit is not None:
            deficit += lost.deficit
        count = self.unit.shape[1]
        groups = range(count) if variance or centre else np.flatnonzero(np.broadcast_to(t, (count,)))
        origins = lost.origins | frozenset((origin, int(group)) for group in groups)
        return Lost((self.cross + cross).reshape(shape), (self.self_ + self_).reshape(shape), deficit,
                    lost.own_only, origins)


def merged(parts, weights) -> Lost | None:
    origins = set()
    for part in parts:
        if not origins.isdisjoint(part.origins):
            return None
        origins.update(part.origins)

    def combine(field):
        terms = [w * a for p, w in zip(parts, weights) if (a := getattr(p, field)) is not None]
        return sum(terms) if terms else None

    return Lost(combine("cross"), combine("self_"), combine("deficit"), any(p.own_only for p in parts),
                frozenset(origins))

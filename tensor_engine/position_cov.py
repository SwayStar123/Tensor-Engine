"""A tensor's second moments across its positions: what `Primitive.predict` maps.

K_tu = E[x_t x_u] (uncentred, averaged over the tensor's other coordinates) for its T positions: a power per position,
and the covariance of two distinct positions kept in groups the graph makes exchangeable (every two distinct positions
of one pair of groups covary alike), so the cross part is G x G (`cross`). Inputs and unmasked attention keep one group
(the old scalar rms and rho), a block mask one per block; causal or windowed rows, a rope or a short convolution make
each position its own. A covariance of more than `MAX_GROUPS` groups is refused, not summarised.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errors import DerivationError

MAX_GROUPS = 4096       # G^2 float64 entries: 128 MiB at the cap


@dataclass(frozen=True, eq=False)
class PositionCov:
    """E[x_t x_u] over T positions: ``power`` (T,) E x_t^2 (NaN for a tensor whose moments are not predicted, e.g.
    softmax weights), ``groups`` (T,) each position's group and ``cross`` (G, G) the covariance of two distinct positions
    of those groups; at one position its entry is the covariance between two sequences' positions."""
    groups: np.ndarray
    cross: np.ndarray
    power: np.ndarray

    def __post_init__(self):
        if len(self.cross) > MAX_GROUPS:
            raise DerivationError(f"a position covariance of {len(self.cross)} exchangeable groups exceeds the cap of "
                                  f"{MAX_GROUPS} ({MAX_GROUPS ** 2 * 8 >> 20} MiB)")

    @classmethod
    def exchangeable(cls, positions: int, rms: float, rho: float) -> "PositionCov":
        """Every position of RMS ``rms``, every two of correlation ``rho``."""
        return cls(np.zeros(positions, dtype=np.int64), np.array([[rms * rms * rho]]), np.full(positions, rms * rms))

    @classmethod
    def from_matrix(cls, matrix: np.ndarray, keys: np.ndarray | None = None) -> "PositionCov":
        """The covariance ``matrix`` (T, T), positions grouped by equal rows of ``keys`` (None: each its own), which the
        caller derives as exchangeable."""
        matrix = np.asarray(matrix, dtype=float)
        if keys is None:
            return cls(np.arange(len(matrix)), matrix.copy(), np.diag(matrix).copy())
        groups, first, second = classes(keys)
        return cls(groups, matrix[np.ix_(first, second)], np.diag(matrix).copy())

    @classmethod
    def from_entries(cls, keys: np.ndarray, entry, power: np.ndarray) -> "PositionCov":
        """Positions grouped by equal rows of ``keys`` (exchangeable, as the caller derives) of ``power``:
        ``entry(rows, cols)`` the (m, n) covariances of distinct positions, read at one or two members per group."""
        groups, first, second = classes(keys)
        cross = np.asarray(entry(first, first), dtype=float)
        np.fill_diagonal(cross, np.diag(np.asarray(entry(first, second), dtype=float)))
        return cls(groups, cross, np.asarray(power, dtype=float))

    @property
    def positions(self) -> int:
        return len(self.groups)

    @property
    def sizes(self) -> np.ndarray:
        return np.bincount(self.groups, minlength=len(self.cross))

    @property
    def exchangeable_positions(self) -> bool:
        """One group, one power: the covariance is (rms, rho) at any position count."""
        return len(self.cross) == 1 and bool(np.all(self.power == self.power[0]))

    @property
    def uncorrelated(self) -> bool:
        """No two distinct positions covary."""
        distinct = ~np.eye(len(self.cross), dtype=bool)
        distinct[np.diag_indices(len(self.cross))] = self.sizes > 1
        return not np.any(self.cross[distinct])

    @property
    def rms(self) -> float:
        return math.sqrt(float(self.power.mean()))

    @property
    def rho(self) -> float:
        """The correlation a consumer reads as a uniform off-diagonal covariance rho rms^2:
        Sum_{t != u} K_tu / ((T - 1) Sum_t K_tt); at one position cross / power (between sequences, as `step_constants`
        reads a one-position pass)."""
        n = self.sizes.astype(float)
        total = float(self.power.sum())
        if self.positions == 1:
            return float(self.cross[0, 0] / self.power[0]) if self.power[0] > 0 else 0.0
        if total <= 0:
            return 0.0
        return float((n @ self.cross @ n - n @ np.diag(self.cross)) / ((self.positions - 1) * total))

    def matrix(self) -> np.ndarray:
        """The dense (T, T) covariance."""
        k = self.cross[np.ix_(self.groups, self.groups)]
        np.fill_diagonal(k, self.power)
        return k

    def normalised(self) -> np.ndarray:
        """`matrix` over its mean power: unit mean diagonal (`use_kernels.Uses.within`)."""
        return self.matrix() / (self.rms ** 2)

    def resized(self, positions: int) -> "PositionCov":
        """An exchangeable covariance over ``positions`` (it reads no count); any other is refused."""
        if positions == self.positions:
            return self
        if not self.exchangeable_positions:
            raise DerivationError(f"a covariance over {self.positions} positions read at {positions}")
        return PositionCov(np.zeros(positions, dtype=np.int64), self.cross, np.full(positions, self.power[0]))

    def homogeneous(self) -> "PositionCov":
        """The same covariance with groups of one power (a singleton's cross entry its power, except at one position)."""
        groups, first, _ = classes(np.stack([self.groups, self.power], axis=1))
        cross = self.cross[np.ix_(self.groups[first], self.groups[first])]
        if self.positions > 1:
            single = np.bincount(groups) == 1
            cross[single, single] = self.power[first][single]
        return PositionCov(groups, cross, self.power)

    def map(self, pair) -> "PositionCov":
        """Entrywise ``pair(P_t, P_u, K_tu)`` (vectorised; a position-wise function of independent draws)."""
        h = self.homogeneous()
        p = h.power[classes(h.groups[:, None])[1]]          # each group's power
        return PositionCov(h.groups, np.asarray(pair(p[:, None], p[None, :], h.cross), dtype=float),
                           np.asarray(pair(h.power, h.power, h.power), dtype=float))

    def plus(self, other: "PositionCov", weight: float = 1.0) -> "PositionCov":
        """K + ``weight`` K_other: an independent part added."""
        groups, (i, j) = refined([self, other])
        return PositionCov(groups, self.cross[np.ix_(i, i)] + weight * other.cross[np.ix_(j, j)],
                           self.power + weight * other.power)

    def scaled(self, factor: float) -> "PositionCov":
        return combine([(factor * factor, self)])

    def plus_constant(self, value: float) -> "PositionCov":
        """Plus a draw shared by every position, of second moment ``value``."""
        return PositionCov(self.groups, self.cross + value, self.power + value)

    def with_power(self, power: np.ndarray) -> "PositionCov":
        return PositionCov(self.groups, self.cross.copy(), np.asarray(power, dtype=float))


def classes(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(group of each position, a first and, where the group has one, a second member of each group) for positions
    grouped by equal rows of ``keys``."""
    keys = np.asarray(keys).reshape(len(keys), -1)
    _, first, groups = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    groups = groups.reshape(-1)
    second = first.copy()
    for g in np.flatnonzero(np.bincount(groups) > 1):
        second[g] = np.flatnonzero(groups == g)[1]
    return groups, first, second


def refined(covs) -> tuple[np.ndarray, list[np.ndarray]]:
    """The groups no operand's groups split (their common refinement) and each operand's group of each."""
    lengths = {c.positions for c in covs}
    if len(lengths) != 1:
        raise DerivationError(f"position covariances over different position counts {sorted(lengths)}")
    if all(len(c.cross) == 1 for c in covs):
        return covs[0].groups, [np.zeros(1, dtype=np.int64) for _ in covs]
    groups, first, _ = classes(np.stack([c.groups for c in covs], axis=1))
    return groups, [c.groups[first] for c in covs]


def combine(terms) -> "PositionCov":
    """Sum_i w_i K_i of ``terms`` (weight, `PositionCov`): independent parts added, rescaled."""
    groups, index = refined([c for _, c in terms])
    cross = sum(w * c.cross[np.ix_(i, i)] for (w, c), i in zip(terms, index))
    power = sum(w * c.power for w, c in terms)
    return PositionCov(groups, np.asarray(cross, dtype=float), np.asarray(power, dtype=float))


def hadamard(a: PositionCov, b: PositionCov, factor: float = 1.0) -> PositionCov:
    """``factor`` K_a o K_b: the entrywise product of independent tensors' covariances."""
    groups, (i, j) = refined([a, b])
    return PositionCov(groups, factor * a.cross[np.ix_(i, i)] * b.cross[np.ix_(j, j)], factor * a.power * b.power)


def unit_positions(a, b, k):
    """`PositionCov.map`'s pair for each position scaled to unit power (a zero position stays zero)."""
    d = np.sqrt(a * b)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, k / d, 0.0)


def gaussian_map(label: str, cov: PositionCov, reading) -> PositionCov:
    """f applied entrywise to Gaussian entries of covariance ``cov``: E f(x_t) f(x_u) (`constants.gaussian_pairs`, whose
    ``reading`` gives f), E f(x_t)^2 at each position's power."""
    from .constants import gaussian_pairs
    h = cov.homogeneous()
    p = h.power[classes(h.groups[:, None])[1]]
    second = {x: reading[2](x) for x in np.unique(h.power)}
    return PositionCov(h.groups, gaussian_pairs(label, reading, p, p, h.cross), np.array([second[x] for x in h.power]))

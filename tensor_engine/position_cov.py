"""A tensor's second moments across its positions: the `Moments` `Primitive.predict` maps.

K_tu = E[x_t x_u] (uncentred, averaged over the tensor's other coordinates) for its T positions. Positions are kept in
groups the graph makes exchangeable: within a group every position has one power and every two distinct positions one
covariance, so K is G x G (`cross`) plus a power per group (`power`). Inputs and unmasked attention keep one group (the
old scalar rms and rho), a block mask one per block; causal or windowed rows, a rope or a short convolution make each
position its own. A covariance of more than `MAX_GROUPS` groups is refused, not summarised.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errors import DerivationError

MAX_GROUPS = 4096       # G^2 float64 entries: 128 MiB at the cap


@dataclass(frozen=True, eq=False)
class PositionCov:
    """E[x_t x_u] over T positions in G exchangeable groups: ``groups`` (T,) the group of each position, ``cross`` (G, G)
    the covariance of two distinct positions of those groups (a singleton's diagonal entry is its power, except at one
    position, where it is the covariance between two sequences' positions), ``power`` (G,)
    E x_t^2 (NaN for a tensor whose moments are not predicted, e.g. softmax weights)."""
    groups: np.ndarray
    cross: np.ndarray
    power: np.ndarray

    def __post_init__(self):
        if len(self.power) > MAX_GROUPS:
            raise DerivationError(f"a position covariance of {len(self.power)} exchangeable groups exceeds the cap of "
                                  f"{MAX_GROUPS} ({MAX_GROUPS ** 2 * 8 >> 20} MiB)")
        if len(self.groups) > 1:       # one position's own entry is its power (at one, `rho` reads it across sequences)
            single = self.sizes == 1
            self.cross[single, single] = self.power[single]

    @classmethod
    def exchangeable(cls, positions: int, rms: float, rho: float) -> "PositionCov":
        """Every position of RMS ``rms``, every two of correlation ``rho``."""
        return cls(np.zeros(positions, dtype=np.int64), np.array([[rms * rms * rho]]), np.array([rms * rms]))

    @classmethod
    def from_matrix(cls, matrix: np.ndarray, keys: np.ndarray | None = None) -> "PositionCov":
        """The covariance ``matrix`` (T, T), positions grouped by equal rows of ``keys`` (None: each its own), which the
        caller derives as exchangeable."""
        matrix = np.asarray(matrix, dtype=float)
        if keys is None:
            return cls(np.arange(len(matrix)), matrix.copy(), np.diag(matrix).copy())
        groups, first, second = classes(keys)
        return cls(groups, matrix[np.ix_(first, second)], np.diag(matrix)[first].copy())

    @classmethod
    def from_entries(cls, keys: np.ndarray, entry, power) -> "PositionCov":
        """Positions grouped by equal rows of ``keys`` (exchangeable, as the caller derives): ``entry(rows, cols)`` the
        (m, n) covariances of distinct positions, ``power(rows)`` their powers, read at one or two members per group."""
        groups, first, second = classes(keys)
        cross = np.asarray(entry(first, first), dtype=float)
        np.fill_diagonal(cross, np.diag(np.asarray(entry(first, second), dtype=float)))
        return cls(groups, cross, np.asarray(power(first), dtype=float))

    @property
    def positions(self) -> int:
        return len(self.groups)

    @property
    def sizes(self) -> np.ndarray:
        return np.bincount(self.groups, minlength=len(self.power))

    @property
    def exchangeable_positions(self) -> bool:
        return len(self.power) == 1

    @property
    def uncorrelated(self) -> bool:
        """No two distinct positions covary."""
        distinct = ~np.eye(len(self.power), dtype=bool)
        distinct[np.diag_indices(len(self.power))] = self.sizes > 1
        return not np.any(self.cross[distinct])

    @property
    def rms(self) -> float:
        return math.sqrt(float(self.sizes @ self.power) / self.positions)

    @property
    def rho(self) -> float:
        """The correlation a consumer reads as a uniform off-diagonal covariance rho rms^2:
        Sum_{t != u} K_tu / ((T - 1) Sum_t K_tt); at one position its group's cross / power (between sequences, as
        `step_constants` reads a one-position pass)."""
        n = self.sizes.astype(float)
        total = float(n @ self.power)
        if self.positions == 1:
            return float(self.cross[0, 0] / self.power[0]) if self.power[0] > 0 else 0.0
        if total <= 0:
            return 0.0
        return float((n @ self.cross @ n - n @ np.diag(self.cross)) / ((self.positions - 1) * total))

    def matrix(self) -> np.ndarray:
        """The dense (T, T) covariance."""
        k = self.cross[np.ix_(self.groups, self.groups)]
        np.fill_diagonal(k, self.power[self.groups])
        return k

    def normalised(self) -> np.ndarray:
        """`matrix` over its mean power: unit mean diagonal (`use_kernels.Uses.within`)."""
        return self.matrix() / (self.rms ** 2)

    def map(self, pair) -> "PositionCov":
        """Entrywise ``pair(P_t, P_u, K_tu)`` (vectorised; a position-wise function of independent draws)."""
        p = self.power
        return PositionCov(self.groups, np.asarray(pair(p[:, None], p[None, :], self.cross), dtype=float),
                           np.asarray(pair(p, p, p), dtype=float))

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
    if all(c.exchangeable_positions for c in covs):
        return covs[0].groups, [np.zeros(1, dtype=np.int64) for _ in covs]
    groups, first, _ = classes(np.stack([c.groups for c in covs], axis=1))
    return groups, [c.groups[first] for c in covs]


def combine(terms) -> "PositionCov":
    """Sum_i w_i K_i of ``terms`` (weight, `PositionCov`): independent parts added, rescaled."""
    groups, index = refined([c for _, c in terms])
    cross = sum(w * c.cross[np.ix_(i, i)] for (w, c), i in zip(terms, index))
    power = sum(w * c.power[i] for (w, c), i in zip(terms, index))
    return PositionCov(groups, np.asarray(cross, dtype=float), np.asarray(power, dtype=float))


def hadamard(a: PositionCov, b: PositionCov, factor: float = 1.0) -> PositionCov:
    """``factor`` K_a o K_b: the entrywise product of independent tensors' covariances."""
    groups, (i, j) = refined([a, b])
    return PositionCov(groups, factor * a.cross[np.ix_(i, i)] * b.cross[np.ix_(j, j)], factor * a.power[i] * b.power[j])


def unit_positions(a, b, k):
    """`PositionCov.map`'s pair for each position scaled to unit power (a zero position stays zero)."""
    d = np.sqrt(a * b)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, k / d, 0.0)


def gaussian_map(label: str, cov: PositionCov, reading) -> PositionCov:
    """f applied entrywise to Gaussian entries of covariance ``cov``: E f(x_t) f(x_u) (`constants.gaussian_pairs`, whose
    ``reading`` gives f), E f(x_t)^2 at each position's power."""
    from .constants import gaussian_pairs
    p = cov.power
    return PositionCov(cov.groups, gaussian_pairs(label, reading, p, p, cov.cross), np.array([reading[2](x) for x in p]))

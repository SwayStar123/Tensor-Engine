"""Moments of the directions removed from a gradient, in fixed-row coordinates."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import wraps

import numpy as np

from .along import ALONG_ENTRIES, nonnegative, rounded
from .errors import FirstStepRefused

Key = tuple[str, int, int]
MAX_KEYS = 256


@dataclass(frozen=True, eq=False)
class Lost:
    """Carry ψ, χ and S in absolute units for g = b - sum(c_k psi_k), with signed covariance corrections allowed."""

    keys: tuple[Key, ...] = ()
    psi: np.ndarray | None = field(default=None, repr=False)
    chi: np.ndarray | None = field(default=None, repr=False)
    s: np.ndarray | None = field(default=None, repr=False)
    deficit: np.ndarray | None = field(default=None, repr=False)
    own_only: bool = False  # only the gradient's own row probes are derived
    stored: bool = False  # rows are individual stored entries in one common feature direction
    flat: bool = False    # whole-tensor probe only, after normalising independently within growing groups
    opaque: bool = False  # only the removed mean square is derived: no map may transport or read the directions

    @property
    def empty(self) -> bool:
        return not self.keys and not self.opaque

    @property
    def removed_ms(self) -> float:
        return 0.0 if self.deficit is None else float(np.diag(self.deficit).mean())

    def covariance(self, sigma: np.ndarray) -> np.ndarray:
        return sigma if self.deficit is None else sigma - self.deficit

    @property
    def unknown(self) -> bool:
        return False


class UnknownRead(FirstStepRefused):
    """A rule read the directions of an `Unknown` loss."""


# what a rule reads of a loss's directions (whether it has any included); an `Unknown` loss refuses each
DIRECTIONS = frozenset({"empty", "keys", "psi", "chi", "s", "deficit", "covariance"})


@dataclass(frozen=True, eq=False, kw_only=True, repr=False)
class Unknown(Lost):
    """Directions removed upstream that no rule derives: maps carry them, any read of them refuses with ``refusal``.
    Their removed mean square is not subtracted (no rule bounds it)."""

    refusal: str

    def __getattribute__(self, name):
        if name in DIRECTIONS:
            raise UnknownRead(object.__getattribute__(self, "refusal"))
        return object.__getattribute__(self, name)

    @property
    def removed_ms(self) -> float:
        return 0.0

    @property
    def unknown(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"Unknown({object.__getattribute__(self, 'refusal')!r})"


def carries_unknown(f):
    """A map of lost directions hands an `Unknown` loss on unchanged."""
    @wraps(f)
    def carried(lost, *args, **kwargs):
        return lost if lost is not None and lost.unknown else f(lost, *args, **kwargs)
    return carried


def supported(rows: int) -> bool:
    return rows * rows <= ALONG_ENTRIES


def only_if_empty(lost: Lost | None) -> Lost | None:
    """Keep a derived empty loss through a map with no coefficient rule."""
    return lost if lost is not None and not lost.unknown and lost.empty else None


def directed(lost: Lost, sigma: np.ndarray, gram: np.ndarray) -> np.ndarray:
    """Second moments against all row probes."""
    base = sigma[:, None, :, None] * gram[None, :, None, :]
    if lost.empty:
        return base
    p = (lost.psi @ gram).reshape(len(lost.keys), -1)
    h = (lost.chi @ gram).reshape(len(lost.keys), -1)
    cross = h.T @ p
    result = base.reshape(cross.shape)
    result -= cross
    result -= cross.T
    result += p.T @ (lost.s @ p)
    return result.reshape(base.shape)


def directed_bound(lost: Lost, sigma: np.ndarray, gram: np.ndarray,
                   right: np.ndarray | None) -> tuple[np.ndarray, int]:
    """Absolute products and rounding depth for the diagonal's chained contractions."""
    base = np.outer(np.abs(sigma.diagonal()), np.abs(gram.diagonal()))
    if lost.empty:
        return base, 1
    depth = len(gram)
    probe = np.abs(gram)
    if right is not None:
        probe = np.abs(right.T) @ probe
        depth += right.shape[1]
    p = (np.abs(lost.psi) @ probe).reshape(len(lost.keys), -1)
    h = (np.abs(lost.chi) @ probe).reshape(len(lost.keys), -1)
    magnitude = base + np.einsum("ki,ki->i", 2 * h + np.abs(lost.s) @ p, p).reshape(base.shape)
    # Each term has up to two mapped probes, two key contractions and three final additions.
    return magnitude, 2 * (depth + len(lost.keys)) + 3


def row_terms(lost: Lost, gram: np.ndarray, *, absolute: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Cross and self moments contracted over the probes' feature coordinates."""
    if lost.empty:
        return np.zeros_like(gram), np.zeros_like(gram)
    psi, chi, s = (map(np.abs, (lost.psi, lost.chi, lost.s)) if absolute else (lost.psi, lost.chi, lost.s))
    p = psi @ (np.abs(gram) if absolute else gram)
    cross = np.einsum("kfq,ksq->fs", chi, p)
    square = np.einsum("kfq,ksq->fs", (s @ psi.reshape(len(s), -1)).reshape(psi.shape), p)
    return cross, square


@carries_unknown
def mapped(lost: Lost | None, left: np.ndarray | None, right: np.ndarray | None) -> Lost | None:
    """Map the rows and re-express the probes."""
    if lost is None or lost.empty:
        return lost
    rows = lost.psi.shape[1] if left is None else left.shape[0]
    probes = lost.psi.shape[2] if right is None else right.shape[0]
    if lost.own_only or not supported(max(rows, probes)):
        return None

    def transform(a):
        if right is not None:
            a = a @ right.T
        return a if left is None else left @ a

    deficit = lost.deficit
    if deficit is not None and left is not None:
        deficit = left @ deficit @ left.T
    return replace(transformed(lost, transform), deficit=deficit)


def permuted(lost: Lost, order: np.ndarray) -> Lost:
    """Apply the same permutation to the rows and their probes."""
    deficit = None if lost.deficit is None else lost.deficit[np.ix_(order, order)]
    moved = transformed(lost, lambda a: a[:, order] if lost.stored else a[:, order][:, :, order])
    return replace(moved, deficit=deficit)


def rescaled(lost: Lost, left: np.ndarray, right: np.ndarray) -> Lost:
    """Apply diagonal gains to the rows and probes."""
    if lost.empty:
        return lost
    deficit = None if lost.deficit is None else left[:, None] * lost.deficit * left
    return replace(transformed(lost, lambda a: a * np.outer(left, right)), deficit=deficit)


@carries_unknown
def scaled(lost: Lost | None, factor: float) -> Lost | None:
    if lost is None or lost.empty or factor == 1:
        return lost
    deficit = None if lost.deficit is None else factor ** 2 * lost.deficit
    return replace(transformed(lost, lambda a: factor * a), deficit=deficit)


@carries_unknown
def transformed(lost: Lost, transform) -> Lost:
    return replace(lost, psi=transform(lost.psi), chi=transform(lost.chi))


def with_uncorrelated(lost: Lost, key: Key, psi: np.ndarray, second: float) -> Lost:
    """Append a signed diagonal correction to existing keys."""
    if second == 0:
        return lost
    keys = (*lost.keys, key)
    _check_keys(keys)
    s = np.pad(lost.s, ((0, 1), (0, 1)))
    s[-1, -1] = second
    return replace(lost, keys=keys, psi=np.concatenate((lost.psi, psi[None])),
                   chi=np.concatenate((lost.chi, np.zeros_like(psi)[None])), s=s)


def sum_independent(lost: Lost) -> Lost:
    """Sum independent adjoints that send their own probes to one unit input direction."""
    rows = lost.psi.shape[1]
    return replace(transformed(lost, lambda a: np.trace(a, axis1=1, axis2=2)[:, None, None] / np.sqrt(rows)),
                   deficit=np.array([[lost.removed_ms]]), own_only=False)


def stored(lost: Lost, transform, sigma: np.ndarray, covariance: np.ndarray) -> Lost | None:
    """Keep the coefficients when a probe read becomes a cotangent on stored entries."""
    if lost.empty:
        return lost
    if not supported(len(sigma)):
        return None
    return replace(transformed(lost, transform), deficit=sigma - covariance, own_only=False, stored=True)


class Projection:
    """Moments along a normalisation's group directions."""

    def __init__(self, lost: Lost, sigma: np.ndarray, gram: np.ndarray, groups: np.ndarray):
        self.lost, self.sigma, self.gram = lost, sigma, gram
        norm = np.sqrt(gram.diagonal() @ np.square(groups, dtype=float))
        diagonal = groups / np.where(norm > 0, norm, 1.0)
        unit = diagonal.T[:, :, None] * np.eye(len(gram))
        self.unit = unit.reshape(len(unit), gram.size)
        self.z = (unit @ gram).reshape(self.unit.shape)
        self.base = (sigma @ unit).reshape(self.unit.shape)
        if not lost.empty:
            self.p = self.z @ lost.psi.reshape(len(lost.keys), -1).T
            self.h = self.z @ lost.chi.reshape(len(lost.keys), -1).T

    def base_shares(self) -> np.ndarray:
        return np.einsum("gi,gi->g", self.z, self.base)

    def amplitude(self) -> float:
        base = self.base_shares().item()
        cross = (self.h @ self.p.T).item()
        residual = base - cross
        p, h = self._probe_bounds()
        rounding = (2 * self.gram.size + len(self.lost.keys) + 1) * np.finfo(float).eps
        if abs(residual) <= rounding * (abs(base) + (h @ p.T).item()) / (1 - rounding):
            return 0.0
        return residual / base

    def _probe_bounds(self):
        z = np.abs(self.z)
        return (z @ np.abs(a.reshape(len(self.lost.keys), -1)).T for a in (self.lost.psi, self.lost.chi))

    def shares(self) -> np.ndarray:
        """The directed second moment along each group direction."""
        base = self.base_shares()
        lost = self.lost
        if lost.empty:
            return base
        cross = 2 * np.einsum("gk,gk->g", self.h, self.p)
        square = np.einsum("gk,gk->g", self.p @ lost.s, self.p)
        moment = base - cross + square
        p, h = self._probe_bounds()
        magnitude = np.abs(base) + np.einsum("gk,gk->g", 2 * h + p @ np.abs(lost.s), p)
        depth = 2 * self.gram.size + 2 * len(lost.keys) + 3
        moment = nonnegative(moment, magnitude, depth, "the gradient variance along a normalised group")
        return np.where(rounded(moment, magnitude, depth), 0.0, moment)

    def keyed_probe(self, key: Key) -> Lost:
        """Read a single probe as keyed coefficients, including its shared base projection."""
        keys = (*self.lost.keys, key)
        _check_keys(keys)
        psi = np.append(self.p, -1.0).reshape(-1, 1, 1)
        s = np.pad(self.lost.s, ((0, 1), (0, 1)))
        s[-1, :-1] = s[:-1, -1] = self.h[0]
        s[-1, -1] = self.base_shares().item()
        return Lost(keys, psi, np.zeros_like(psi), s)

    def normalised(self, t, width: float, norm: tuple[str, int], *, variance: float = 0.0, centre: float = 0.0) -> Lost:
        lost, gram = self.lost, self.gram
        t = np.broadcast_to(t, (len(self.unit),))
        groups = np.arange(len(t)) if variance or centre else np.flatnonzero(t)
        if not len(groups):
            return lost
        keys = lost.keys + tuple((*norm, int(g)) for g in groups)
        _check_keys(keys)
        u, z, base, t = self.unit[groups], self.z[groups], self.base[groups], t[groups]
        n = len(lost.keys)
        s = np.zeros((len(keys), len(keys)))
        projected = z @ base.T
        s[n:, n:] = projected * np.outer(t, t)
        psi, chi = u, t[:, None] * base
        if n:
            p, h = self.p[groups], self.h[groups]
            psi = np.concatenate((lost.psi.reshape(n, -1) - (p * t[:, None]).T @ u, psi))
            chi = np.concatenate((lost.chi.reshape(n, -1), chi))
            s[:n, :n] = lost.s
            s[n:, :n] = t[:, None] * h
            s[:n, n:] = s[n:, :n].T
            if variance:
                cross = h @ p.T
                projected = projected - cross - cross.T + p @ lost.s @ p.T
        if variance:
            # The independent attenuation fluctuation has zero base and old-key cross moments.
            s[n:, n:] += variance * projected
        s[n:, n:] = (s[n:, n:] + s[n:, n:].T) * 0.5
        shape = (len(keys), *gram.shape)
        out = Lost(keys, psi.reshape(shape), chi.reshape(shape), s, own_only=lost.own_only, stored=lost.stored)
        before, old_square = row_terms(lost, gram)
        after, square = row_terms(out, gram)
        cross = after - before
        deficit = (cross + cross.T - (square - old_square)) / width + centre * lost.covariance(self.sigma)
        if lost.deficit is not None:
            deficit += lost.deficit
        return replace(out, deficit=deficit)


def _check_keys(keys):
    if len(keys) > MAX_KEYS:
        raise FirstStepRefused(f"lost directions carry more than {MAX_KEYS} coefficients")


def merged(parts, gram: np.ndarray | None, width: float) -> Lost | None:
    keys = tuple(dict.fromkeys(key for part in parts for key in part.keys))
    if not keys:
        return Lost()
    _check_keys(keys)
    nonempty = [part for part in parts if not part.empty]
    index = {key: i for i, key in enumerate(keys)}
    psi = np.zeros((len(keys), *nonempty[0].psi.shape[1:]))
    chi = np.zeros_like(psi)
    s = np.zeros((len(keys), len(keys)))
    seen = np.zeros_like(s, dtype=bool)
    for part in nonempty:
        if part.psi.shape[1:] != psi.shape[1:] or part.stored != nonempty[0].stored:
            raise FirstStepRefused("merged lost directions use different fixed-row coordinates")
        i = [index[key] for key in part.keys]
        psi[i] += part.psi
        chi[i] += part.chi
        block = np.ix_(i, i)
        previous, known = s[block], seen[block]
        close = rounded(np.abs(previous - part.s), np.abs(previous) + np.abs(part.s), 1)
        if np.any(known & ~close):
            raise FirstStepRefused("merged paths disagree on the second moments of shared lost coefficients")
        # Shared keys refer to the same random coefficients, so keep one copy of their moments.
        s[block] = np.where(known, previous, part.s)
        seen[block] = True
    deficits = [part.deficit for part in nonempty if part.deficit is not None]
    out = Lost(keys, psi, chi, s, sum(deficits) if deficits else None, any(p.own_only for p in nonempty),
               nonempty[0].stored)
    if len(keys) == sum(len(p.keys) for p in nonempty):
        return out
    if gram is None:
        return None

    def removed(part):
        cross, square = row_terms(part, gram)
        return cross + cross.T - square

    # Each path's deficit already includes its own radial energy.
    shared = (removed(out) - sum(removed(p) for p in nonempty)) / width
    return replace(out, deficit=shared if out.deficit is None else out.deficit + shared)

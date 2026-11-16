"""Exact group-sequential boundaries for one-sided tests repeated on nested iid seeds (demos PROTOCOL "Seeds"): a
Student t through a recursion on its cosine, a sign count through its binomial walk. Each look's boundary spends the
test's level cumulatively (`Looks.spent`) under the looks' joint law."""
from __future__ import annotations

from fractions import Fraction
from functools import cache
import math
from typing import NamedTuple

import numpy as np
from scipy import special, stats

BINS = 400    # the cosine's bins per look, uniform in angle; the error estimate compares BINS // 2
NODES = 24    # Gauss–Legendre nodes per smooth piece of `exceed`'s integral
ROWS = 16     # transition rows evaluated at once (memory)
SEARCH = 48   # bisection steps on a look's log nominal level


class Looks(NamedTuple):
    """A group-sequential design: the seeds at each look, and the cumulative share of each test's level spent by it."""
    seeds: tuple[int, ...]
    spent: tuple[Fraction, ...]

    def t_level(self, level, n):
        """The nominal one-sided level of the t on look ``n``'s seeds of a test at ``level`` over the looks."""
        return t_levels(float(level), self)[self.seeds.index(n)]

    def count(self, level, n):
        """The least count of positive seeds that rejects at look ``n`` for a sign test at ``level`` over the looks."""
        return sign_counts(Fraction(level), self)[self.seeds.index(n)]


def cosine(c, n):
    """The cosine s between n seeds' values and the all-ones vector at which their t equals ``c``: t > c iff s > it."""
    return c / math.sqrt(n - 1 + c * c)


def cosine_sf(e, n):
    """P(s > e) for n iid centred Gaussians: (1 + s)/2 ~ Beta((n − 1)/2, (n − 1)/2)."""
    return special.betaincc((n - 1) / 2, (n - 1) / 2, (1 + np.asarray(e, dtype=float)) / 2)


def exceed(e, s, n, m):
    """P(s' > e | s) (broadcast), s the cosine of n seeds and s' that of the n + m after m more. With a = √(n/N),
    b = √(m/N), N = n + m: s' = a s √B √(1 − v²) + b v, where B ~ Beta(n/2, (m − 1)/2) is the old seeds' share of the
    norm² beside the new block's spread and (1 + v)/2 ~ Beta((N − 1)/2, (N − 1)/2) its mean's cosine, independent of
    each other and of every earlier cosine (a Gaussian vector's norm is independent of its direction). B's law is in
    closed form; v is integrated piecewise between the points where B's bound reaches 0 or 1."""
    if m < 2:
        raise ValueError(f"a look must add at least 2 seeds (the new block's spread), got {m}")
    e, s = np.broadcast_arrays(np.asarray(e, dtype=float), np.asarray(s, dtype=float))
    total = n + m
    a, b = math.sqrt(n / total), math.sqrt(m / total)
    a2 = (a * s) ** 2
    radius2 = b * b + a2
    root = np.sqrt(np.maximum(a2 * (radius2 - e * e), 0))
    cuts = np.sort(np.stack([np.full(e.shape, -1.0), np.clip((e * b - root) / radius2, -1, 1),
                             np.clip((e * b + root) / radius2, -1, 1), np.clip(e / b, -1, 1), np.full(e.shape, 1.0)],
                            axis=-1), axis=-1)
    x, w = np.polynomial.legendre.leggauss(NODES)
    low, high = cuts[..., :-1, None], cuts[..., 1:, None]
    v = (low + high) / 2 + (high - low) / 2 * x
    s, e = s[..., None, None], e[..., None, None]
    with np.errstate(divide="ignore", invalid="ignore"):    # a piece of width 0 at ±1; s > 0: √B > z; s < 0: √B < z
        density = np.exp((total - 3) / 2 * np.log1p(-v * v) - (total - 2) * math.log(2)
                         - special.betaln((total - 1) / 2, (total - 1) / 2))
        z = np.sign(s) * (e - b * v) / (a * np.abs(s) * np.sqrt(1 - v * v))
    square = np.clip(z, 0, 1) ** 2
    above = np.where(z <= 0, 1.0, special.betaincc(n / 2, (m - 1) / 2, square))
    below = np.where(z <= 0, 0.0, special.betainc(n / 2, (m - 1) / 2, square))
    p = np.where(s > 0, above, np.where(s < 0, below, (b * v > e).astype(float)))
    return (p * density * (high - low) / 2 * w).sum(axis=(-1, -2))


def _edges(bins):
    return np.sin(np.linspace(-math.pi / 2, math.pi / 2, bins + 1))


def _points(edges, top):
    """The angle midpoints of the bins below ``top``, the last cut there."""
    low = np.arcsin(edges[:-1][edges[:-1] < top])
    return np.sin((low + np.minimum(np.arcsin(edges[1:len(low) + 1]), math.asin(top))) / 2)


@cache
def _transition(n, m, bins):
    """`exceed` at every bin edge from every bin's angle midpoint: bins × (bins + 1)."""
    edges = _edges(bins)
    centres = _points(edges, 1.0)
    return np.concatenate([exceed(edges[None], centres[i:i + ROWS, None], n, m) for i in range(0, bins, ROWS)])


def _start(top, n, bins):
    """(masses, points): the first look's cosine on ``bins`` bins below ``top`` (masses exact)."""
    edges = _edges(bins)
    return -np.diff(cosine_sf(np.minimum(edges, top), n))[edges[:-1] < top], _points(edges, top)


def _step(state, n, m, top, bins):
    """The next look's (masses, points) below ``top`` from ``state`` (the masses kept so far, n seeds), m seeds on."""
    mass, points = state
    edges = _edges(bins)
    rows = _transition(n, m, bins)[:len(points)].copy()
    rows[-1] = exceed(edges, points[-1], n, m)    # the last bin is cut at the previous top
    rows = np.where(edges < top, rows, exceed(top, points, n, m)[:, None])
    kept = mass @ (rows[:, :-1] - rows[:, 1:])
    return kept[edges[:-1] < top], _points(edges, top)


def _crossing(state, n, m, top):
    """P(no earlier crossing, the cosine after m more seeds above ``top``)."""
    mass, points = state
    return float(mass @ exceed(top, points, n, m))


@cache
def t_levels(level, looks):
    """Per look, the largest nominal level of the one-sided t on its seeds such that the t's crossing probability by
    that look, at mean 0 (any σ: the t is pivotal; a mean ≤ 0 crosses less), is at most ``level`` × its cumulative
    share. Look 1's is exact; a later look's crossing is the recursion's on BINS bins plus its distance to BINS // 2's
    (midpoint error O(h²), so ≈ 3× the error), capped by its marginal level (Bonferroni). The level rests on that charge:
    an approximation of the numerical error, not a certified bound."""
    seeds, spent = looks
    if level == 0:
        return (0.0,) * len(seeds)
    levels, total, states = [], 0.0, []
    for k, (n, share) in enumerate(zip(seeds, spent)):
        target = level * float(share)
        if k == 0:
            nominal, bound = target, target
        else:
            m = n - seeds[k - 1]

            def crossing(nominal):
                top = cosine(stats.t.isf(nominal, n - 1), n)
                fine, coarse = (_crossing(state, seeds[k - 1], m, top) for state in states)
                return min(fine + abs(fine - coarse), nominal)

            low, high = math.log(level * float(share - spent[k - 1])), math.log(target)
            for _ in range(SEARCH):
                middle = (low + high) / 2
                low, high = (middle, high) if total + crossing(math.exp(middle)) <= target else (low, middle)
            nominal = math.exp(low)
            bound = crossing(nominal)
        top = cosine(stats.t.isf(nominal, n - 1), n)
        states = ([_start(top, n, bins) for bins in (BINS, BINS // 2)] if k == 0 else
                  [_step(state, seeds[k - 1], n - seeds[k - 1], top, bins)
                   for state, bins in zip(states, (BINS, BINS // 2))])
        levels.append(nominal)
        total += bound
    return tuple(levels)


@cache
def sign_counts(level, looks):
    """Per look, the least count of positive seeds whose crossing probability by that look, over the binomial walk of
    the latent counts at p = ½ (a certified count is at most the latent one; p ≤ ½ crosses less), is at most ``level`` ×
    its cumulative share; exact. n + 1 where no count is rare enough."""
    seeds, spent = looks
    walk, crossed, counts, before = {0: Fraction(1)}, Fraction(0), [], 0
    for n, share in zip(seeds, spent):
        for _ in range(n - before):
            step = {}
            for x, p in walk.items():
                step[x] = step.get(x, 0) + p / 2
                step[x + 1] = step.get(x + 1, 0) + p / 2
            walk = step
        tail = lambda c: sum(p for x, p in walk.items() if x >= c)
        count = next(c for c in range(n + 2) if crossed + tail(c) <= level * share)
        crossed += tail(count)
        walk = {x: p for x, p in walk.items() if x < count}
        counts.append(count)
        before = n
    return tuple(counts)

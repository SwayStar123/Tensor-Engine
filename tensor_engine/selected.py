"""Energy of the k largest of n i.i.d. nonnegative Gaussian images, optionally divided by their sum plus e.

Condition on the latent normal of rank k, z (largest first), and write a = score(z). For each t put
A = integral above z of exp(-t a), B the same times a², both against Gaussian mass. The Laplace transform
of the selected sum marked by the sum of squares is the Gaussian integral of
 n choose(n-1,k-1) Phi(z)^(n-k) exp(-t a) (a² A^(k-1) + (k-1) B A^(k-2)).
Zero t gives the unnormalised energy. For normalised weights integrate against t² exp(-e t) d log t.
Both integrals use positive summands only. Score bounds in each bin may overlap: sorting preserves
componentwise order, so apply the upper and lower score envelopes *before* selecting.

As in softmax_moments, assume float elementary functions. Here Gaussian densities and score endpoints
are assumed within 1e-12 relative, with program_excess added separately. Roundoff for at most 2^17
summands per prefix, four prefix products to total degree at most 128, and a final sum over the bins and
log nodes is covered by 1e-7 relative (each prefix within 5e-11, powers within 8e-9; exp arguments widened
by the endpoint slack). Outside this domain the quadrature does not apply.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .activations import ACTIVATIONS
from .errors import DerivationError
from .scalar_function import scalar

EDGE = 8
STEP = 0.25
ROUNDOFF = 1e-7
WIDTH = 0.02


def _side(n, k, mass, a, b, ts, upper):
    """Use a for the numerator, b in the exponential. Include the whole threshold bin on either side
    for an upper bound, exclude it on both for a lower bound."""
    less = mass.cumsum()
    if not upper:
        less = np.r_[0, less[:-1]]
    factor = n * math.comb(n - 1, k - 1) * mass * less ** (n - k)
    square = a ** 2

    def tail(x):
        total = x[::-1].cumsum()[::-1]
        return total if upper else np.r_[total[1:], 0]

    for t in ts:
        decay = np.exp(-t * b)
        above = tail(mass * decay)
        marks = square * above ** (k - 1)
        if k > 1:
            marks += (k - 1) * tail(mass * decay * square) * above ** (k - 2)
        yield float((factor * decay * marks).sum())


def _energy(n, k, mass, lo, hi, eps, upper):
    a, b = (hi, lo) if upper else (lo, hi)
    if eps is None:
        return next(_side(n, k, mass, a, b, [0], upper))
    # For D = sum(score) + eps, x = D t, the log kernel x² exp(-x) integrates to 1.
    left = math.floor((-16 - math.log(k * hi.max() + eps)) / STEP)
    right = math.ceil((4 - math.log(k * lo.min() + eps)) / STEP)
    ts = np.exp(np.arange(left, right + 1) * STEP)
    return STEP * math.fsum(t * t * math.exp(-t * eps) * y for t, y in zip(ts, _side(n, k, mass, a, b, ts, upper)))


def _enclosure(fn, r, n, k, eps, depth):
    act = ACTIVATIONS[fn]
    z = np.linspace(-EDGE, EDGE, 2 ** depth + 1)
    # Simpson relative error <= h^4 (8^4 + 6·8² + 3) exp(8 h) / 2880 < 2.4e-11 for h <= 1/512.
    h = z[1] - z[0]
    density = np.exp(-z ** 2 / 2)
    mid = np.exp(-(z[:-1] + z[1:]) ** 2 / 8)
    mass = (density[:-1] + 4 * mid + density[1:]) * (h / (6 * math.sqrt(2 * math.pi)))
    scores = act.numpy(r * z)
    if scores[-1] < scores[0]:
        scores = scores[::-1]
    lo = np.maximum(0, scores[:-1] * (1 - 1e-10) - act.program_excess)
    hi = scores[1:] * (1 + 1e-10) + act.program_excess
    if not (hi.max() < 1e20 and (eps is None or 1e-20 < k * lo.min() + eps < 1e20)):
        return None
    low, high = (_energy(n, k, mass, lo, hi, eps, upper) for upper in (False, True))
    if eps is None:
        # E[sum a² ; some |Z| > 8] by union and a² <= 2(c² + d² r² Z²), E[Z² ; |Z| > 8] < 9e-14.
        c, d, _ = act.magnitude
        tail = 2 * n * n * (c ** 2 + (d * r) ** 2) * 9e-14
    else:
        # Mass outside [-8,8] plus log-grid tails (x < exp(-16) or x > exp(4)) and strip error
        # 8/(exp(2 pi / STEP)-1), strip 1, times the energy (<= 1).
        tail = n * 1.3e-15 + 2e-10
    return (1 - ROUNDOFF) * low - tail, (1 + ROUNDOFF) * high + tail


def admissible(fn, eps):
    """A strictly monotone nonnegative map on the whole real line is positive at every finite input."""
    act = scalar(fn)
    return (act.nonnegative and act.monotone and act.strictly_monotone and not act.floored
            and (eps is not None or act.magnitude is not None))


@lru_cache(maxsize=256)
def energy(fn, r, n, k, eps):
    """A bracket on the selected sum of squared weights under the positive monotone image law."""
    eligible = admissible(fn, eps)
    if eligible and eps is not None and not eps and k == 1 and n >= k:
        return 1, 1
    if eligible and 1 <= k <= n <= 128 and 0 <= r <= 4 and (eps is None or eps >= 0):
        for depth in (13, 15, 17):
            bounds = _enclosure(fn, r, n, k, eps, depth)
            if bounds and bounds[0] > 0 and bounds[1] - bounds[0] <= WIDTH * bounds[0]:
                return bounds
    raise DerivationError(f"{fn}: no tight selected energy at RMS {r:g} for {k} of {n} entries")

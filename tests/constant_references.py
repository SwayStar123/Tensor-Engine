"""Independent references for the activation constants (`tests/test_o17_constants.py`).

Each formed registry activation and its derivative is written here from its executed definition (torch's), once, over
a namespace of elementary functions (mpmath, or numpy in extended precision), not read from `gaussian_forms`.
Moments E h(f(rZ)), h in (y, y^2, y^4, |y|): mp.quad at DIGITS on panels of width min(1, 1 / r) over |z| <= 16 (the
rest below 1e-55 relative), split at the kinks and sign changes; 40 digits recorded. Correlations C(rho) =
E f(X) f(Y) / E f(X)^2: at rho = -1, 0 and 1e-8 (the Hermite series to n = 3, its rest below rho^4) the same 1-D
mpmath integrals; elsewhere a product Gauss-Legendre rule in long double, the inner panels split where Y crosses a
kink, recorded with its error estimate (the change from 24 to 48 nodes per panel, at least 64 ulps of the
evaluation).
``python -m tests.constant_references --write`` (a few hours on three processes).
"""
from __future__ import annotations

import json
import sys
from functools import cache
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import mpmath as mp
import numpy as np

from tensor_engine.activations import DECAY_FLOAT32_GAP, DECAY_LOG_FLOOR

PATH = Path(__file__).with_name("constant_references.json")
DIGITS = 45                 # working digits of the 1-D integrals; 40 are recorded
SCALES = (0.01, 0.3, 1.0, 3.0, 30.0)
RHOS = (-1.0, -0.9999, -0.999, -0.9, -0.5, 0.0, 1e-8, 0.5, 0.9, 0.999, 0.9999, 1 - 1e-12)
# r = 30's product rule has 1080 panels a side (~1 minute a point): its rho near +-1 and one inside
KERNEL_SCALES = {0.01: RHOS, 0.3: RHOS, 1.0: RHOS, 3.0: RHOS, 30.0: (-1.0, -0.999, 0.0, 1e-8, 0.9, 0.999)}
DEGREE = 4                  # mpmath's Gauss-Legendre degree of the 2-D rule's panels: 3 2^(DEGREE - 1) = 24 nodes
HALF_WIDTH = 9              # its panels cover |z| <= 9 on each axis (the rest is below 1e-18; exp's: 9 + 2 r)
KAPPA = 0.044715            # torch's gelu tanh approximation (a double)
THRESHOLD = 20              # torch's softplus returns x above it

MP = SimpleNamespace(tanh=mp.tanh, exp=mp.exp, log1p=mp.log1p, sqrt=mp.sqrt, sin=mp.sin, cos=mp.cos, ncdf=mp.ncdf,
                     npdf=mp.npdf, sign=mp.sign, where=lambda c, a, b: a if c else b, number=mp.mpf)


def _ndtr(x):
    from scipy.special import ndtr
    return ndtr(np.asarray(x, dtype=float)).astype(np.longdouble)     # float64: its 64 ulps are the error floor


def _long(value):
    """``value`` in long double: a float exactly, anything else (an mpf, a decimal string) through its digits."""
    return np.longdouble(value) if isinstance(value, float) else np.longdouble(str(value))


NP = SimpleNamespace(tanh=np.tanh, exp=np.exp, log1p=np.log1p, sqrt=np.sqrt, sin=np.sin, cos=np.cos, ncdf=_ndtr,
                     npdf=lambda x: np.exp(-x * x / 2) / _long(mp.sqrt(2 * mp.pi)), sign=np.sign, where=np.where,
                     number=_long)


def definitions(m=MP):
    """name -> (f, f', kinks) in namespace ``m``: the executed functions (leaky_relu at torch's default slope)."""
    one, slope, kappa = m.number(1), m.number(0.01), m.number(KAPPA)
    cap = one - m.number(DECAY_FLOAT32_GAP)
    kink = m.number(mp.findroot(lambda x: DECAY_LOG_FLOOR / (1 + mp.exp(-x)) - mp.log1p(-mp.mpf(DECAY_FLOAT32_GAP)),
                                -18))

    def clip(x, low, high):
        return m.where(x < low, low * one, m.where(x > high, high * one, x))

    def logistic(x):
        return one / (1 + m.exp(-x))

    def softplus(x):
        return m.where(x > THRESHOLD, x, m.log1p(m.exp(m.where(x > THRESHOLD, 0 * x, x))))

    def inner(x):
        return m.sqrt(2 / m.number(mp.pi)) * (x + kappa * x ** 3)

    def decay(x):
        return m.where(x < kink, cap, m.exp(DECAY_LOG_FLOOR * logistic(x)))
    return {
        "identity": (lambda x: x, lambda x: one + 0 * x, ()),
        "relu": (lambda x: m.where(x > 0, x, 0 * x), lambda x: m.where(x > 0, one, 0 * one), (0,)),
        "leaky_relu": (lambda x: m.where(x > 0, x, slope * x), lambda x: m.where(x > 0, one, slope), (0,)),
        "abs": (abs, m.sign, (0,)),
        "relu6": (lambda x: clip(x, 0, 6), lambda x: m.where((x > 0) & (x < 6), one, 0 * one), (0, 6)),
        "hardsigmoid": (lambda x: clip(x / 6 + one / 2, 0, 1), lambda x: m.where((x > -3) & (x < 3), one / 6, 0 * one),
                        (-3, 3)),
        "hardswish": (lambda x: x * clip(x + 3, 0, 6) / 6,
                      lambda x: m.where(x < -3, 0 * one, m.where(x > 3, one, (2 * x + 3) / 6)), (-3, 3)),
        "tanh": (m.tanh, lambda x: 1 - m.tanh(x) ** 2, ()),
        "sigmoid": (logistic, lambda x: logistic(x) * (1 - logistic(x)), ()),
        "silu": (lambda x: x * logistic(x), lambda x: logistic(x) * (1 + x * (1 - logistic(x))), ()),
        "gelu": (lambda x: x * m.ncdf(x), lambda x: m.ncdf(x) + x * m.npdf(x), ()),
        "gelu_tanh": (lambda x: x * (1 + m.tanh(inner(x))) / 2,
                      lambda x: (1 + m.tanh(inner(x))) / 2 + x * (1 - m.tanh(inner(x)) ** 2)
                      * m.sqrt(2 / m.number(mp.pi)) * (1 + 3 * kappa * x * x) / 2, ()),
        "sin": (m.sin, m.cos, ()),
        "exp": (m.exp, m.exp, ()),
        "softplus": (softplus, lambda x: m.where(x > THRESHOLD, one, logistic(x)), (THRESHOLD,)),
        "sqrt_softplus": (lambda x: m.sqrt(softplus(x)),
                          lambda x: m.where(x > THRESHOLD, one, logistic(x)) / (2 * m.sqrt(softplus(x))),
                          (THRESHOLD,)),
        "bounded_decay": (decay, lambda x: m.where(x < kink, 0 * one, DECAY_LOG_FLOOR * logistic(x) *
                                                   (1 - logistic(x)) * decay(x)), (kink,)),
    }


def enclosure_misses(ball, reference: str, error: float) -> str | None:
    """Why the arb ``ball`` misses ``reference`` (a decimal string, within ``error``), or None when they overlap."""
    from flint import arb, ctx
    with ctx.workprec(256):
        if ball.overlaps(arb(reference) + arb(0, error)):
            return None
    return f"the enclosure {ball.str(20, radius=True)} misses the reference {reference} +- {error:.3g}"


def _panels(r, kinks, reach, g=None):
    """Panel ends in z over [-reach, reach]: width min(1, 1 / r), the kinks / r, and the sign changes of g(r z)."""
    width = min(mp.mpf(1), 1 / mp.mpf(r))
    count = int(mp.ceil(reach / width))
    ends = {k * width for k in range(-count, count + 1)} | {mp.mpf(k) / r for k in kinks if abs(k / r) < reach}
    if g is not None:
        grid = sorted(ends)
        fine = [a + (b - a) * j / 8 for a, b in zip(grid, grid[1:]) for j in range(8)] + [grid[-1]]
        for a, b in zip(fine, fine[1:]):
            if g(r * a) == 0:
                ends.add(a)
            elif g(r * a) * g(r * b) < 0:
                ends.add(mp.findroot(lambda z: g(r * z), (a, b), solver="anderson"))
    return sorted(ends)


def _expect(fn, r, kinks, reach, signs=None):
    """E fn(z) phi(z) over |z| <= reach (``signs``: split also at its sign changes)."""
    ends = _panels(r, kinks, reach, signs)
    return mp.fsum(mp.quad(lambda z: fn(z) * mp.npdf(z), [a, b]) for a, b in zip(ends, ends[1:]))


def _reach(name, r):
    """|z| past which the moments' rest is below 1e-55 relative: 16, and for exp, whose fourth moment's integrand
    peaks at z = 4 r, 16 + 4 r."""
    return 16 + 4 * r if name == "exp" else 16


def moments(name):
    out = {}
    with mp.workdps(DIGITS):
        f, d, kinks = definitions()[name]
        for which, g in (("f", f), ("d", d)):
            for r in moment_scales(name):
                rm, reach = mp.mpf(r), _reach(name, r)
                values = {"mean": _expect(lambda z: g(rm * z), r, kinks, reach),
                          "square": _expect(lambda z: g(rm * z) ** 2, r, kinks, reach),
                          "fourth": _expect(lambda z: g(rm * z) ** 4, r, kinks, reach),
                          "absolute": _expect(lambda z: abs(g(rm * z)), r, kinks, reach, g)}
                out[f"{which} {r!r}"] = {k: mp.nstr(v, 40) for k, v in values.items()}
    return name, out


def _one_dimensional(g, kinks, r, rho, reach):
    """C(rho) at rho = -1, 0 or |rho| < 1e-6 by 1-D integrals (DIGITS)."""
    rm, rho = mp.mpf(r), mp.mpf(rho)
    second = _expect(lambda z: g(rm * z) ** 2, r, kinks, reach)
    if rho == -1:
        return _expect(lambda z: g(rm * z) * g(-rm * z), r, kinks, reach) / second
    he = (lambda z: 1, lambda z: z, lambda z: z * z - 1, lambda z: z ** 3 - 3 * z)     # Sum rho^n I_n^2 / n!
    return mp.fsum(rho ** n * _expect(lambda z, h=h: g(rm * z) * h(z), r, kinks, reach) ** 2 / mp.factorial(n)
                   for n, h in enumerate(he[:1 if rho == 0 else 4])) / second


@cache
def _unit_rule(degree):
    """mpmath's Gauss-Legendre nodes and weights of ``degree`` on [-1, 1], in long double."""
    with mp.workdps(30):
        nodes = mp.calculus.quadrature.GaussLegendre(mp.mp).calc_nodes(degree, mp.mp.prec)
    return np.array([_long(x) for x, _ in nodes]), np.array([_long(w) for _, w in nodes])


def _rule(ends, degree):
    """Gauss-Legendre nodes and weights (long double) on the panels between ``ends``."""
    x, w = _unit_rule(degree)
    a, b = np.asarray(ends[:-1], dtype=np.longdouble)[:, None], np.asarray(ends[1:], dtype=np.longdouble)[:, None]
    return ((b - a) / 2 * x + (a + b) / 2).ravel(), ((b - a) / 2 * w * np.ones_like(x)).ravel()


def _ends(r, cuts, reach, graded=None):
    """Panels of width min(1/2, 1 / (2 r)) on |z| <= reach, split at ``cuts`` and, given a scale ``graded``, at
    cut +- graded 2^j below 1/2 (where the inner integral turns at that scale)."""
    width = min(0.5, 0.5 / r)
    count = int(np.ceil(reach / width))
    cuts = [c for c in cuts if abs(c) < reach]
    near = set()
    if graded is not None:
        step = graded / 4
        while step < 0.5:
            near |= {c + side * step for c in cuts for side in (-1, 1)}
            step *= 2
    near = {c for c in near if abs(c) < reach}
    return sorted({k * width for k in range(-count, count + 1)} | set(cuts) | near)


def _product(g, kinks, r, rho, degree, reach):
    """E g(rX) g(rY) / E g(rX)^2 by the product rule over |X|, |W| <= reach, Y = rho X + sigma W, the inner panels
    split at the kinks."""
    r, rho = _long(float(r)), _long(float(rho))
    sigma = np.sqrt((1 - rho) * (1 + rho))
    density = NP.npdf
    x, wx = _rule(_ends(r, [k / r for k in kinks] + [k / (r * rho) for k in kinks], reach, sigma / abs(rho)), degree)
    outer = g(r * x) * density(x) * wx
    cross = np.longdouble(0)
    for xi, oi in zip(x, outer):
        w, ww = _rule(_ends(r, [(k / r - rho * xi) / sigma for k in kinks], reach), degree)
        cross += oi * np.sum(g(r * (rho * xi + sigma * w)) * density(w) * ww)
    return cross / np.sum(g(r * x) * outer)


PRODUCT_AT_30 = ("identity", "relu", "leaky_relu", "abs", "relu6")


def moment_scales(name):
    """The scales of ``name``'s moment references: exp's at r = 30 spans |z| <= 16 + 4 r = 136 in panels of 1 / 30
    (about an hour), so not there."""
    return tuple(r for r in SCALES if not (name == "exp" and r == 30.0))


def _feasible(name, r, rho):
    """Whether the kernel grid holds (name, r, rho): every 1-D point (rho = -1, 0, 1e-8), and a product-rule point at
    r = 30 only for `PRODUCT_AT_30`. There the rule takes about 5 minutes a point on 3 cores (1080 panels of 24 nodes a
    side; exp's 8280), so the other forms' r = 30 product points (about 3 hours) are not computed. exp keeps at r = 30
    only rho = -1: its rho = 0 and 1e-8 points' 40-digit quadratures (values near e^-900) ran past 5 and 13 minutes."""
    if name == "exp" and r == 30.0:
        return rho == -1.0
    return r != 30.0 or rho in (-1.0, 0.0) or abs(rho) < 1e-6 or name in PRODUCT_AT_30


def grid():
    """The (name, which, r, rho) kernel jobs and (name, which, r) moment entries the JSON holds."""
    names = list(definitions())
    kernels = [(name, which, r, rho) for name in names for which in "fd" for r, rhos in KERNEL_SCALES.items()
               for rho in rhos if _feasible(name, r, rho)]
    return kernels, [(name, which, r) for name in names for which in "fd" for r in moment_scales(name)]


def kernel(job):
    name, which, r, rho = job
    if rho in (-1.0, 0.0) or abs(rho) < 1e-6:
        with mp.workdps(DIGITS):
            f, d, kinks = definitions()[name]
            return job, [mp.nstr(_one_dimensional(f if which == "f" else d, kinks, r, rho, _reach(name, r)), 40), "0"]
    f, d, kinks = definitions(NP)[name]
    g = f if which == "f" else d
    with np.errstate(over="ignore", invalid="ignore"):
        reach = HALF_WIDTH + 2 * r if name == "exp" else HALF_WIDTH     # E e^{2 r X} peaks at X = 2 r
        coarse, fine = (_product(g, kinks, r, rho, n, reach) for n in (DEGREE, DEGREE + 1))
    floor = 64 * (np.finfo(float).eps if name == "gelu" else np.finfo(np.longdouble).eps)
    return job, [np.format_float_scientific(fine, 20), f"{max(float(abs(fine - coarse)), floor):.3g}"]


def main():
    names = list(definitions())
    jobs = grid()[0]
    with Pool(3) as pool:
        out = {"moments": dict(pool.map(moments, names)), "kernels": {}}
        for (name, which, r, rho), value in pool.imap_unordered(kernel, jobs):
            out["kernels"][f"{name} {which} {r!r} {rho!r}"] = value
            print(name, which, r, rho, value, flush=True)
    out["kernels"] = dict(sorted(out["kernels"].items()))
    PATH.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python -m tests.constant_references --write")
    main()

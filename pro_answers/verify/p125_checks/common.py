"""Shared pieces: the executed maps, the answer's formulas, the engine import (PR #308 checkout via TE_PR308)."""
import math
import os
import sys

import numpy as np

A, B, C = 3.4445, -4.7750, 2.0315
EPS = 1e-7


def engine():
    """PR #308's `orthogonalised_mean` (set TE_PR308 to its checkout)."""
    sys.path.insert(0, os.environ.get("TE_PR308", "/tmp/claude-0/wt308"))
    import tensor_engine.orthogonalised_mean as om
    from tensor_engine.newton_schulz import Orthogonaliser
    return om, Orthogonaliser


def polar(x):
    u, _, vt = np.linalg.svd(x, full_matrices=False)
    return u @ vt


def p(s):
    return A * s + B * s ** 3 + C * s ** 5


def q(s):
    for _ in range(5):
        s = p(s)
    return s


def ns5(x, eps=EPS):
    """The executed quintic as matrix iterations (transposed so rows <= cols, as the shipped code does)."""
    t = x.shape[0] > x.shape[1]
    y = x.T if t else x
    y = y / (np.linalg.norm(y) + eps)
    for _ in range(5):
        g = y @ y.T
        y = A * y + (B * g + C * g @ g) @ y
    return y.T if t else y


def phi_square(d):
    """The answer's boxed square closed form."""
    d = np.asarray(d, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (2 / np.pi) * ((1 - 1 / d ** 2) * np.arctan(d) + 1 / d)
    return np.where(d == 0, 0.0, v)


def w_c(t, c):
    a = t * t + 1 + c
    return (a + np.sqrt(a * a - 4 * c)) / 2


def phi_c(d, c):
    """(5.1) by quadrature, t = u / (1 - u)."""
    from scipy.integrate import quad
    if d == 0:
        return 0.0
    f = lambda t: 1 / (d * d + w_c(t, c))
    return 2 * d / np.pi * quad(f, 0, np.inf, limit=400, epsabs=1e-13, epsrel=1e-12)[0]


def mu1(c):
    from scipy.special import hyp2f1
    return hyp2f1(-0.5, 0.5, 2, c)


def report(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    return 0 if ok else 1

"""Shared pieces for the P85 referee checks: the spherical density of s = beta q.k, the contact kernel, PASS/FAIL."""
import math

import mpmath as mp

mp.mp.dps = 30
FAILS = []
EPSS = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def summary():
    print(f"{len(FAILS)} FAIL" + (f": {FAILS}" if FAILS else ""))


def c_d(d):
    return mp.gamma(mp.mpf(d) / 2) / (mp.sqrt(mp.pi) * mp.gamma(mp.mpf(d - 1) / 2))


class Angular:
    """Law of s = beta X, X = q.k for independent uniform q, k on S^{d-1}, at fixed beta."""

    def __init__(self, d, beta):
        self.d, self.beta = d, mp.mpf(beta)
        self.alpha = mp.mpf(d - 3) / 2
        self.c = c_d(d)
        self.p0 = self.c / self.beta

    def p(self, s):
        z = abs(s) / self.beta
        return self.c / self.beta * (1 - z * z) ** self.alpha if z < 1 else mp.mpf(0)

    def mass(self, r):
        """Pr(|s| < r)."""
        z = mp.mpf(r) / self.beta
        if z >= 1:
            return mp.mpf(1)
        return mp.betainc(mp.mpf(1) / 2, mp.mpf(self.d - 1) / 2, 0, z * z, regularized=True)

    def omega(self):
        """The answer's (2.1): w_d / beta^2."""
        w = 4 / mp.pi if self.d == 2 else mp.mpf(self.d - 2)
        return w / self.beta ** 2


def K(s, eps, u):
    return eps / (eps + u * s * s) ** mp.mpf(1.5)


def breaks(eps, u, top, extra=()):
    """Quadrature breakpoints on [0, top] at the kernel scale and its decades, plus extra points."""
    sig = mp.sqrt(eps / u)
    pts = {mp.mpf(0), mp.mpf(top)}
    x = sig
    while x < top:
        pts.add(x)
        x *= 4
    pts.update(mp.mpf(e) for e in extra if 0 < e < top)
    return sorted(pts)


def even_int(f, eps, u, top, extra=()):
    """2 * integral_0^top f(s) ds."""
    return 2 * mp.quad(f, breaks(eps, u, top, extra))


def slope(xs, ys):
    """Least-squares slope of log|y| against log x."""
    lx = [math.log(float(x)) for x in xs]
    ly = [math.log(abs(float(y))) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)

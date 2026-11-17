"""Eq (97)-(99) engine: selected-sum Laplace transform by grid quadrature, and the Laplace-reduced moments."""
import numpy as np
from math import factorial, gamma, pi, sqrt
from routing_common import *


class Lap:
    def __init__(self, hname, sigma, N, k, n=8001, **gk):
        self.h = H[hname][0]
        self.g = Grid(sigma, n=n, **gk)
        self.N, self.k = N, k
        self.hz = self.h(self.g.z)
        self.Ck = factorial(N) / (factorial(k - 1) * factorial(N - k))
        self.base = self.g.phi * self.g.Phi ** (N - k)

    def L(self, u, v=0.0, Ck=None):
        """eq (97); v may be an array (one row each)."""
        v = np.atleast_1d(v)[:, None]
        e = np.exp(-u * self.hz[None, :] - v * self.hz[None, :] ** 2)
        Hh = self.g.tail(self.g.phi[None, :] * e)
        return (self.Ck if Ck is None else Ck) * self.g.integ(self.base[None, :] * e * Hh ** (self.k - 1))

    def mark(self, u, p, j):
        """E[A_p^j e^{-u A1}], j in {0,1,2}: marks on the k-1 members above the threshold member."""
        k, hz, g = self.k, self.hz, self.g
        w = np.exp(-u * hz)
        a = g.tail(g.phi * w)
        if j == 0:
            return self.Ck * g.integ(self.base * w * a ** (k - 1))
        b = g.tail(g.phi * w * hz ** p)
        c = g.tail(g.phi * w * hz ** (2 * p))
        if j == 1:
            br = hz ** p * a ** (k - 1) + ((k - 1) * a ** (k - 2) * b if k >= 2 else 0)
        else:
            br = hz ** (2 * p) * a ** (k - 1)
            if k >= 2:
                br = br + 2 * hz ** p * (k - 1) * a ** (k - 2) * b + (k - 1) * a ** (k - 2) * c
            if k >= 3:
                br = br + (k - 1) * (k - 2) * a ** (k - 3) * b ** 2
        return self.Ck * g.integ(self.base * w * br)

    def inv(self, q, p, j, s=np.arange(-14, 46, 0.1), scale=1.0):
        """E[A_p^j / A1^q] = 1/Gamma(q) int u^{q-1} E[A_p^j e^{-uA1}] du (eq 98), u = e^s; scale is a control hook."""
        vals = np.array([np.exp(q * x) * self.mark(np.exp(x), p, j) for x in s])
        return scale * np.trapezoid(vals, dx=s[1] - s[0]) / gamma(q)

    def Esqrt_Q(self, s=np.arange(-24, 26, 0.3), r=np.arange(-30, 34, 0.4)):
        """E sqrt(A2)/A1 = 1/(2 sqrt(pi)) int du int dv v^{-3/2}[L(u,0)-L(u,v)] with the exact transform (97)."""
        vv = np.exp(r)
        tot = []
        for x in s:
            u = np.exp(x)
            L0 = self.L(u, 0.0)[0]
            Lv = self.L(u, vv)
            tot.append(u * np.trapezoid(np.exp(-r / 2) * (L0 - Lv), dx=r[1] - r[0]))
        return np.trapezoid(np.array(tot), dx=s[1] - s[0]) / (2 * sqrt(pi))


def mc_chunks(hname, sigma, N, k, M, seed):
    """Yield per-chunk conditional quantities: z, I (selection), s=h(z)I, dz=h'(z)I, A1, A2, A4, Y."""
    h, d = H[hname]
    rng = np.random.default_rng(seed)
    for m in chunks(M, N, rng):
        z = sigma * rng.standard_normal((m, N))
        I = topk_mask(z, k)
        s = h(z) * I
        yield dict(z=z, I=I, s=s, dz=d(z) * I, A1=s.sum(1), A2=(s ** 2).sum(1), A4=(s ** 4).sum(1), Y=rng.standard_normal((m, N)), rng=rng)

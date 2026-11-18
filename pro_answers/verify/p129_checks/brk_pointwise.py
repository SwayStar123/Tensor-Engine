"""P129 section 1.3 pointwise: exact two-floor identity and the sign bracket on conditional toy samples (mp on 40 samples, float on 1e6)."""
import numpy as np
import mpmath as mp
from math import comb
from common import check, summary
from brk_core import *

mp.mp.dps = 50
R = toy_R()


def Pn(n, p, m, Z):
    u = 1 - Z / m
    return m ** -p * sum(comb(p + j - 1, j) * u ** j for j in range(n))


for pair, node in [((5, 2), "q8r.3"), ((7, 6), "q8r.3"), ((7, 6), "q26r.3")]:
    t, s = pair
    nt, ns = t + 1, s + 1
    at, as_ = np.full(nt, 1 / nt), np.full(ns, 1 / ns)
    M = get_moments(pair, node)
    mt, ms = float(M[1, 0] / M[0, 0]), float(M[0, 1] / M[0, 0])
    L, lam = sampler(R, t, s, NODES[node])
    L = L[:, lam > 1e-12 * lam.max()]
    z = np.random.default_rng(3).standard_normal((1_000_000, L.shape[1]))
    y = np.exp(z @ L.T)
    Zt, Zs = (y[:, :nt] * at).sum(1), (y[:, nt:] * as_).sum(1)
    N = np.einsum("bu,uv,bv->b", y[:, :nt] * at, R[:nt, :ns], y[:, nt:] * as_)
    for r in (1, 2):
        for n in (2, 4, 3):
            Pt, Ps = Pn(n, r, mt, Zt), Pn(n, r, ms, Zs)
            et, es = 1 - Zt ** r * Pt, 1 - Zs ** r * Ps
            base = N / (Zt * Zs) ** r
            diff = base - N * Pt * Ps
            idr = np.abs(diff - base * (et + es - et * es)).max() / base.max()
            lo, up = -N * et * es / (Zt * Zs) ** r, N * (et + es) / (Zt * Zs) ** r
            vlo, vup = (diff < lo - 1e-12).sum(), (diff > up + 1e-12).sum()
            Kt, Ks = (sum(comb(n + j - 1, j) * m ** -j for j in range(r)) for m in (mt, ms))
            mlo, mup = -Kt * Ks * N * (1 - Zt / mt) ** n * (1 - Zs / ms) ** n, N * (Kt * (1 - Zt / mt) ** n + Ks * (1 - Zs / ms) ** n)
            wlo, wup = (diff < mlo - 1e-12).sum(), (diff > mup + 1e-12).sum()
            even = n % 2 == 0
            ok = idr < 1e-9 and ((vlo + vup + wlo + wup == 0) if even else True)
            name = f"pointwise {pair} {node} r={r} n={n}({'even' if even else 'ODD control'})"
            if even:
                check(name, ok, f"identity max rel dev {idr:.1e}; sign-bracket violations (lo,up) = ({vlo},{vup}); polynomial-envelope violations ({wlo},{wup}) of 1e6")
            else:
                check(name, idr < 1e-9 and (vlo + vup + wlo + wup) > 0, f"identity dev {idr:.1e}; control fires: sign-bracket violations ({vlo},{vup}), polynomial-envelope violations ({wlo},{wup}) of 1e6")
# mp spot check of the identity at Z/m > 2
mt = mp.mpf("1.2")
worst = 0
for r in (1, 2, 3):
    for n in (1, 2, 5):
        for _ in range(20):
            Zt, Zs, Nn = mp.mpf(1 + 6 * np.random.random()), mp.mpf(1 + 6 * np.random.random()), mp.mpf(np.random.random())
            Pt, Ps = Pn(n, r, mt, Zt), Pn(n, r, mt, Zs)
            et, es = 1 - Zt ** r * Pt, 1 - Zs ** r * Ps
            lhs = Nn / (Zt * Zs) ** r - Nn * Pt * Ps
            worst = max(worst, abs(lhs - Nn / (Zt * Zs) ** r * (et + es - et * es)))
check("identity_mp_Z/m>2", worst < 1e-40, f"two-floor identity, Z up to 7 with m=1.2 (Z/m up to 5.8): max abs dev {mp.nstr(worst, 3)}")
summary()

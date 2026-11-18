"""Answer 3.3 / 3.4 / 9.2: telescoped sub-clique contractions vs exact sums."""
import numpy as np
from common import check, summary
import k4_lib as L

rng = np.random.default_rng(0)


def make(T, cols, sizes=None, scale=0.4):
    sizes = sizes or [T, T - 1]
    N = sum(sizes)
    G = rng.standard_normal((N, N))
    S = G @ G.T
    S *= scale / np.abs(S).max()
    R = rng.standard_normal((sizes[cols[0]], sizes[cols[1]]))
    a = [rng.random(sizes[c]) + 0.1 for c in cols]
    a = [x / x.sum() for x in a]
    return L.Clique(S, sizes, cols, R, a)


ROLES = {"tstt-alt (t,s,t,s)": [0, 1, 0, 1], "(t,t,t,t)": [0, 0, 0, 0], "(t,s,s,t)": [0, 1, 1, 0]}
for name, cols in ROLES.items():
    for T in (5, 8, 12):
        c = make(T, cols)
        Wk = c.edges({**{e: "K" for e in L.EP}, (0, 1): "B"})
        Mb, Me = L.brute(c, Wk), L.exact_M(c)
        om, Wh = L.omitted(c)
        omb = L.brute(c, Wh)
        Mh = L.telescope(c)
        scale = abs(Mb)
        check(f"exact-blas {name} T={T}", abs(Mb - Me) < 1e-12 * scale, f"rel {abs(Mb-Me)/scale:.2e}")
        check(f"omitted-loop-vs-brute {name} T={T}", abs(om - omb) < 1e-12 * scale, f"rel {abs(om-omb)/scale:.2e}")
        res = abs((Mb - Mh) - om)
        check(f"M-Mhat=omitted {name} T={T}", res < 1e-12 * scale, f"resid/M {res/scale:.2e}, omitted/M {om/Mb:.3e}")
        b1, b2 = L.cs_bounds(c)
        fb, v = L.fallback(c)
        ao = abs(om)
        check(f"CS bound {name} T={T}", b1 >= ao, f"actual {ao:.3e} cs {b1:.3e} (ratio {b1/ao:.2f}) sharper {b2:.3e} (ratio {b2/ao:.2f}) fallback {fb:.3e} (ratio {fb/ao:.1f}) v={v:.3f}")
        check(f"sharper<=CS, >=actual {name} T={T}", ao <= b2 <= b1 * (1 + 1e-12), f"{b2/b1:.3f}")
        check(f"fallback >= actual {name} T={T}", fb >= ao, f"ratio {fb/ao:.1f}")
        if T == 8:
            # controls: each must fire (mismatch of the identity)
            for lab, kw in (("drop term 3", dict(drop=2)), ("drop term 1", dict(drop=0)), ("wrong: keep e_j as K", dict(incl="K")),
                            ("wrong: keep e_j as H", dict(incl="H"))):
                r = abs((Mb - L.telescope(c, **kw)) - om) / scale
                check(f"CONTROL {lab} {name}", r > 1e-6, f"resid/M {r:.2e} (must be large)")
            r = abs((Mb - L.telescope(c, swap=True)) - om) / scale
            print(f"INFO reverse-order telescope (K before, H after) {name}: resid/M {r:.2e} (also a valid identity; swap is not a control)")
            # reordering edges: omitted term unchanged
            r = abs((Mb - L.telescope(c, order=L.EP[::-1])) - om) / scale
            check(f"any edge order {name}", r < 1e-12, f"resid/M {r:.2e}")

# ---- 3.4: r vertices, m = C(r,2)-1 retained terms; verify r=5 identity (brute force) and the count formula
import itertools, math
T = 4
r = 5
G = rng.standard_normal((T, T))
S = G @ G.T
S *= 0.4 / np.abs(S).max()
a = [np.full(T, 1 / T) for _ in range(r)]
u = np.exp(np.diag(S) / 2) / T
Rm = rng.standard_normal((T, T))
pairs = [e for e in itertools.combinations(range(r), 2)]
E5 = [e for e in pairs if e != (0, 1)]
K, H = np.exp(S), np.exp(S) - 1


def val(kind, drop=None):
    ops, subs = [], []
    letters = "abcde"
    for v in range(r):
        ops.append(u)
        subs.append(letters[v])
    for e in pairs:
        if e == drop:
            continue
        ops.append(Rm * K if e == (0, 1) else (K if kind[e] == "K" else H))
        subs.append(letters[e[0]] + letters[e[1]])
    return np.einsum(",".join(subs) + "->", *ops, optimize=True)


allK = {e: "K" for e in pairs}
M5 = val(allK)
om5 = val({e: "H" for e in pairs})
M5h = sum(val({e: ("H" if i < j else "K") for i, e in enumerate(E5)}, drop=ej) for j, ej in enumerate(E5))
check("r=5 identity", abs(M5 - M5h - om5) < 1e-12 * abs(M5), f"m={len(E5)} terms (=C(5,2)-1={math.comb(5,2)-1}); resid/M {abs(M5-M5h-om5)/abs(M5):.2e}, omitted/M {om5/M5:.2e}")
for rr in (4, 5, 6):
    m = math.comb(rr, 2) - 1
    print(f"INFO r={rr}: m={m}, 2mT^(r-1)+mT^(r-2) at T=256: {2*m*256**(rr-1)+m*256**(rr-2):,}")
check("r=4 count 10T^3+5T^2", 2 * 5 * 256**3 + 5 * 256**2 == 168_099_840 and 10 * 256**3 + 5 * 256**2 == 168_099_840, "168,099,840")
check("T^4", 256**4 == 4_294_967_296, f"{256**4:,}; ratio {256**4/168099840:.2f}")

# ---- 9.2: N^2 = A12 B34 (numerators on edges (0,1),(2,3)), four missing-edge terms + omitted 4-cycle
for T in (6, 10):
    c = make(T, [0, 1, 0, 1], sizes=[T, T])
    R1 = c.R
    Bm = R1 * c.K[(0, 1)]
    Cm = R1 * c.K[(2, 3)]
    cross = [(0, 2), (0, 3), (1, 2), (1, 3)]

    def Wd_for(kind):
        d = {(0, 1): Bm, (2, 3): Cm}
        for e in cross:
            if e in kind:
                d[e] = c.K[e] if kind[e] == "K" else c.H[e]
        return d

    Wk = Wd_for({e: "K" for e in cross})
    Mb = L.brute(c, Wk)
    Mh = 0.0
    for j, ej in enumerate(cross):
        kind = {e: ("H" if i < j else "K") for i, e in enumerate(cross) if e != ej}
        Mh += L.missing_term(c.u, Wd_for(kind), ej)
    Wo = Wd_for({e: "H" for e in cross})
    om = L.brute(c, Wo)
    check(f"9.2 N^2 identity T={T}", abs(Mb - Mh - om) < 1e-12 * abs(Mb), f"resid/M {abs(Mb-Mh-om)/abs(Mb):.2e}, omitted/M {om/Mb:.3e}")
    pi, J = c.pi, {e: np.abs(c.H[e]) for e in cross}
    # 4-cycle 0-2-1-3-0 majorant: sum_{a,b} pi0 pi1 (sum_c pi2 J02 J12)(sum_d pi3 J03 J13)
    Pc = (J[(0, 2)] * pi[2]) @ J[(1, 2)].T
    Pd = (J[(0, 3)] * pi[3]) @ J[(1, 3)].T
    cyc = np.sum(np.outer(pi[0], pi[1]) * Pc * Pd)
    bnd = np.prod(c.z) * np.abs(Bm).max() * np.abs(Cm).max() * cyc
    check(f"9.2 4-cycle majorant T={T}", bnd >= abs(om), f"omitted {abs(om):.3e} majorant {bnd:.3e} ratio {bnd/abs(om):.2f}")
    Mh2 = sum(L.missing_term(c.u, Wd_for({e: ("H" if i < j else "K") for i, e in enumerate(cross) if e != ej}), ej) for j, ej in enumerate(cross) if j != 1)
    check(f"CONTROL 9.2 drop a term T={T}", abs(Mb - Mh2 - om) > 1e-6 * abs(Mb), f"resid/M {abs(Mb-Mh2-om)/abs(Mb):.2e}")
summary()

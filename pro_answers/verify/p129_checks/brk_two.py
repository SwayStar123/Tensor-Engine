"""P129 sections 1.3, 2.2, 2.3 (product), 2.4 cov: two-floor Taylor bracket, matrix bracket, fixed-P pair, product Gauss/Radau,
on the conditional two-row toy (exact moments E[N Z_t^i Z_s^j | g] vs conditional MC/GH truth of E[N/(Z_t^r Z_s^r)])."""
import sys
import numpy as np
import mpmath as mp
from math import comb
from common import check, summary
from brk_core import *
from brk_lib import gauss_from_moments, radau_from_moments

fmt = lambda x: mp.nstr(x, 7)


def Kc(n, p, m):
    return mp.fsum(comb(n + j - 1, j) * m ** -j for j in range(p))


def uz(n, m, axis):
    one = {(0, 0): mp.mpf(1), ((1, 0) if axis == 0 else (0, 1)): -1 / m}
    return ppow(one, n)


def Pz(n, p, m, axis):
    out = {}
    for j in range(n):
        out = padd(out, pscale(uz(j, m, axis), mp.mpf(comb(p + j - 1, j)) * m ** -p))
    return out


def taylor(M, mt, ms, r, n, Kfun=Kc):
    """Two-floor moment bracket of section 1.3 (even n)."""
    main = functional(pmul(Pz(n, r, mt, 0), Pz(n, r, ms, 1)), M)
    ut, us = uz(n, mt, 0), uz(n, ms, 1)
    Kt, Ks = Kfun(n, r, mt), Kfun(n, r, ms)
    up = main + Kt * functional(ut, M) + Ks * functional(us, M)
    lo = main - Kt * Ks * functional(pmul(ut, us), M)
    return lo, up


def pinv_form(A, v):
    E, Q = mp.eigsy(A)
    mx = max(abs(e) for e in E)
    keep = [i for i in range(len(E)) if E[i] > 1e-12 * mx]
    assert min(E) > -1e-12 * mx, "matrix not PSD"
    y = Q.T * v
    return mp.fsum(y[i] ** 2 / E[i] for i in keep), len(keep), len(E), (Q, E, keep)


def basis(h, mt, st, ms, ss):
    fz = {(1, 0): 1 / st, (0, 0): -mt / st}
    fw = {(0, 1): 1 / ss, (0, 0): -ms / ss}
    return [pmul(ppow(fz, a), ppow(fw, b)) for a in range(h + 1) for b in range(h + 1 - a)]


def matrix_bracket(M, r, h, stats):
    Dp = {(r, r): mp.mpf(1)}
    Dm1 = padd(Dp, {(0, 0): mp.mpf(-1)})
    phi = basis(h, *stats)
    n = len(phi)
    b = mp.matrix([functional(p, M) for p in phi])
    c = mp.matrix([functional(pmul(Dm1, p), M) for p in phi])
    A, B = mp.matrix(n, n), mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            pp = pmul(phi[i], phi[j])
            A[i, j] = functional(pmul(Dp, pp), M)
            B[i, j] = functional(pmul(pmul(Dp, Dm1), pp), M)
    lo, rk, nn, (Q, E, keep) = pinv_form(A, b)
    q, rkB, _, _ = pinv_form(B, c)
    up = functional({(0, 0): mp.mpf(1)}, M) - q
    # fixed-P pair with the optimal alpha = A^+ b
    y = Q.T * b
    alpha = Q * mp.matrix([y[i] / E[i] if i in keep else 0 for i in range(len(E))])
    Pp = padd(*[pscale(phi[i], alpha[i]) for i in range(n)])
    DP = pmul(Dp, Pp)
    L = padd(pscale(Pp, 2), pscale(pmul(DP, Pp), -1))
    omDP = padd({(0, 0): mp.mpf(1)}, pscale(DP, -1))
    U = padd(L, pmul(omDP, omDP))
    return lo, up, (functional(L, M), functional(U, M), L, U, rk, rkB, nn, [float(x) for x in alpha])


def product(M, r, kind, k):
    mh = [to_mp(M[j, j]) for j in range(M.shape[0] // 2 + 1)]
    if kind == "G":
        xs, ws, im = gauss_from_moments(mh, k)
    else:
        xs, ws, im = radau_from_moments(mh, k)
    return mp.fsum(w * x ** -r for x, w in zip(xs, ws)), im


def run(pair, node):
    R = toy_R()
    t, s = pair
    M = get_moments(pair, node)
    m00 = to_mp(M[0, 0])
    mt, ms = to_mp(M[1, 0]) / m00, to_mp(M[0, 1]) / m00
    vt = functional({(2, 0): 1}, M) / m00 - mt ** 2
    vs = functional({(0, 2): 1}, M) / m00 - ms ** 2
    st, ss = (mp.sqrt(vt), mp.sqrt(vs) if vs > 1e-30 else mp.mpf(1))
    tr = truth(R, t, s, NODES[node])
    res = {}
    for r in (1, 2):
        tv, se = tr[r - 1]
        if se > 0:
            best = None
            for hc in (0, 1, 2):
                fpL = matrix_bracket(M, r, hc, (mt, st, ms, ss))[2]
                rm, se_c = residual(R, t, s, NODES[node], Lfun(fpL[7], hc, (mt, st, ms, ss), r), r)
                if best is None or se_c < best[1]:
                    best = (float(fpL[0]) + rm, se_c, hc)
            print(f"   control-variate truth (h={best[2]} polynomial): plain MC {tv:.9f} -> {best[0]:.12f} +- {best[1]:.1e}")
            tv, se = best[0], best[1]
        tol = 4 * se + 1e-15
        rows = []
        for n in (2, 4, 6):
            if 2 * n <= KMAX:
                lo, up = taylor(M, mt, ms, r, n)
                rows.append((f"taylor n={n}", 2 * n, 2 * n - 2, lo, up))
        for h in range(5):
            dl, du = (2 * h + 2 * r, 2 * h + 4 * r)
            if du <= KMAX:
                lo, up, fp = matrix_bracket(M, r, h, (mt, st, ms, ss))
                rows.append((f"matrix h={h}", dl, du, lo, up))
                res[(r, h)] = fp
        for k in (1, 2, 3):
            if 4 * k <= KMAX:
                lo, _ = product(M, r, "G", k)
                up, _ = product(M, r, "R", k)
                rows.append((f"prodGR k={k}", 4 * k - 2, 4 * k, lo, up))
        print(f"== pair {pair} node {node} r={r}: truth {tv:.9f} +- {se:.1e}, m_t={fmt(mt)} m_s={fmt(ms)}")
        for name, dl, du, lo, up in rows:
            ok = lo <= tv + tol and tv - tol <= up
            check(f"{name} {pair} {node} r={r}", ok,
                  f"deg(lo,up)=({dl},{du}) lo {fmt(lo)} up {fmt(up)} width/value {fmt((up - lo) / tv)} lo-gap {fmt((tv - lo) / tv)} up-gap {fmt((up - tv) / tv)}")
        res[(r, "rows")] = (tv, rows)
        for D_ in (4, 6, 8, 10, 12):
            best = {}
            for name, dl, du, lo, up in rows:
                if max(dl, du) <= D_:
                    fam = name.split()[0]
                    w = (up - lo) / tv
                    if fam not in best or w < best[fam][0]:
                        best[fam] = (w, name)
            if best:
                win = min(best, key=lambda f: best[f][0])
                print("   budget deg<=%2d: " % D_ + ", ".join(f"{best[f][1]} {fmt(best[f][0])}" for f in best) + f"  -> narrowest: {win}")
        for n in (2, 4):
            lo1, up1 = taylor(M, mt, ms, r, n, Kfun=lambda n_, p_, m_: mp.mpf(1))
            print(f"   control K=1 (n={n}): lower {fmt(lo1)} upper {fmt(up1)} truth {tv:.9f} -> " + ("violated" if (lo1 > tv + tol or up1 < tv - tol) else "not violated here"))
        for n in (1, 3, 5):
            lo1, up1 = taylor(M, mt, ms, r, n)
            print(f"   control odd n={n}: lower {fmt(lo1)} upper {fmt(up1)} truth {tv:.9f} -> " + ("violated" if (lo1 > tv + tol or up1 < tv - tol) else "not violated here"))
        # fixed-P pair, p=q=r, optimal alpha
        for h in range(5):
            if (r, h) in res:
                Lv, Uv, L, U, rk, rkB, nn, _ = res[(r, h)]
                lo, up = [x for x in rows if x[0] == f"matrix h={h}"][0][3:5]
                pts = [(1 + mp.mpf(np.random.default_rng(i).random() ** 2 * 49), 1 + mp.mpf(np.random.default_rng(i + 999).random() ** 2 * 49)) for i in range(200)]
                pv = [(poly_eval(L, z, w), poly_eval(U, z, w), (z * w) ** -r) for z, w in pts]
                # pointwise validity is only guaranteed for the polynomial pair on z,w >= 1 where it holds algebraically
                okp = all(a <= c * (1 + mp.mpf(10) ** -30) and c <= b * (1 + mp.mpf(10) ** -30) for a, b, c in pv)
                check(f"fixedP h={h} {pair} {node} r={r}", abs(Lv - lo) < 1e-12 * abs(lo) and Lv <= tv + tol and tv - tol <= Uv and okp and Uv >= up - 1e-12 * abs(up),
                      f"int L = matrix lower (diff {fmt(Lv - lo)}), int U {fmt(Uv)} >= matrix upper {fmt(up)}, pointwise L<=1/D<=U on 200 pts [1,50]^2: {okp}, rank A {rk}/{nn} B {rkB}")
        # controls: orientation swap
        for h in range(3):
            if (r, h) in res:
                lo, up = [x for x in rows if x[0] == f"matrix h={h}"][0][3:5]
                if se > 0:
                    zl, zu = (tv - lo) / se, (up - tv) / se
                    print(f"   control swap h={h}: truth - lower = {zl:.1f} se (>0 => 'lower as upper' violated); upper - truth = {zu:.1f} se (>0 => 'upper as lower' violated)")
                else:
                    print(f"   control swap h={h}: truth - lower = {fmt(tv - lo)} ; upper - truth = {fmt(up - tv)} (exact truth)")
                check(f"control_swap h={h} {pair} {node} r={r}", tv - lo > tol, "lower-as-upper violated" if tv - lo > tol else "lower within tol of truth: swap not distinguishable")
    return res


def Lfun(alpha, h, stats, r):
    mt, st, ms, ss = [float(x) for x in stats]
    ab = [(a, b) for a in range(h + 1) for b in range(h + 1 - a)]

    def f(zt, zs):
        P = sum(al * ((zt - mt) / st) ** a * ((zs - ms) / ss) ** b for al, (a, b) in zip(alpha, ab))
        DP = (zt * zs) ** r * P
        return 2 * P - DP * P

    return f


def poly_eval(p, z, w):
    return mp.fsum(v * z ** a * w ** b for (a, b), v in p.items())


if __name__ == "__main__":
    for pair in PAIRS:
        for node in NODES:
            run(pair, node)
    summary()

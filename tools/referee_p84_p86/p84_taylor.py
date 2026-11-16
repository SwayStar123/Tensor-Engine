"""P84 §2.4: exact Gaussian Taylor coefficients of A, B, J, T, C1, C2 (target j = 0, no averaging), by sympy series of
the softmax in s and Isserlis moments of z ~ N(0, I_K). Independent of the answer's S_r / M_r route."""
import sys
import sympy as sp


def gauss_moment(poly, z):
    """E over independent standard normals of a polynomial in z."""
    poly = sp.Poly(sp.expand(poly), *z)
    total = 0
    for exps, coef in poly.terms():
        m = 1
        for e in exps:
            if e % 2:
                m = 0
                break
            m *= sp.factorial2(e - 1) if e else 1
        total += coef * m
    return sp.nsimplify(total)


def series_coeffs(K, order):
    s = sp.Symbol("s")
    z = sp.symbols(f"z0:{K}")
    # exp(s z_i) truncated, softmax as series in s up to s^order
    ex = [sum((s * zi) ** n / sp.factorial(n) for n in range(order + 1)) for zi in z]
    den = sum(ex)
    inv = sp.series(1 / den, s, 0, order + 1).removeO()
    p = [sp.expand(sp.series(e * inv, s, 0, order + 1).removeO()) for e in ex]

    def trunc(expr):
        return sp.expand(sp.series(sp.expand(expr), s, 0, order + 1).removeO())

    r = [p[i] - (1 if i == 0 else 0) for i in range(K)]
    rr = trunc(sum(ri * ri for ri in r))
    rz = trunc(sum(ri * zi for ri, zi in zip(r, z)))
    # H = diag(p) - p p^T
    Hr = [trunc(p[i] * r[i] - p[i] * sum(pk * rk for pk, rk in zip(p, r))) for i in range(K)]
    rHr = trunc(sum(ri * hri for ri, hri in zip(r, Hr)))
    trH = trunc(sum(pi - pi * pi for pi in p))
    zHr = trunc(sum(zi * hri for zi, hri in zip(z, Hr)))
    zHz = trunc(sum(zi * zi * pi for zi, pi in zip(z, p)) - sum(zi * pi for zi, pi in zip(z, p)) ** 2)
    funcs = {
        "A": rr,
        "B": rHr,
        "J": trunc(rz ** 2 - rr),
        "T": trunc(trH * rr),
        "C1": trunc(rz * zHr),
        "C2": trunc(rz ** 2 * zHz),
    }
    out = {}
    for name, f in funcs.items():
        poly = sp.Poly(f, s)
        out[name] = [gauss_moment(poly.coeff_monomial(s ** k), z) for k in range(order + 1)]
    return out


def claims(K):
    K = sp.Integer(K)
    d = K - 1
    A0, w = d / K, d / K ** 2
    return {
        "A": {0: A0, 2: d / K ** 2, 4: d * (K - 6) / (2 * K ** 3)},
        "B": {0: w, 2: 0, 4: d * (2 * K - 7) / K ** 4},
        "J": {0: 0, 2: A0},
        "T": {0: d ** 2 / K ** 2, 2: 0},
        "C1": {0: w, 2: d * (K - 2) / K ** 3},
        "C2": {0: (K ** 2 - 1) / K ** 2},
    }


fails = 0
for K in (2, 3, 4):
    got = series_coeffs(K, 4)
    want = claims(K)
    for name, cs in want.items():
        for k, v in cs.items():
            g = sp.simplify(got[name][k])
            ok = sp.simplify(g - v) == 0
            fails += not ok
            print(f"K={K} {name:2s} [s^{k}] engine-free exact {str(g):>12s}  claimed {str(sp.simplify(v)):>12s}  {'PASS' if ok else 'FAIL'}")
        odd = [sp.simplify(got[name][k]) for k in (1, 3)]
        bad = any(o != 0 for o in odd)
        fails += bad
        print(f"K={K} {name:2s} odd coefficients {odd} {'FAIL' if bad else 'PASS'}")
    # D1 = -B + T + 2 C1, D2 = -T - 2 C1 + C2
    D1 = [sp.simplify(-got['B'][k] + got['T'][k] + 2 * got['C1'][k]) for k in (0, 2)]
    D2_0 = sp.simplify(-got['T'][0] - 2 * got['C1'][0] + got['C2'][0])
    Ks = sp.Integer(K)
    want_D1 = [(Ks - 1) / Ks, 2 * (Ks - 1) * (Ks - 2) / Ks ** 3]
    ok = all(sp.simplify(a - b) == 0 for a, b in zip(D1, want_D1)) and D2_0 == 0
    fails += not ok
    print(f"K={K} D1 {D1} (claimed Kw, 2d(K-2)/K^3 = {want_D1}); D2(0) = {D2_0}  {'PASS' if ok else 'FAIL'}")
    print(f"K={K} [s^2] of C2 (enters D2 slope, not claimed): {sp.simplify(got['C2'][2])}")
print(f"{fails} FAIL")
sys.exit(fails > 0)

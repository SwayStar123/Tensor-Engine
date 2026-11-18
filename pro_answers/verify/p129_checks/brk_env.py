"""P129 section 2.3: rational-node polynomial envelopes of v^-r on [1, inf), exact Fractions; bivariate product envelope."""
import random
from fractions import Fraction as F
from common import check, summary

rnd = random.Random(1)


def mul(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def add(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else F(0)) + (b[i] if i < len(b) else F(0)) for i in range(n)]


def neg(a):
    return [-x for x in a]


def ev(p, v):
    return sum(c * v ** i for i, c in enumerate(p))


def trim(p):
    while len(p) > 1 and p[-1] == 0:
        p = p[:-1]
    return p


def inv_taylor(G, deg):
    """Taylor coefficients of 1/G through `deg` (G[0] = 1)."""
    c = [F(1)]
    for k in range(1, deg + 1):
        c.append(-sum((G[j] if j < len(G) else 0) * c[k - j] for j in range(1, k + 1)))
    return c


def envelope(G, r):
    """(1 - G S)/v^r with S = Taylor of 1/G through degree r-1; returns (poly, S, ok): ok iff the division by v^r is exact."""
    S = inv_taylor(G, r - 1)
    num = add([F(1)], neg(mul(G, S)))
    ok = all(c == 0 for c in num[:r])
    return trim(num[r:]), S, ok, num


def lower(xs, r):
    G = [F(1)]
    for x in xs:
        G = mul(G, mul([F(1), -1 / x], [F(1), -1 / x]))
    return G, *envelope(G, r)


def upper(xs, r):
    H = [F(1), F(-1)]
    for x in xs:
        H = mul(H, mul([F(1), -1 / x], [F(1), -1 / x]))
    return H, *envelope(H, r)


def pts():
    return [F(1), F(1) + F(1, 1000), F(2), F(7, 3)] + [F(1) + F(rnd.randint(0, 10 ** 6), 10 ** 4) for _ in range(150)] + [F(10 ** 6)]


for r in (1, 2):
    badL = badU = badpoly = badS = badT = 0
    cnt = 0
    for n in range(2, 6):
        for rep in range(10):
            xs = rnd.sample([F(rnd.randint(11, 90), 10) for _ in range(30)], n)
            xs = list(dict.fromkeys(xs))[:n]
            if len(xs) < n:
                continue
            cnt += 1
            G, L, S, okL, _ = lower(xs, r)
            badpoly += (not okL) or len(L) > 2 * n
            for v in pts():
                rem = F(1) / v ** r - ev(L, v)
                badL += rem != ev(G, v) * ev(S, v) / v ** r or rem < 0
            H, U, T, okU, _ = upper(xs[:n - 1], r)
            badpoly += (not okU) or len(U) > 2 * n - 1
            for v in pts():
                badU += ev(U, v) < F(1) / v ** r
            if r == 2:
                s1 = sum(1 / x for x in xs)
                badS += S != [F(1), 2 * s1]
                t1 = sum(1 / x for x in xs[:n - 1])
                badT += T != [F(1), 1 + 2 * t1]
    check(f"lower_r{r}", badL == 0 and badpoly == 0, f"{cnt} node sets n=2..5: polynomial (deg<=2n-1 / U deg<=2n-2) violations {badpoly}; v^-r-L = G S/v^r >= 0 violations {badL} on 155 exact pts")
    check(f"upper_r{r}", badU == 0, f"U >= v^-r violations {badU}")
    if r == 2:
        check("S1_T1_formulas", badS == 0 and badT == 0, f"S_1 = 1+2vsum 1/x, T_1 = 1+v(1+2 sum 1/x) mismatches {badS}, {badT}")

# --- controls
for r in (1, 2):
    xs = [F(3), F(5, 2), F(9, 2)]
    # drop (1-v): the 'upper' G S / v^r form lies BELOW v^-r
    G, U, T, ok, _ = lower(xs, r)
    below = sum(ev(U, v) < F(1) / v ** r for v in pts())
    check(f"control_drop(1-v)_r{r}", below > 0, f"U built without (1-v) is below v^-r at {below}/{len(pts())} points (it equals the lower envelope)")
    # wrong S degree / coefficient: division by v^r not exact (so not a polynomial)
    G = lower(xs, r)[0]
    if r == 2:
        for name, Sw in (("S deg 0 (S=1)", [F(1)]), ("S_1 with coefficient 1 not 2", [F(1), sum(1 / x for x in xs)])):
            num = add([F(1)], neg(mul(G, Sw)))
            nz = [i for i, c in enumerate(num[:r]) if c != 0]
            check(f"control_{name}", bool(nz), f"1 - G S has nonzero coefficient at v^{nz}: L is not a polynomial (pole)")
        H = upper(xs, 2)[0]
        num = add([F(1)], neg(mul(H, [F(1), 2 * sum(1 / x for x in xs)])))
        check("control_T1_replaced_by_S1", any(c != 0 for c in num[:2]), "using S_1 in place of T_1 for the upper envelope: 1 - H S_1 not divisible by v^2")

# --- bivariate product envelope on a grid of [1,50]^2 (exact), for r = 1, 2
for r in (1, 2):
    xs_z, xs_w = [F(3), F(11, 4)], [F(5, 2), F(7), F(9, 2)]
    _, Lz, _, _, _ = lower(xs_z, r)
    _, Lw, _, _, _ = lower(xs_w, r)
    _, Uz, _, _, _ = upper(xs_z[:1], r)
    _, Uw, _, _, _ = upper(xs_w[:2], r)
    grid = [F(1), F(11, 10), F(3, 2), F(2), F(3), F(5), F(8), F(13), F(20), F(30), F(50)] + [F(1) + F(rnd.randint(0, 490), 10) for _ in range(20)]
    badU = badL = badLL = tot = 0
    wmax = 0
    for z in grid:
        for w in grid:
            tot += 1
            f = F(1) / (z ** r * w ** r)
            Uv = ev(Uz, z) * ev(Uw, w)
            Lv = ev(Lz, z) * ev(Uw, w) + ev(Uz, z) * ev(Lw, w) - Uv
            badU += Uv < f
            badL += Lv > f
            badLL += ev(Lz, z) * ev(Lw, w) > f
    check(f"bivariate_r{r}", badU == 0 and badL == 0, f"U=U_z U_w, L=L_z U_w+U_z L_w-U_z U_w: violations U {badU}, L {badL} of {tot} grid points")
    check(f"control_LzLw_r{r}", badLL > 0, f"L_z L_w as lower bound violated at {badLL}/{tot} grid points")
summary()

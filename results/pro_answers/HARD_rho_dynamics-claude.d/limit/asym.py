"""alpha = 1/2 leading constant r_1 = lim rho_1 (L-1): quadrature of the pair kernel vs the exact T=1 limit recursion."""
import numpy as np

relu = lambda x: np.maximum(x, 0)


def r1_quadrature(c0, s1, s2, e1, e2, q0, m=2000):
    gam2 = s1 ** 2 * s2 ** 2 / 2
    a = c0 ** 2 * gam2 / q0
    t = (np.arange(m) + 0.5) / m
    x = 1 + a * t
    A = (2 * (e1 * s2 + e2 * s1) * (1 - x ** -0.5) + e1 * s2) / np.pi
    B = e2 * s1 / np.sqrt(2 * np.pi)
    r = np.sqrt(np.minimum.outer(x, x) / np.maximum.outer(x, x))
    K = np.outer(A, A) * r + np.sqrt(2 / np.pi) * r * B * np.add.outer(A, A) + (2 / np.pi) * B ** 2 * np.arcsin(r)
    Kxx = np.outer(A - e1 * s2 / np.pi, A - e1 * s2 / np.pi) * r
    return K.mean() / gam2, Kxx.mean() / gam2, np.mean((2 / np.pi) * np.arcsin(r)), a


def kappa_own_closed(a):
    y, t = 1 + a, np.sqrt(a)
    J = y * y / 4 - (2 / np.pi) * ((y - y * y / 4) * np.arcsin(y ** -0.5) + 0.75 * t) - t ** 3 / (2 * np.pi) + 0.5
    return 2 * J / a ** 2


def recursion(M, L, c0, s1, s2, e1, e2, q0, seed):
    """Exact T=1 limit (B=1, probe = train) with variance-reduced particle expectations."""
    g = np.random.default_rng(seed)
    N = lambda: g.standard_normal(M)
    E = np.mean
    c, n1, n2 = c0 / np.sqrt(L), e1 / np.sqrt(L), e2 / np.sqrt(L)
    gam2 = s1 ** 2 * s2 ** 2 / 2
    q = q0 + c * c * gam2 * np.arange(L + 1)
    R = 1.0
    p = R / q
    r, H1 = N(), np.sqrt(q0) * N()
    d = [None] * (L + 1)
    d[L] = np.sqrt(p[L]) * r
    for l in reversed(range(L)):
        d[l] = d[l + 1] + c * np.sqrt(gam2 * p[l + 1] / q[l]) * N()
    H0, H = H1, H1
    acc, tr, Dsum, D2 = 0.0, 0.0, 0.0, 0.0
    for l in range(L):
        S = np.sqrt(E(H ** 2))
        om = E(H0 * H) / (S * np.sqrt(q[l]))
        zeta = s1 * N()
        zh = om * zeta + np.sqrt(max(1 - om ** 2, 0)) * s1 * N()
        uh = s2 * np.sqrt(p[l + 1]) * N()
        b = (zeta > 0) * uh
        mu = c * c * s1 ** 2 / (S * np.sqrt(q[l])) * acc
        z1 = zh + mu * b - n1 * np.sqrt(2 / np.pi) * om * np.sign(b)
        p0, ph, p1 = relu(zeta), relu(zh), relu(z1)
        nu, kap = E(uh * (p1 - ph)) / p[l + 1], E((zeta > 0) * p1)
        acc += nu - n2 * kap * np.sqrt(2 / (np.pi * p[l + 1]))
        drift = nu * d[l + 1] - n2 * kap * np.sign(d[l + 1])
        v1 = s2 ** 2 * E(p1 ** 2)
        a = E(p0 * p1) / E(p0 ** 2)
        g0 = s2 * np.sqrt(E(p0 ** 2)) * N()
        g1 = a * g0 + s2 * np.sqrt(max(E(p1 ** 2) - a ** 2 * E(p0 ** 2), 0)) * N()
        H0 = H0 + c * g0
        H = H + c * (g1 + drift)
        tr += v1 + E(drift ** 2)
        Dsum = Dsum + drift
        D2 += E(drift ** 2)
    return (E(Dsum ** 2) - D2) / tr


if __name__ == "__main__":
    for a in (1e-3, 0.5, 2.0, 50.0, 1e6):
        m = 3000
        x = 1 + a * (np.arange(m) + 0.5) / m
        rr = np.sqrt(np.minimum.outer(x, x) / np.maximum.outer(x, x))
        print("kappa_own a=%g closed %.5f quadrature %.5f" % (a, kappa_own_closed(a), np.mean(2 / np.pi * np.arcsin(rr))))
    par = dict(c0=1.0, s1=1.2, s2=1.3, q0=1.0)
    for sc in (1.0, 0.2):
        e1, e2 = 0.5 * sc, 0.7 * sc
        r1, r1xx, kown, a = r1_quadrature(e1=e1, e2=e2, **par)
        print("scale %.1f: quadrature r1/sc^2 = %.5f (xi-xi part %.5f), kappa_own %.4f, a=%.3f" % (sc, r1 / sc ** 2, r1xx / sc ** 2, kown, a))
        for L in (12, 50, 200):
            v = [recursion(100_000, L, e1=e1, e2=e2, seed=s, **par) for s in (0, 1, 2)]
            print("   L=%d  rho_1 (L-1)/sc^2 = %.5f +- %.5f" % (L, np.mean(v) / sc ** 2, np.std(v) / sc ** 2))

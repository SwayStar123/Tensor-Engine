"""P79 target (ii) referee checks: the gated delta rule's position-0 row, by quadrature and Monte Carlo.

Run: python -m tools.referee_p79.row0. Every check prints PASS/FAIL against a stated prediction and tolerance.
"""
import math

import numpy as np
from scipy import integrate, special

RNG = np.random.default_rng(79)
D_K = 8
U = 1.3          # a fixed within-head energy u = |v|^2 / m
EPS_A = 0.5      # damped Adam's eps_A (scalar model, sigma_Z = 1)
C3 = 4 * math.pi / (3 * math.sqrt(3))
FAILS = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAILS.append(name)


# p_S: S = beta X, X the inner product of two uniform directions in R^d, beta = sigmoid(G), G ~ N(0, 1).
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)
GH_W = GH_W / GH_W.sum()
BETAS = special.expit(GH_X)
CD = special.gamma(D_K / 2) / (math.sqrt(math.pi) * special.gamma((D_K - 1) / 2))
AD = (D_K - 3) / 2


def p_s(s):
    z = np.clip(np.abs(np.asarray(s, float))[..., None] / BETAS, 0, 1)
    return np.sum(GH_W / BETAS * CD * (1 - z * z) ** AD, axis=-1)


P0 = float(p_s(0.0))
LIP = float(np.max(np.abs(np.gradient(p_s(np.linspace(-1, 1, 200001)), 1e-5))))


def kern(s, eps, u=U):
    return eps / (eps + u * s * s) ** 1.5


def contact(f, eps, u=U):
    """Integral of f(s) over s in [-1, 1] (S's support), in the scaled variable t = s sqrt(u / eps)."""
    a = math.sqrt(eps / u)
    T = 1 / a
    pts = [x for x in (-1.0, -0.1, 0.0, 0.1, 1.0) if abs(x) < T]
    val, _ = integrate.quad(lambda t: f(a * t) * a, -T, T, points=pts, limit=4000, epsabs=0, epsrel=1e-11)
    return val


def lemma5():
    """Lemma 5: p_S(0) = c_d E[1/beta] (no clamp); Monte Carlo histogram of S near 0."""
    n = 4_000_000
    q = RNG.standard_normal((n, D_K))
    k = RNG.standard_normal((n, D_K))
    x = np.einsum("ij,ij->i", q, k) / np.linalg.norm(q, axis=1) / np.linalg.norm(k, axis=1)
    s = special.expit(RNG.standard_normal(n)) * x
    h = 0.01
    emp = np.mean(np.abs(s) < h) / (2 * h)
    se = math.sqrt(emp * 2 * h * (1 - emp * 2 * h) / n) / (2 * h)
    pred = CD * np.sum(GH_W / BETAS)
    eib = sum(math.comb(1, l) * math.exp(l * l / 2) for l in range(2))  # (2.44), j = 1, mu = 0, tau = 1
    check("Lemma 5 p_S(0) = c_d E[1/beta]", abs(emp - pred) < 4 * se + 1e-3 and abs(np.sum(GH_W / BETAS) - eib) < 1e-9,
          f"MC {emp:.4f} +- {se:.4f}, formula {pred:.4f}; E 1/beta {np.sum(GH_W / BETAS):.6f} vs (2.44) {eib:.6f}")


def lemma2_3():
    """Lemma 2 (bound 2.7) and Lemma 3 (bound 2.8) with g = p_S; the H1 rate is eps log(1/eps), H2 the eps^-1/2 law."""
    m2 = CD * AD * np.sum(GH_W / BETAS ** 3) * 2  # |g(s)+g(-s)-2g(0)| <= 2 c_d a_d E A^-3 s^2 (2.42)
    errs = []
    for eps in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        i1 = contact(lambda s: kern(s, eps) * p_s(s), eps)
        err = i1 - 2 * P0 / math.sqrt(U)
        a = 1.0
        bound = m2 * eps / U ** 1.5 * (math.asinh(a * math.sqrt(U / eps)) - a * math.sqrt(U) / math.sqrt(eps + U * a * a))
        bound += 2 * P0 * eps / (U ** 1.5 * a * a)
        errs.append((eps, err))
        check(f"Lemma 2 (2.7) eps={eps:g}", abs(err) <= bound, f"error {err:.3e} <= bound {bound:.3e}")
        i2 = contact(lambda s: kern(s, eps) ** 2 * p_s(s), eps)
        lead = 3 * math.pi * P0 / (8 * math.sqrt(U * eps))
        b2 = math.pi * m2 * math.sqrt(eps) / (16 * U ** 1.5)
        check(f"Lemma 3 (2.8) eps={eps:g}", abs(i2 - lead) <= b2, f"I2 {i2:.6e} lead {lead:.6e} |diff| {abs(i2-lead):.2e} <= {b2:.2e}")
    g2 = -2 * AD * CD * np.sum(GH_W / BETAS ** 3)  # p_S''(0)
    A = g2 / (2 * U ** 1.5)  # error = A eps log(1/eps) + B eps + o(eps)
    r = [(e - A * eps * math.log(1 / eps)) / eps for eps, e in errs]
    check("H1 rate: I1 - 2p(0)/sqrt u = (p''(0)/(2u^1.5)) eps log(1/eps) + O(eps)", abs(r[-1] - r[-2]) < 0.01 * abs(r[-1]),
          "(err - A eps log)/eps: " + " ".join(f"{x:.4f}" for x in r))


def random_u():
    """Fixed d_v: the exact coefficient uses U = |v|^2/m (random), not sigma_v^2. Finite-difference MC of the exact row map.

    Coincident SGD reads E[(L.v)^2 int K_U^2 p] = (3 pi p(0) / (8 sqrt eps)) E[(L.v)^2 U^-1/2]
    = ... |L|^2 sigma_v E[chi_m] / sqrt m; the sigma_v^2 population form gives |L|^2 sigma_v (ratio E chi_m / sqrt m)."""
    m, sig, eps = D_K, 1.0, 1e-6
    n = 400_000
    v = sig * RNG.standard_normal((n, m))
    L = np.zeros(m)
    L[0] = 1.0
    uu = np.sum(v * v, 1) / m
    # d/ds of RMS_eps(s v) . L at s drawn on the contact scale: exact derivative check by central differences
    s = RNG.standard_normal(n) * math.sqrt(eps)
    h = 1e-3 * math.sqrt(eps)

    def y(ss):
        o = ss[:, None] * v
        return (o / np.sqrt(eps + np.mean(o * o, 1))[:, None]) @ L
    fd = (y(s + h) - y(s - h)) / (2 * h)
    exact = (v @ L) * kern(s, eps, uu)
    check("(2.3) d_s Y = v K_{eps,U}(s)", np.max(np.abs(fd - exact) / (np.abs(exact) + 1e-300)) < 1e-5,
          f"max rel err {np.max(np.abs(fd - exact) / (np.abs(exact) + 1e-300)):.1e}")
    mc = np.mean((v @ L) ** 2 / np.sqrt(uu))
    se = np.std((v @ L) ** 2 / np.sqrt(uu)) / math.sqrt(n)
    pred = sig * math.sqrt(2) * special.gamma((m + 1) / 2) / special.gamma(m / 2) / math.sqrt(m)
    check("random-U coefficient E[(L.v)^2 U^-1/2] = sigma E chi_m / sqrt m (not sigma)", abs(mc - pred) < 4 * se and abs(pred - sig) > 8 * se,
          f"MC {mc:.4f} +- {se:.4f}, exact {pred:.4f}, sigma_v-form {sig:.4f} (overstates by {sig / pred - 1:.2%})")
    # Lemma 2 with random U: mean of 2/sqrt(U) vs 2/sigma, (2.5)
    eu = np.mean(uu ** -0.5)
    pred5 = math.sqrt(m / (2 * sig ** 2)) ** 1 * special.gamma(m / 2 - 0.5) / special.gamma(m / 2)
    check("(2.5) E U^-1/2", abs(eu - pred5) < 4 * np.std(uu ** -0.5) / math.sqrt(n), f"MC {eu:.4f} vs {pred5:.4f}")


def theorem2():
    """Theorem 2's scalar model: C ~ N(0, tau^2 I_K), Z = C.l_T; MC of mu over heads vs (2.18), (2.19), (2.25), (2.26)."""
    K, tau, eps = 3, 1.0, 1e-3
    lT = np.array([-1 / 3, 2 / 3, -1 / 3])
    n = 2_000_000
    C = tau * RNG.standard_normal((n, K))
    Z = C @ lT
    # sample S from p_S
    q = RNG.standard_normal((n, D_K))
    k = RNG.standard_normal((n, D_K))
    S = special.expit(RNG.standard_normal(n)) * np.einsum("ij,ij->i", q, k) / np.linalg.norm(q, axis=1) / np.linalg.norm(k, axis=1)
    q2 = RNG.standard_normal((n, D_K))
    k2 = RNG.standard_normal((n, D_K))
    S2 = special.expit(RNG.standard_normal(n)) * np.einsum("ij,ij->i", q2, k2) / np.linalg.norm(q2, axis=1) / np.linalg.norm(k2, axis=1)
    i1 = contact(lambda s: kern(s, eps) * p_s(s), eps)
    i2 = contact(lambda s: kern(s, eps) ** 2 * p_s(s), eps)
    unit = lT / np.linalg.norm(lT)
    cases = {
        "coincident SGD (2.18)": (C * (kern(S, eps) ** 2 * Z)[:, None], tau ** 2 * lT * i2),
        "coincident sign (2.19)": (C * (kern(S, eps) * np.sign(Z))[:, None], tau * math.sqrt(2 / math.pi) * unit * i1),
        "independent SGD (2.25)": (C * (kern(S, eps) * kern(S2, eps) * Z)[:, None], tau ** 2 * lT * i1 * i1),
        "independent sign (2.26)": (C * (kern(S, eps) * np.sign(Z))[:, None], tau * math.sqrt(2 / math.pi) * unit * i1),
    }
    for name, (x, pred) in cases.items():
        mc, se = x.mean(0), x.std(0) / math.sqrt(n)
        z = np.max(np.abs(mc - pred) / se)
        check(name, z < 4.5, f"MC {np.round(mc, 3)} vs {np.round(pred, 3)} (max |z| {z:.1f})")


def adam_coincident(eps, lam_scale=1.0):
    """E|Z| (I1 - J(eps_A/|Z|)) with sigma_Z = 1, by 2-D quadrature (Z by Gauss-Laguerre-like quad)."""
    def inner(z):
        lam = EPS_A / z
        return z * contact(lambda s: kern(s, eps) * lam / (kern(s, eps) + lam) * p_s(s), eps)
    val, _ = integrate.quad(lambda z: 2 * inner(z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), 0, 12, limit=200, epsrel=1e-9)
    return val


def mz(q):
    return 2 ** (q / 2) * special.gamma((q + 1) / 2) / math.sqrt(math.pi)


def adam():
    """(2.34)-(2.35): coincident Adam's defect from sign is C3 p(0)/sqrt(u) eps_A^(2/3) E|Z|^(1/3) eps^(1/3) + O(eps^(2/3));
    (2.39): non-coincident isolated Adam vanishes as eps^(1/3)."""
    for eps in (1e-4, 1e-6, 1e-8):
        d = adam_coincident(eps)
        lead = C3 * P0 / math.sqrt(U) * EPS_A ** (2 / 3) * mz(1 / 3) * eps ** (1 / 3)
        bound = eps ** (2 / 3) * (15 * P0 / (4 * math.sqrt(U)) * EPS_A ** (4 / 3) * mz(-1 / 3) + C3 * LIP / U * EPS_A ** (1 / 3) * mz(2 / 3))
        check(f"(2.34)-(2.35) coincident Adam defect eps={eps:g}", abs(d - lead) <= bound,
              f"defect {d:.5e}, lead {lead:.5e}, |diff| {abs(d - lead):.2e} <= bound {bound:.2e}; defect/(eps log 1/eps) = {d / (eps * math.log(1 / eps)):.1f}")
    for eps in (1e-4, 1e-6, 1e-8):
        i1 = contact(lambda s: kern(s, eps) * p_s(s), eps)

        def inner(z):
            lam = EPS_A / z
            return z * contact(lambda s: kern(s, eps) / (kern(s, eps) + lam) * p_s(s), eps)
        m_, _ = integrate.quad(lambda z: 2 * inner(z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), 0, 12, limit=200, epsrel=1e-9)
        x = i1 * m_
        lead = 2 * C3 * P0 * P0 / U * EPS_A ** (-1 / 3) * mz(4 / 3) * eps ** (1 / 3)
        pmax = float(np.max(p_s(np.linspace(-1, 1, 20001))))
        dT = 15 * P0 / (4 * math.sqrt(U)) * EPS_A ** (1 / 3) * mz(2 / 3) + C3 * LIP / U * EPS_A ** (-2 / 3) * mz(5 / 3)
        cT = C3 * P0 / math.sqrt(U) * EPS_A ** (-1 / 3) * mz(4 / 3)
        m2 = CD * AD * np.sum(GH_W / BETAS ** 3) * 2
        eH = m2 * eps / U ** 1.5 * (math.asinh(math.sqrt(U / eps)) - math.sqrt(U) / math.sqrt(eps + U)) + 2 * P0 * eps / U ** 1.5
        bound = 2 * pmax / math.sqrt(U) * dT * eps ** (2 / 3) + cT * eH * eps ** (1 / 3)
        check(f"(2.39)-(2.40) non-coincident isolated Adam ~ eps^(1/3), eps={eps:g}", abs(x - lead) <= bound,
              f"value {x:.5e}, lead {lead:.5e}, ratio {x / lead:.4f}, |diff| {abs(x - lead):.2e} <= bound {bound:.2e}")


def background():
    """Beyond P79: a regular background gradient (another position's class coefficient l') makes SIGN's error eps^(1/3) too,
    with or without coincidence. Per head the train gradient is K(S_T) Z + Z', Z' = C.l'; by Gaussian conditioning
    E[C sign(a Z + Z')] = tau sqrt(2/pi) unit(a l + l')."""
    lT = np.array([-1 / 3, 2 / 3, -1 / 3])
    lp = np.array([2 / 3, -1 / 3, -1 / 3])

    def unit(a):
        w = a * lT + lp
        return w / np.linalg.norm(w)
    out = {}
    for eps in (1e-4, 1e-6, 1e-8, 1e-10):
        co = np.array([contact(lambda s, j=j: kern(s, eps) * unit(kern(s, eps))[j] * p_s(s), eps) for j in range(3)])
        lim_co = 2 * P0 / math.sqrt(U) * lT / np.linalg.norm(lT)
        nc_t = np.array([integrate.quad(lambda s, j=j: unit(kern(s, eps))[j] * p_s(s), -1, 1, points=[0], limit=4000, epsrel=1e-11)[0] for j in range(3)])
        i1 = contact(lambda s: kern(s, eps) * p_s(s), eps)
        nc = i1 * nc_t
        lim_nc = 2 * P0 / math.sqrt(U) * unit(0.0)
        out[eps] = (np.linalg.norm(co - lim_co), np.linalg.norm(nc - lim_nc))
    e = sorted(out)
    for j, name in enumerate(("coincident", "non-coincident")):
        sl = math.log(out[e[1]][j] / out[e[0]][j]) / math.log(e[1] / e[0])
        check(f"sign + background, {name}: error slope in eps is 1/3 (not ~1)", abs(sl - 1 / 3) < 0.03,
              f"errors {[f'{out[x][j]:.3e}' for x in e]}, slope {sl:.3f}")


def h4():
    """Theorem 3 / H4: d_k = d_v = d, Q = Z^2/(a^2 + Z^2); 1 - E Q = J(a) (2.47) and bound (2.48); H4's leading form."""
    d, sig, beta, eps = D_K, 1.0, 0.6, 1e-3
    n = 2_000_000
    q = RNG.standard_normal((n, d))
    k = RNG.standard_normal((n, d))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    v = sig * RNG.standard_normal((n, d))
    o = beta * np.einsum("ij,ij->i", q, k)[:, None] * v
    Q = np.mean(o * o, 1) / (eps + np.mean(o * o, 1))
    a = math.sqrt(d * eps) / (beta * sig)
    J = a * math.sqrt(math.pi / 2) * math.exp(a * a / 2) * special.erfc(a / math.sqrt(2))
    mc, se = 1 - Q.mean(), Q.std() / math.sqrt(n)
    check("(2.47) 1 - E Q = J(a)", abs(mc - J) < 4 * se, f"MC {mc:.5f} +- {se:.5f}, J(a) {J:.5f}")
    lo = math.sqrt(math.pi / 2) * a - a * a
    check("(2.48) 0 <= J - sqrt(pi/2) a + a^2 <= (1/2) sqrt(pi/2) a^3", 0 <= J - lo <= 0.5 * math.sqrt(math.pi / 2) * a ** 3,
          f"J - lead {J - lo:.3e}, cap {0.5 * math.sqrt(math.pi / 2) * a ** 3:.3e}; H4 lead sqrt(pi eps d/2)/(beta sigma_v) = {math.sqrt(math.pi * eps * d / 2) / (beta * sig):.4f}")


def beta_gate():
    """(2.13): a coincident SGD sigmoid-gate row term vanishes as sqrt(eps): int s^2 K^2 p = pi p(0) sqrt(eps)/(8 u^1.5) + O(eps^1.5)."""
    for eps in (1e-4, 1e-6):
        v = contact(lambda s: s * s * kern(s, eps) ** 2 * p_s(s), eps)
        lead = math.pi * P0 * math.sqrt(eps) / (8 * U ** 1.5)
        m2 = CD * AD * np.sum(GH_W / BETAS ** 3) * 2
        check(f"(2.13)-(2.14) gate row eps={eps:g}", abs(v - lead) <= 3 * math.pi * m2 / (16 * U ** 2.5) * eps ** 1.5,
              f"{v:.6e} vs {lead:.6e}")


if __name__ == "__main__":
    print(f"p_S(0) = {P0:.6f}, Lipschitz {LIP:.4f}, u = {U}")
    lemma5()
    lemma2_3()
    random_u()
    theorem2()
    adam()
    background()
    h4()
    beta_gate()
    print(f"\n{len(FAILS)} FAIL: {FAILS}")

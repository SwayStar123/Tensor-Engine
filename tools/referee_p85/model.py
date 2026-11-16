"""P85 on the exact row model: mu_eps = E[C K(s_H) d_H psi(G)] for psi = id, sign, damped Adam, cases (a)/(b), with and
without background. Heads are sampled (Theta = C, d's, U's, beta's) and the s-integrals done exactly per head, on the
same heads at every eps, so mu_eps - mu_0 and the coefficient Gamma are compared for one (empirical) law without noise.
A brute-force Monte Carlo over q, k, v checks the conditional integration.

Run: python -m tools.referee_p85.model. Every check prints PASS/FAIL against a stated prediction.
"""
import math
import sys

import numpy as np
from scipy import integrate, special

from .common import EPSS, check, slope, summary

RNG = np.random.default_rng(85)
DK, DV, SIGV, MU, TAU = 8, 8, 1.0, 0.0, 1.0
KC, TAUC = 3, 1.0
ETA = 0.5
L1 = np.array([1.0, -0.5, -0.5])
LBG = np.array([0.3, 0.5, -0.8])
AL = (DK - 3) / 2
CD = special.gamma(DK / 2) / (math.sqrt(math.pi) * special.gamma((DK - 1) / 2))
ZETA = 2 / (3 * math.sqrt(3))
OPT = dict(epsabs=0, epsrel=1e-13, limit=500)


def dens(s, beta):
    z = abs(s) / beta
    return CD / beta * (1 - z * z) ** AL if z < 1 else 0.0


def kern(s, eps, u):
    return eps / (eps + u * s * s) ** 1.5


def pts(eps, u, top, extra=()):
    sig = math.sqrt(eps / u)
    out = [sig * 4 ** k for k in range(40) if sig * 4 ** k < top]
    return sorted(set(out + [e for e in extra if 0 < e < top]))


def sint(f, eps, u, beta, extra=()):
    """2 int_0^beta f(s) ds."""
    p = [0.0] + pts(eps, u, beta, extra) + [beta]
    return 2 * sum(integrate.quad(f, lo, hi, **OPT)[0] for lo, hi in zip(p[:-1], p[1:]))


def mass(r, beta):
    z = r / beta
    return 1.0 if z >= 1 else special.betainc(0.5, (DK - 1) / 2, z * z)


def radius(eps, a, b, u):
    h = eps ** (1 / 3)
    x = abs(a / b) ** (2 / 3) - h
    return h / math.sqrt(u) * math.sqrt(x) if x > 0 else 0.0


def psi_d(t):
    return t / (abs(t) + ETA)


PSI = {"sign": np.sign, "damped": psi_d, "id": lambda t: t}


def EN(g, kinks=()):
    """E g(N), N the damped-Adam noise of (3.12), via N = eta w/(1-|w|), w ~ U(-1, 1)."""
    ws = sorted({-1.0, 0.0, 1.0} | {k / (ETA + abs(k)) for k in kinks})
    return sum(integrate.quad(lambda w: g(ETA * w / (1 - abs(w))) / 2, lo, hi, epsabs=0, epsrel=1e-11, limit=400)[0]
               for lo, hi in zip(ws[:-1], ws[1:]))


def J_i(b, a, u):
    return 4 * np.sign(a) / math.sqrt(u) * abs(a / b) ** (1 / 3) if a * b < 0 else 0.0


def J_c(b, a, u):
    return -2 * np.sign(a) / math.sqrt(u) * abs(b / a) ** (2 / 3) if a * b < 0 else 0.0


def sample(n, bg):
    beta = lambda: special.expit(MU + TAU * RNG.standard_normal(n))
    U = lambda: SIGV ** 2 * RNG.chisquare(DV, n) / DV
    C = TAUC * RNG.standard_normal((n, KC))
    return dict(C=C, dH=RNG.uniform(-0.5, 1.5, n), d1=RNG.uniform(-0.5, 1.5, n), U1=U(), b1=beta(), UH=U(), bH=beta(),
                a=(C @ L1) * RNG.uniform(-0.5, 1.5, n) * 0 + 0, bg=C @ LBG if bg else np.zeros(n))


def heads(n, bg):
    th = sample(n, bg)
    th["a"] = (th["C"] @ L1) * th["d1"]
    return th


def I1(eps, u, beta):
    return sint(lambda s: dens(s, beta) * kern(s, eps, u), eps, u, beta)


def row(psi, case, eps, a, b, u1, b1, uH, bH):
    """Conditional s-integral of K_H psi(G) for one head (scalar factor of V = C d_H)."""
    f = PSI[psi]
    kink = (radius(eps, a, b, u1),) if a * b < 0 else ()
    if case == "a":
        H = I1(eps, uH, bH)
        if psi == "sign":
            F = np.sign(a) if b == 0 else np.sign(b) + (2 * np.sign(a) * mass(kink[0], b1) if kink else 0.0)
        elif psi == "id":
            F = b + a * I1(eps, u1, b1)
        else:
            F = sint(lambda s: dens(s, b1) * f(b + a * kern(s, eps, u1)), eps, u1, b1, kink)
        return H * F
    if psi == "id":
        return b * I1(eps, u1, b1) + a * sint(lambda s: dens(s, b1) * kern(s, eps, u1) ** 2, eps, u1, b1)
    return sint(lambda s: dens(s, b1) * kern(s, eps, u1) * f(b + a * kern(s, eps, u1)), eps, u1, b1, kink)


def lead(psi, case, a, b, u1, b1, uH, bH):
    """(mu_0 | head, Gamma | head) from (4.5)-(4.6), (4.10)-(4.11); sign without background uses sign(a) (see report)."""
    p10, pH0 = CD / b1, CD / bH
    AH = 2 * pH0 / math.sqrt(uH)
    if case == "a":
        if psi == "sign":
            return (AH * (np.sign(b) if b else np.sign(a)), AH * p10 * J_i(b, a, u1) if b else 0.0)
        Ji = EN(lambda n: J_i(b + n, a, u1), (-b,))
        return AH * psi_d(b), AH * p10 * Ji
    A1 = 2 * p10 / math.sqrt(u1)
    if psi == "sign":
        return A1 * np.sign(a), p10 * J_c(b, a, u1)
    return A1 * np.sign(a), p10 * EN(lambda n: J_c(b + n, a, u1), (-b,))


def bound(psi, case, eps, a, b, u1, b1, uH, bH):
    """Per-head remainder bound: (4.7) with the one-position (4.8), or (4.15) with m = 1 (q = 5/6)."""
    h = eps ** (1 / 3)
    p10, pH0 = CD / b1, CD / bH
    w1, wH = (DK - 2) / b1 ** 2, (DK - 2) / bH ** 2
    if case == "a":
        AH = 2 * pH0 / math.sqrt(uH)

        def per(bt):
            if a * bt >= 0:
                return 0.0
            v = abs(bt / a) ** (1 / 3) / math.sqrt(u1)
            r = abs(a / bt) ** (1 / 3) / math.sqrt(u1)
            return 4 * p10 * v + 2 * w1 * r * r
        sc = per(b) if psi == "sign" else EN(per, (-b,))
        return ZETA * math.sqrt(eps) * wH / uH + h * h * AH * sc
    q = 5 / 6
    m = abs(b) ** q if psi == "sign" else EN(lambda n: abs(b + n) ** q, (-b,))
    return 2 * p10 / math.sqrt(u1) * m / abs(a) ** q * eps ** (5 / 12) + ZETA * w1 / u1 * math.sqrt(eps)


def run(psi, case, bg, n):
    th = heads(n, bg)
    V = th["C"] * th["dH"][:, None]
    rows, mu0, gam, bnd = [], np.zeros(KC), np.zeros(KC), []
    keys = [(th["a"][i], th["bg"][i], th["U1"][i], th["b1"][i], th["UH"][i], th["bH"][i]) for i in range(n)]
    if case == "b":
        keys = [(a, b, u1, b1, u1, b1) for a, b, u1, b1, _, _ in keys]
    l0 = np.array([lead(psi, case, *k) if psi != "id" else (0.0, 0.0) for k in keys])
    mu0, gam = V.T @ l0[:, 0] / n, V.T @ l0[:, 1] / n
    out = []
    for eps in EPSS:
        r = np.array([row(psi, case, eps, *k) for k in keys])
        mu = V.T @ r / n
        bd = np.mean(np.linalg.norm(V, axis=1) * np.array([bound(psi, case, eps, *k) for k in keys])) if psi != "id" else 0.0
        out.append((eps, mu, bd))
    return mu0, gam, out, th, V, keys


def bounded(n):
    """Targets 1 and 4: order, coefficient and bound of the eps^(1/3) correction; the limits table at 1e-6."""
    for psi in ("sign", "damped"):
        for case in ("a", "b"):
            for bg in (True, False):
                mu0, gam, out, *_ = run(psi, case, bg, n)
                tag = f"{psi} case ({case}) {'bg' if bg else 'no bg'}"
                dev = [np.linalg.norm(mu - mu0) for _, mu, _ in out]
                rem = [np.linalg.norm(mu - mu0 - eps ** (1 / 3) * gam) for eps, mu, _ in out]
                rat = [np.dot(mu - mu0, gam) / (eps ** (1 / 3) * np.dot(gam, gam)) if np.any(gam) else float("nan") for eps, mu, _ in out]
                sl = slope(EPSS, dev)
                e6 = [x for x in out if x[0] == 1e-6][0]
                print(f"      {tag}: |mu_0| {np.linalg.norm(mu0):.4f}, |Gamma| {np.linalg.norm(gam):.4f}; at 1e-6 |mu - mu_0| "
                      f"{np.linalg.norm(e6[1] - mu0):.4e}, 0.01|Gamma| {0.01 * np.linalg.norm(gam):.4e}, |mu|  {np.linalg.norm(e6[1]):.4f}, "
                      f"bound on |R| {e6[2]:.3e}; remainder slope {slope(EPSS, rem):.3f}")
                if psi == "sign" and not bg:
                    check(f"{tag}: limit exists, correction is the held kernel's eps log(1/eps) only", sl > 0.8,
                          f"slope of |mu_eps - mu_0| {sl:.3f} (mu_0 uses sign(a_1): the table's psi(Z') = 0 is wrong here)")
                    continue
                sla = slope(EPSS[3:], dev[3:])
                check(f"{tag}: correction order 1/3", abs(sla - 1 / 3) < 0.02, f"slope {sla:.4f} over 1e-7..1e-10 ({sl:.4f} over 1e-4..1e-10)")
                check(f"{tag}: measured/predicted Gamma -> 1", abs(rat[-1] - 1) < 0.02 and abs(rat[-1] - 1) <= abs(rat[0] - 1) + 1e-3,
                      f"projection ratio {rat[0]:.4f} (1e-4), {rat[2]:.4f} (1e-6), {rat[-1]:.5f} (1e-10)")
                check(f"{tag}: remainder within the answer's bound", all(np.linalg.norm(mu - mu0 - eps ** (1 / 3) * gam) <= bd for eps, mu, bd in out),
                      f"max |R|/bound {max(np.linalg.norm(mu - mu0 - eps ** (1 / 3) * gam) / bd for eps, mu, bd in out):.3e}")


def identity(n):
    """Target 2: psi = id, case (b): eps^-1/2 A (8.11) + M_0 (8.17) + sqrt(eps) B (8.12) + eps log M_1 (8.18)."""
    for bg in (True, False):
        th = heads(n, bg)
        V = th["C"] * th["dH"][:, None]
        a, b, u, be = th["a"], th["bg"], th["U1"], th["b1"]
        w = u * be ** 2
        Ac = 3 * math.pi * CD / 8 * (V.T @ (a / np.sqrt(w))) / n
        Bc = -AL * CD * math.pi / 8 * (V.T @ (a / w ** 1.5)) / n
        M0 = (V.T @ (b * 2 * CD / np.sqrt(w))) / n
        M1 = (V.T @ (b * (-AL * CD) / w ** 1.5)) / n
        res = []
        for eps in EPSS:
            mu = np.zeros(KC)
            for i in range(n):
                mu += V[i] * row("id", "b", eps, a[i], b[i], u[i], be[i], u[i], be[i])
            mu /= n
            res.append(np.linalg.norm(mu - (Ac / math.sqrt(eps) + M0 + math.sqrt(eps) * Bc + eps * math.log(1 / eps) * M1)))
            if eps == 1e-6:
                lead_r = np.linalg.norm(mu - M0) / np.linalg.norm(Ac / math.sqrt(eps))
        sl = slope(EPSS, res)
        tag = "bg" if bg else "no bg"
        check(f"id case (b) {tag}: A eps^-1/2 + M_0 + B sqrt(eps) + M_1 eps log, remainder O(eps)", sl > 0.9,
              f"|A| {np.linalg.norm(Ac):.4f}, |M_0| {np.linalg.norm(M0):.4f}, |B| {np.linalg.norm(Bc):.4f}; (mu-M_0)/(A eps^-1/2) at 1e-6 {lead_r:.6f}; remainder slope {sl:.3f}, at 1e-10 {res[-1]:.2e}")


def switch_roots(B, c):
    """x with B + c g(x) = 0, g(x) = x (1 + x^2)^(-3/2): the sign switches of the gate's training gradient."""
    from scipy.optimize import brentq
    g = lambda x: x / (1 + x * x) ** 1.5
    y = -B / c if c else np.inf
    xm = 1 / math.sqrt(2)
    if not abs(y) < g(xm):
        return []
    return [math.copysign(brentq(lambda x: g(x) - abs(y), lo, hi, xtol=1e-15, rtol=1e-15), y) for lo, hi in ((0, xm), (xm, 1e8))]


def xint(f, roots):
    p = sorted({-np.inf, -1.0, 0.0, 1.0, np.inf} | set(roots))
    return sum(integrate.quad(f, lo, hi, epsabs=0, epsrel=1e-12, limit=400)[0] for lo, hi in zip(p[:-1], p[1:]))


def gate(n):
    """Target 3: the gate derivative s(1-beta) held and in the coincident training gradient: order 1/2 and (9.2)'s coefficient."""
    g = lambda x: x / (1 + x * x) ** 1.5
    for psi in ("sign", "damped", "id"):
        th = heads(n, True)
        f = PSI[psi]
        V = th["C"]
        Z = th["C"] @ L1
        coef = np.zeros(KC)
        out = []
        for i in range(n):
            gm, be, u, B = 1 - th["b1"][i], th["b1"][i], th["U1"][i], th["bg"][i]
            c = gm * CD / be / u * xint(lambda x: g(x) * f(B + Z[i] * gm / math.sqrt(u) * g(x)), switch_roots(B, Z[i] * gm / math.sqrt(u)))
            coef += V[i] * c
        coef /= n
        for eps in EPSS:
            mu = np.zeros(KC)
            for i in range(n):
                gm, be, u, B = 1 - th["b1"][i], th["b1"][i], th["U1"][i], th["bg"][i]
                kinks = [math.sqrt(eps / u) * abs(x) for x in switch_roots(B, Z[i] * gm / math.sqrt(u))]
                full = lambda s: dens(s, be) * gm * s * kern(s, eps, u) * f(B + Z[i] * gm * s * kern(s, eps, u))
                p = [0.0] + pts(eps, u, be, kinks) + [be]
                val = sum(integrate.quad(lambda s: full(s) + full(-s), lo, hi, **OPT)[0] for lo, hi in zip(p[:-1], p[1:]))
                mu += V[i] * val
            out.append(mu / n)
        sl = slope(EPSS, [np.linalg.norm(m) for m in out])
        rat = np.dot(out[-1], coef) / (math.sqrt(EPSS[-1]) * np.dot(coef, coef))
        res_sl = slope(EPSS, [np.linalg.norm(m - math.sqrt(e) * coef) for e, m in zip(EPSS, out)])
        check(f"gate {psi} case (b): order 1/2 and coefficient (9.2)", abs(sl - 0.5) < 0.02 and abs(rat - 1) < 1e-3,
              f"slope {sl:.4f}; measured/predicted at 1e-10 {rat:.6f}; remainder slope {res_sl:.3f}")


def brute(n_heads, n_mc):
    """Monte Carlo over q, k, v (no conditioning) against the conditional integrator, at eps = 1e-4."""
    eps = 1e-4
    for psi, case in (("sign", "a"), ("sign", "b"), ("damped", "b"), ("id", "b")):
        th = heads(n_heads, True)
        V = th["C"] * th["dH"][:, None]
        keys = [(th["a"][i], th["bg"][i], th["U1"][i], th["b1"][i], th["UH"][i], th["bH"][i]) for i in range(n_heads)]
        if case == "b":
            keys = [(a, b, u1, b1, u1, b1) for a, b, u1, b1, _, _ in keys]
        per = np.array([V[i] * row(psi, case, eps, *keys[i]) for i in range(n_heads)])
        ref, se_ref = per.mean(0), per.std(0) / math.sqrt(n_heads)
        tot, tot2, m = np.zeros(KC), np.zeros(KC), 0
        f = PSI[psi]
        for _ in range(n_mc // 200_000):
            N = 200_000
            def s_draw():
                q = RNG.standard_normal((N, DK))
                k = RNG.standard_normal((N, DK))
                x = np.einsum("ij,ij->i", q, k) / np.linalg.norm(q, axis=1) / np.linalg.norm(k, axis=1)
                return special.expit(MU + TAU * RNG.standard_normal(N)) * x
            uf = lambda: np.sum((SIGV * RNG.standard_normal((N, DV))) ** 2, axis=1) / DV
            C = TAUC * RNG.standard_normal((N, KC))
            dH, d1 = RNG.uniform(-0.5, 1.5, N), RNG.uniform(-0.5, 1.5, N)
            s1, u1 = s_draw(), uf()
            sH, uH = (s_draw(), uf()) if case == "a" else (s1, u1)
            G = C @ LBG + (C @ L1) * d1 * kern(s1, eps, u1)
            x = C * (dH * kern(sH, eps, uH) * f(G))[:, None]
            tot += x.sum(0)
            tot2 += (x * x).sum(0)
            m += N
        mean = tot / m
        se = np.sqrt(tot2 / m - mean ** 2) / math.sqrt(m)
        z = np.abs(mean - ref) / np.sqrt(se ** 2 + se_ref ** 2)
        check(f"brute MC vs conditional integrator, {psi} case ({case}) bg, eps 1e-4", np.all(z < 4),
              f"MC {np.round(mean, 4)} vs integrator {np.round(ref, 4)}, |z| max {z.max():.2f}")


if __name__ == "__main__":
    parts = {"bounded": lambda: bounded(300), "identity": lambda: identity(300), "gate": lambda: gate(150),
             "brute": lambda: brute(20000, 8_000_000)}
    for k, f in parts.items():
        if len(sys.argv) < 2 or k in sys.argv[1:]:
            f()
    summary()

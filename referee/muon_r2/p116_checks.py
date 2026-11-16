"""P116 referee: (a) the sign-average identities behind (10)-(11) by exact enumeration; (b) one cubic / one quintic
iteration on the 1001x1001 separable counterexample (P91 referee), where the fivefold quintic is negative; (c) the
independent-entry spike law (12) and the equal-spectrum pair; (d) the quaternion constants (21)-(22); (e) the Hermite
filter multipliers (38)-(40) and (66); (f) tr T2 = 0 (36): raw energy flat to O(a^4)."""
import itertools
import math

import numpy as np

from p102_cubic import COEF, phi, q, qprime

A, B5, C5 = COEF


def p_step(x, eps=0.0):
    """One quintic iteration on G/(|G|+eps)."""
    x = x / (np.linalg.norm(x, axis=(-2, -1), keepdims=True) + eps)
    s = x @ np.swapaxes(x, -1, -2)
    return A * x + (B5 * s + C5 * s @ s) @ x


def cubic_step(x, eps=0.0):
    x = x / (np.linalg.norm(x, axis=(-2, -1), keepdims=True) + eps)
    return 1.5 * x - 0.5 * (x @ np.swapaxes(x, -1, -2)) @ x


def sign_average_check(rng):
    g = np.abs(rng.standard_normal((3, 3)))
    x, r, c, Bm = g[0, 0], g[0, 1:], g[1:, 0], g[1:, 1:]
    Am = x * x + r @ r + c @ c
    tot3 = tot5 = 0.0
    for signs in itertools.product((-1, 1), repeat=9):
        s = g * np.array(signs).reshape(3, 3)
        gg = s @ s.T
        tot3 += s[0, 0] * (gg @ s)[0, 0]
        tot5 += s[0, 0] * (gg @ gg @ s)[0, 0]
    tot3 /= 512
    tot5 /= 512
    pred5 = x * x * (Am ** 2 - (r @ r) * (c @ c) + ((Bm ** 2) * (r[None, :] ** 2 + c[:, None] ** 2)).sum())
    return tot3, x * x * Am, tot5, pred5, x * x


def separable_corner(step_00, d, kap, samples, rng):
    """j_00 = E d Psi_00 / d G_00 by a central difference with common noise on P91's separable law."""
    a = np.r_[kap, np.full(d, 1 / d)]
    c = np.r_[1.0, np.full(d, 1 / (kap * d))]
    sd = np.sqrt(np.outer(a, c))
    vals = []
    for _ in range(samples):
        g = rng.standard_normal((d + 1, d + 1)) * sd
        h = 1e-5 * math.sqrt(kap)
        gp, gm = g.copy(), g.copy()
        gp[0, 0] += h
        gm[0, 0] -= h
        vals.append((step_00(gp) - step_00(gm)) / (2 * h))
    v = np.array(vals)
    return v.mean(), v.std(ddof=1) / math.sqrt(len(v)), kap + 2 + 1 / kap


def corner_entry(g, coef):
    """Psi(G)_00 for Psi = sum_k coef_k (GG^T)^k G / |G|^(2k+1), k = 0, 1, 2, in O(d^2)."""
    R = np.linalg.norm(g)
    col = g[:, 0]
    row_gg = g @ g[0]                      # row 0 of G G^T
    t1 = row_gg @ col                      # (G G^T G)_00
    w = g.T @ row_gg                       # G^T (G G^T)_{0,:}
    t2 = w @ (g.T @ col)                   # (G G^T G G^T G)_00
    terms = (g[0, 0] / R, t1 / R ** 3, t2 / R ** 5)
    return sum(k * t for k, t in zip(coef, terms))


def entry_j(mapping, sd, samples, rng, chunk=2000):
    """All entries' j_ij = E d Psi_ij / d G_ij (independent-entry law, J diagonal) by central differences."""
    m, n = sd.shape
    acc = np.zeros((m, n))
    acc2 = np.zeros((m, n))
    done = 0
    while done < samples:
        k = min(chunk, samples - done)
        g = rng.standard_normal((k, m, n)) * sd
        for i in range(m):
            for j in range(n):
                h = 1e-6 * sd[i, j]
                e = np.zeros((m, n))
                e[i, j] = h
                v = (mapping(g + e)[:, i, j] - mapping(g - e)[:, i, j]) / (2 * h)
                acc[i, j] += v.sum()
                acc2[i, j] += (v * v).sum()
        done += k
    mean = acc / done
    return mean, np.sqrt(np.maximum(acc2 / done - mean ** 2, 0) / done)


def stein_J(cov, shape, samples, rng, chunk=200000):
    """sym J = sym E[Phi(G) (Sigma^-1 G)^T] for a general Gaussian law on a small matrix."""
    d = cov.shape[0]
    Lc = np.linalg.cholesky(cov)
    inv = np.linalg.inv(cov)
    J = np.zeros((d, d))
    done = 0
    while done < samples:
        k = min(chunk, samples - done)
        g = rng.standard_normal((k, d)) @ Lc.T
        f = phi(g.reshape(k, *shape)).reshape(k, d)
        J += f.T @ (g @ inv)
        done += k
    J /= done
    return (J + J.T) / 2


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    for _ in range(3):
        t3, p3, t5, p5, x2 = sign_average_check(rng)
        print(f"(a) sign averages: cubic {t3:.10f} vs x^2 A {p3:.10f}; quintic {t5:.10f} vs formula {p5:.10f}; "
              f"quintic >= (3/4) x^2 A^2: {t5 >= 0.75 * p3 * p3 / x2}")
    d, kap = 1000, 0.0376
    for name, coef, bound in (("cubic (3/2, -1/2)", (1.5, -0.5, 0.0), 1.0),
                              ("one quintic step", (A, B5, C5), 309 / 1600)):
        jm, se, S = separable_corner(lambda g: corner_entry(g, coef), d, kap, 3000, rng)
        lb = bound / math.sqrt(S + 2 * kap)
        print(f"(b) separable 1001x1001 kappa=0.0376, {name}: j_00 = {jm:+.4f} +- {se:.4f}; P116 bound {lb:.4f}; "
              f"holds: {jm - 3 * se > lb}")
    print("(b) fivefold quintic on the same law: j_00 = -0.112 +- 0.019 (P91 referee; not rerun)")
    for shape in ((2, 2), (4, 4), (8, 8)):
        for ratio in (10.0, 1e3, 1e6):
            delta = 1.0
            sd = np.full(shape, math.sqrt(delta))
            sd[0, 0] = math.sqrt(delta + ratio * delta)
            jm, se = entry_j(phi, sd, 40000 if shape[0] < 8 else 8000, rng)
            dd = shape[0] * shape[1]
            lb = (1 / (1 + ratio)) ** 1.5 * (17 / 25) / math.sqrt(delta * (dd + 2))
            i = np.unravel_index(np.argmin(jm), jm.shape)
            print(f"(c) spike {shape} tau^2/delta={ratio:g}: min j = {jm[i]:+.4e} +- {se[i]:.1e} at {i}; j_11 = {jm[0, 0]:+.4e};"
                  f" bound (12) {lb:.3e}; holds: {jm.min() + 3 * se[np.unravel_index(np.argmin(jm), jm.shape)] >= lb}")
    delta = 1 / 999
    vI = np.eye(2).reshape(-1)
    bad = 0.5 * np.outer(vI, vI) + delta * np.eye(4)
    e11 = np.zeros(4)
    e11[0] = 1
    good = np.outer(e11, e11) + delta * np.eye(4)
    for name, cov in (("Sigma_bad", bad), ("Sigma_good", good)):
        Js = [np.linalg.eigvalsh(stein_J(cov, (2, 2), 2_000_000, rng)) for _ in range(4)]
        ev = np.mean(Js, 0)
        se = np.std(Js, 0, ddof=1) / 2
        print(f"(c) {name}: cov eigenvalues {np.round(np.linalg.eigvalsh(cov), 6)}; sym J eigenvalues {np.round(ev, 4)} +- {np.round(se, 4)}")
    t = np.array(0.5)
    h = 1e-4
    q2 = (q(t + h) - 2 * q(t) + q(t - h)) / h ** 2
    q0, d0 = float(q(t)), float(qprime(t))
    cchi = math.sqrt(math.pi) / (2 * math.sqrt(2))
    print(f"(d) q(1/2)={q0:.6f} q'(1/2)={d0:.6f} q''(1/2)={q2:.3f}; J_S = {cchi * 1.5 * q0:.4f}, J_Sperp = "
          f"{cchi * (0.75 * d0 + q0 / 2):.4f}; j_perp'(0) = {-0.5 * (d0 + 0.375 * q2):.3f} (< -38 claimed)")
    for beta in (0.95, 0.5):
        w = np.r_[1 + beta, beta ** np.arange(2, 4000)]
        v = (w ** 2).sum()
        r = np.array([(w[:-l] * w[l:]).sum() / v for l in range(1, 2000)])
        r1 = ((1 + beta) * beta ** 2 + beta ** 5 / (1 - beta ** 2)) / v
        Aq = {qq: 1 + 2 * (r ** qq).sum() for qq in (1, 3, 5)}
        Aq_closed = {qq: 1 + 2 * r1 ** qq / (1 - beta ** qq) for qq in (1, 3, 5)}
        print(f"(e) beta={beta}: r1 {r1:.6f} vs direct {r[0]:.6f}; geometric lags: {np.allclose(r[1:20] / r[:19], beta)}; "
              f"A_q direct {[round(x, 5) for x in Aq.values()]} closed {[round(x, 5) for x in Aq_closed.values()]}; "
              f"rho^2 {w.sum() ** 2 / v:.5f}")
    g = rng.standard_normal((400000, 8, 8))
    u = np.eye(8)[0][:, None] * np.eye(8)[0][None, :]
    base = (phi(g) ** 2).sum((-2, -1))
    for a in (0.5, 1.0, 2.0):
        raw = ((phi(g + a * u) ** 2).sum((-2, -1)) + (phi(g - a * u) ** 2).sum((-2, -1))) / 2 - base
        mean = (phi(g + a * u) - phi(g - a * u)).mean(0) / 2
        print(f"(f) rank-one a={a}: E|Phi(G+au)|^2 - E|Phi(G)|^2 = {raw.mean():+.5f} +- {raw.std() / math.sqrt(len(raw)):.5f}"
              f" (S = {base.mean():.4f}); |E Phi|^2 = {(mean ** 2).sum():.5f}")
    j = ((phi(g) * g).sum((-2, -1))).mean() / 64
    S = base.mean()
    print(f"8x8 isotropic unit noise: j = {j:.5f}, S = E|Phi|^2 = {S:.5f}, d nu = d j^2 / S = {64 * j * j / S:.5f}")

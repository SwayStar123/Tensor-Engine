"""Checks 8-9: eq (104) normalised two-position derivative correlation (MC), and eq (105) two-threshold transform."""
import numpy as np
from scipy.integrate import cumulative_simpson
from routing_common import *
from routing_laplace import Lap

# ---------------- (104) ----------------
c = 1.4
M = 3_000_000
CASES = [(8, 2, 1.0, "softplus"), (16, 4, 0.5, "sigmoid"), (6, 3, 1.0, "sqrtsp"), (6, 6, 1.0, "softplus")]
SETTINGS = [(0.5, 0.0), (0.5, 0.3), (0.5, 1.0), (-0.5, 0.6), (0.9, 0.6)]
for ci, (N, k, sig, hn) in enumerate(CASES):
    h, d = H[hn]
    print(f"\n=== (104) N={N} k={k} sigma={sig} h={hn}, d=h' (chain through z) ===")
    for si, (rho, eta) in enumerate(SETTINGS):
        rng = np.random.default_rng(7000 + 10 * ci + si)
        L_, R_, Rc, Rd = [], [], [], []
        for m in chunks(M, N, rng):
            z = sig * rng.standard_normal((m, N))
            z2 = rho * z + np.sqrt(1 - rho ** 2) * sig * rng.standard_normal((m, N))
            Y = rng.standard_normal((m, N))
            Y2 = eta * Y + np.sqrt(1 - eta ** 2) * rng.standard_normal((m, N))
            I, I2 = topk_mask(z, k), topk_mask(z2, k)
            s, s2 = h(z) * I, h(z2) * I2
            A1, A1b = s.sum(1), s2.sum(1)
            w, w2 = s / A1[:, None], s2 / A1b[:, None]
            Q12 = (w * w2).sum(1)
            d0, d2 = d(z[:, 0]) * I[:, 0], d(z2[:, 0]) * I2[:, 0]
            f = c * d0 / A1 * (Y[:, 0] - (w * Y).sum(1))
            f2 = c * d2 / A1b * (Y2[:, 0] - (w2 * Y2).sum(1))
            L_.append(f * f2)
            pre = c ** 2 * eta * d0 * d2 / (A1 * A1b)
            R_.append(pre * (1 - w[:, 0] - w2[:, 0] + Q12))
            Rc.append(pre * (1 - w[:, 0] - w2[:, 0]))
            Rd.append(pre * (1 - w[:, 0] - w2[:, 0] - Q12))
        ml, sl = stat(np.concatenate(L_))
        mr, sr = stat(np.concatenate(R_))
        mc_, _ = stat(np.concatenate(Rc))
        md_, _ = stat(np.concatenate(Rd))
        ctrl = [("Q12 term omitted", mc_), ("sign of Q12 flipped", md_)] if eta > 0 else None
        if eta == 0:
            print("     (eta=0: formula is identically 0; LHS must average to 0)")
        report(f"(104) rho={rho:+.1f} eta={eta}: E[dv y dv' y'] = c^2 eta E[I I' d d'/(A A') (1-w-w'+Q12)]", mr, ml, np.hypot(sl, sr) if eta > 0 else sl, ctrl, abs_tol=1e-12)
    # also: E[dY y dY' y'] = c^2 E[w w'] is algebraic (dy/dY_e = c w_e), recorded only.

# ---------------- (105) ----------------
def phi2(T, U, rho, sig):
    return np.exp(-(T ** 2 - 2 * rho * T * U + U ** 2) / (2 * sig ** 2 * (1 - rho ** 2))) / (2 * np.pi * sig ** 2 * np.sqrt(1 - rho ** 2))


def poly_mul(Pa, Pb, k):
    out = np.zeros_like(Pa)
    for i in range(k):
        for j in range(k):
            for i1 in range(i + 1):
                for j1 in range(j + 1):
                    out[i, j] += Pa[i1, j1] * Pb[i - i1, j - j1]
    return out


def poly_pow(Pc, n, k):
    res = np.zeros_like(Pc)
    res[0, 0] = 1.0
    for _ in range(n):
        res = poly_mul(res, Pc, k)
    return res


def transform105(N, k, sig, hn, rho, u0, v0, n=401, controls=False):
    h = H[hn][0]
    z = np.linspace(-8 * sig, 8 * sig, n)
    dz = z[1] - z[0]
    E1, E2 = np.exp(-u0 * h(z)), np.exp(-v0 * h(z))
    T, U = np.meshgrid(z, z, indexing="ij")
    P = phi2(T, U, rho, sig)

    def G(F):
        return cumulative_simpson(cumulative_simpson(F, dx=dz, axis=0, initial=0), dx=dz, axis=1, initial=0)

    e1 = {0: np.ones(n), 1: E1}
    e2 = {0: np.ones(n), 1: E2}
    cab = {}
    for a in (0, 1):
        for b in (0, 1):
            Gab = G(P * e1[a][:, None] * e2[b][None, :])
            tot, row, col = Gab[-1, -1], Gab[:, -1][:, None], Gab[-1, :][None, :]
            if (a, b) == (1, 1):
                cab[a, b] = tot - row - col + Gab
            elif (a, b) == (1, 0):
                cab[a, b] = col - Gab
            elif (a, b) == (0, 1):
                cab[a, b] = row - Gab
            else:
                cab[a, b] = Gab
    Cp = np.zeros((k, k, n, n))
    for (a, b), arr in cab.items():
        if a < k and b < k:
            Cp[a, b] = arr
    # A_b(t,u), B_a(t,u)
    def cum(F, axis):
        return cumulative_simpson(F, dx=dz, axis=axis, initial=0)

    phit = P  # phi(t_i, v_j): row t, column v
    cs0 = cum(phit, 1)  # int_{v<=u_j} phi(t_i, v)
    A0 = E1[:, None] * cs0
    Fv = phit * E2[None, :]
    cs1 = cum(Fv, 1)
    A1 = E1[:, None] * (cs1[:, -1:] - cs1)
    cb0 = cum(P, 0)  # int_{v<=t_i} phi(v, u_j)
    B0 = E2[None, :] * cb0
    Fb = P * E1[:, None]
    cb1 = cum(Fb, 0)
    B1 = E2[None, :] * (cb1[-1:, :] - cb1)
    Aab = {0: A0, 1: A1}
    Bab = {0: B0, 1: B1}
    CN1 = poly_pow(Cp, N - 1, k)
    CN2 = poly_pow(Cp, N - 2, k)
    W11 = E1[:, None] * E2[None, :]
    t1 = N * np.trapezoid(np.trapezoid(P * W11 * CN1[k - 1, k - 1], dx=dz, axis=1), dx=dz)
    t2 = 0.0
    t2_noshift = 0.0
    for a in (0, 1):
        for b in (0, 1):
            if k - 1 - a >= 0 and k - 1 - b >= 0:
                t2 += N * (N - 1) * np.trapezoid(np.trapezoid(Aab[b] * Bab[a] * CN2[k - 1 - a, k - 1 - b], dx=dz, axis=1), dx=dz)
            t2_noshift += N * (N - 1) * np.trapezoid(np.trapezoid(Aab[b] * Bab[a] * CN2[k - 1, k - 1], dx=dz, axis=1), dx=dz)
    return t1, t2, t2_noshift


u0, v0 = 1.0, 0.7
print("\n=== (105) transform with W_ab = exp(-u0 a h(z) - v0 b h(z')): E prod_e W = E exp(-u0 A1 - v0 A1') ===")
# rho = 0 exact factorisation: E = L(u0) L(v0) from (97)
for (N, k, sig, hn) in [(4, 2, 1.0, "softplus"), (5, 3, 1.0, "sigmoid")]:
    t1, t2, _ = transform105(N, k, sig, hn, 0.0, u0, v0)
    Lp = Lap(hn, sig, N, k)
    ex = Lp.L(u0)[0] * Lp.L(v0)[0]
    check(f"(105) at rho=0 equals L(u0,0) L(v0,0) from (97) (N={N},k={k},{hn})", abs(t1 + t2 - ex) < 2e-6 * ex, f"(105)={t1+t2:.8g} (term1={t1:.6g}, term2={t2:.6g}) vs (97) product={ex:.8g}")
for (N, k, sig, hn, rho) in [(4, 2, 1.0, "softplus", 0.5), (4, 2, 1.0, "softplus", -0.5), (4, 2, 0.5, "sigmoid", 0.9), (5, 3, 1.0, "sqrtsp", 0.5), (6, 2, 1.0, "softplus", 0.5)]:
    h = H[hn][0]
    rng = np.random.default_rng(int(N * 100 + k * 10 + (rho + 1) * 7))
    acc = []
    for m in chunks(3_000_000, N, rng):
        z = sig * rng.standard_normal((m, N))
        z2 = rho * z + np.sqrt(1 - rho ** 2) * sig * rng.standard_normal((m, N))
        A1 = (h(z) * topk_mask(z, k)).sum(1)
        A1b = (h(z2) * topk_mask(z2, k)).sum(1)
        acc.append(np.exp(-u0 * A1 - v0 * A1b))
    mm, se = stat(np.concatenate(acc))
    t1, t2, t2ns = transform105(N, k, sig, hn, rho, u0, v0)
    report(f"(105) N={N} k={k} sigma={sig} {hn} rho={rho:+.1f}", t1 + t2, mm, se, [("term 1 only (same-label)", t1), ("term 2 only (different-label)", t2), ("term 2 without index shifts k-1-a,k-1-b", t1 + t2ns)])
finish()

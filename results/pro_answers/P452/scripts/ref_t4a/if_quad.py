"""Referee: independent influence function for T4a §6's model (frozen Gaussian features x1, x2 with corr 1/2, hidden W,
frozen readout v, tanh, B = 2, one entrywise step Q(g) = g/(|g| + eps), statistic f1 = <v, tanh(W1 x1)>/n).
Deterministic quadrature (Gauss-Hermite in e1, e2, z; half-line Gauss-Legendre in v) instead of the author's Monte Carlo,
and a Gateaux check of the recursion: d/dt f1((1-t)P + t delta_w') at t = 0 versus IF(w') from H - f1 + J.IF_th + k1.
Also writes theory covariances Cov(IF, g(x)) for test functions g, with and without the two-point term k1.
eps = 0 (sign): k1's inner integral is discontinuous in (e1, e2), so that case uses many nodes and is less accurate."""
import numpy as np

C12, Y, ETA = 0.5, np.array([1.0, -0.5]), 1.0
CM = np.array([[1.0, C12], [C12, 1.0]])
LC = np.linalg.cholesky(CM)
TH0 = np.array([1.0, C12, 1.0, 0.0, 0.0])


def gh(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


def half_v(n):
    x, w = np.polynomial.legendre.leggauss(n)
    x = 4.5 * (x + 1)
    w = 4.5 * w * np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    return np.concatenate([-x[::-1], x]), np.concatenate([w[::-1], w])


UQ, UW = np.polynomial.legendre.leggauss(300)
UQ, UW = 5.0 * (UQ + 1), 5.0 * UW * np.exp(-(5.0 * (UQ + 1)) ** 2 / 2) * 2 / np.sqrt(2 * np.pi)


def ezq(tau, eps):
    """E[z Q(z)], z ~ N(0, tau^2)."""
    if eps == 0:
        return tau * np.sqrt(2 / np.pi)
    t = tau[..., None]
    return ((t * UQ) ** 2 / (t * UQ + eps) * UW).sum(-1)


def Qf(g, eps):
    return np.sign(g) if eps == 0 else g / (np.abs(g) + eps)


def sech2(h):
    return 1 - np.tanh(h) ** 2


def rows(e1, e2, v, th):
    q11, q12, q22, f01, f02 = th
    h1 = np.sqrt(q11) * e1
    h2 = q12 / np.sqrt(q11) * e1 + np.sqrt(q22 - q12 ** 2 / q11) * e2
    chi = np.array([f01, f02]) - Y
    return h1, h2, np.stack([chi[0] * v * sech2(h1), chi[1] * v * sech2(h2)], -1)


def Psi(rho, eps, C=CM):
    crho = rho @ C
    tau = np.sqrt(np.maximum((crho * rho).sum(-1), 1e-300))
    return crho[..., 0] * ezq(tau, eps) / tau ** 2


# inner grid over omega = (e1, e2, v)
E1, W1 = gh(40)
V, WV = half_v(48)
e1, e2, v = [a.ravel() for a in np.meshgrid(E1, E1, V, indexing="ij")]
wt = (W1[:, None, None] * W1[None, :, None] * WV[None, None, :]).ravel()


def F(th, eps):
    h1, _, rho = rows(e1, e2, v, th)
    return wt @ (v * np.tanh(h1 - ETA * Psi(rho, eps)))


def J(eps, d=1e-4):
    out = np.zeros(5)
    for l in range(5):
        dd = np.zeros(5)
        dd[l] = d
        out[l] = (F(TH0 + dd, eps) - F(TH0 - dd, eps)) / (2 * d)
    return out


def k1(xp, eps):
    """two-point Outer term at column feature xp (shape (2,))."""
    h1, _, rho = rows(e1, e2, v, TH0)
    ps = Psi(rho, eps)
    a = -ETA * v * sech2(h1 - ETA * ps)
    return wt @ (a * (Qf(rho @ xp, eps) * xp[0] - ps))


def IF_point(w, eps, Jv, f1):
    x1, x2, vp, a1, a2 = w
    h1, h2, rho = rows(np.array([a1]), np.array([a2]), np.array([vp]), TH0)
    H = vp * np.tanh(h1[0] - ETA * Psi(rho, eps)[0])
    ifth = np.array([x1 ** 2 - 1, x1 * x2 - C12, x2 ** 2 - 1, vp * np.tanh(h1[0]), vp * np.tanh(h2[0])])
    return H - f1 + Jv @ ifth + k1(np.array([x1, x2]), eps)


def gateaux(w, eps, t=1e-4):
    x1, x2, vp, a1, a2 = w
    xp = np.array([x1, x2])

    def val(t):
        q = (1 - t) * TH0[:3] + t * np.array([x1 ** 2, x1 * x2, x2 ** 2])
        th = np.concatenate([q, [0.0, 0.0]])
        f0 = np.empty(2)
        for u in range(2):
            hP = rows(e1, e2, v, th)[u]
            hp = rows(np.array([a1]), np.array([a2]), np.array([vp]), th)[u][0]
            f0[u] = (1 - t) * (wt @ (v * np.tanh(hP))) + t * vp * np.tanh(hp)
        th = np.concatenate([q, f0])
        h1, _, rho = rows(e1, e2, v, th)
        Yp = (1 - t) * Psi(rho, eps) + t * Qf(rho @ xp, eps) * x1
        h1p, _, rhop = rows(np.array([a1]), np.array([a2]), np.array([vp]), th)
        Ypp = (1 - t) * Psi(rhop, eps)[0] + t * Qf(rhop[0] @ xp, eps) * x1
        return (1 - t) * (wt @ (v * np.tanh(h1 - ETA * Yp))) + t * vp * np.tanh(h1p[0] - ETA * Ypp)

    return (val(t) - val(-t)) / (2 * t)


def theory_cov(eps, gfuns, nz=24):
    """Var IF and Cov(IF, g(x)) by quadrature: outer omega' = (z, v', a1, a2), x' = L z."""
    Z, WZ = gh(nz)
    f1 = F(TH0, eps)
    Jv = J(eps)
    # E[A | x'] where A = H - f1 + J.IF_th; H and the f0 parts do not depend on x'; split by independence
    h1, h2, rho = rows(e1, e2, v, TH0)
    H = v * np.tanh(h1 - ETA * Psi(rho, eps))
    VA_free = wt @ ((H - f1 + Jv[3] * v * np.tanh(h1) + Jv[4] * v * np.tanh(h2)) ** 2)  # mean 0 part, indep of x'
    zz1, zz2 = [a.ravel() for a in np.meshgrid(Z, Z, indexing="ij")]
    wz = (WZ[:, None] * WZ[None, :]).ravel()
    X = np.stack([zz1, zz2], 1) @ LC.T
    Ax = Jv[0] * (X[:, 0] ** 2 - 1) + Jv[1] * (X[:, 0] * X[:, 1] - C12) + Jv[2] * (X[:, 1] ** 2 - 1)
    K = np.array([k1(xp, eps) for xp in X])
    var = VA_free + wz @ ((Ax + K) ** 2)
    var_nok = VA_free + wz @ (Ax ** 2)
    covs = []
    for g in gfuns:
        gx = g(X)
        gc = gx - wz @ gx
        covs.append((wz @ ((Ax + K) * gc), wz @ (Ax * gc)))
    return f1, Jv, var, var_nok, wz @ K, covs


GFUNS = {"x1^2": lambda X: X[:, 0] ** 2, "|x1|": lambda X: np.abs(X[:, 0]),
         "x1^2 x2^2": lambda X: X[:, 0] ** 2 * X[:, 1] ** 2, "sign(x1) x2": lambda X: np.sign(X[:, 0]) * X[:, 1]}

if __name__ == "__main__":
    rng = np.random.default_rng(31337)
    for eps in [0.5, 0.0]:
        f1, Jv, var, var_nok, mk, covs = theory_cov(eps, list(GFUNS.values()))
        print(f"eps={eps}: f1_lim={f1:.5f} J={np.round(Jv, 4)} Var IF={var:.4f} (no k1 {var_nok:.4f}) E k1={mk:+.5f}")
        for name, (c, c0) in zip(GFUNS, covs):
            print(f"   Cov(IF, {name}) = {c:+.4f}   (no k1 {c0:+.4f})")
        for _ in range(4):
            z = rng.standard_normal(2)
            w = np.concatenate([LC @ z, rng.standard_normal(3)])
            print(f"   Gateaux at w'={np.round(w, 2)}: d/dt f1 = {gateaux(w, eps):+.5f}, recursion IF = "
                  f"{IF_point(w, eps, Jv, f1):+.5f}")

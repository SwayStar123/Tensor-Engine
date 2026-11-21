"""T=1, B=1, probe = train sample. Finite-n simulation vs particle evaluation of the infinite-width limit."""
import sys
import numpy as np

relu = lambda x: np.maximum(x, 0)


def finite(n, L, c, s1, s2, e1, e2, q0, seed):
    g = np.random.default_rng(seed)
    f32 = np.float32
    h1 = (np.sqrt(q0) * g.standard_normal(n)).astype(f32)
    r = g.standard_normal(n).astype(f32)
    W1 = [(s1 / np.sqrt(n) * g.standard_normal((n, n), dtype=f32)) for _ in range(L)]
    W2 = [(s2 / np.sqrt(n) * g.standard_normal((n, n), dtype=f32)) for _ in range(L)]
    rms = lambda x: np.sqrt(np.mean(x.astype(np.float64) ** 2))
    # init forward
    h, v0, z0, s0 = [h1], [], [], []
    for l in range(L):
        s0.append(rms(h[l]))
        v0.append(h[l] / s0[l])
        z0.append(W1[l] @ v0[l])
        h.append(h[l] + c * (W2[l] @ relu(z0[l])))
    sT = rms(h[L])
    vT = h[L] / sT
    d = [None] * (L + 1)
    d[L] = (r - vT * np.mean(vT * r)) / sT
    b = [None] * L
    for l in reversed(range(L)):
        b[l] = (z0[l] > 0) * (W2[l].T @ d[l + 1])
        beta = W1[l].T @ b[l]
        d[l] = d[l + 1] + c * (beta - v0[l] * np.mean(v0[l] * beta)) / s0[l]
    # time-1 forward (sign step, s = +1)
    H = h1
    out = dict(mu=[], nu=[], kap=[], nuxi=[])
    U, XI = [], []
    for l in range(L):
        v1 = H / rms(H)
        zt = W1[l] @ v1
        out["mu"].append(np.mean(zt * b[l]) / np.mean(b[l] ** 2))
        z1 = zt - e1 * np.sign(b[l]) * np.mean(np.sign(v0[l]) * v1)
        p1 = relu(z1)
        w = W2[l] @ p1
        xi = W2[l] @ relu(zt)
        dd = d[l + 1]
        out["nu"].append(np.mean(w * dd) / np.mean(dd ** 2))
        out["nuxi"].append(np.mean(xi * dd) / np.mean(dd ** 2))
        kap = np.mean((z0[l] > 0) * p1)
        out["kap"].append(kap)
        gl = w - e2 * kap * np.sign(dd)
        U.append(gl)
        XI.append(xi)
        H = H + c * gl
    U = np.array(U, dtype=np.float64)
    XI = np.array(XI, dtype=np.float64)
    A = U - XI
    out["G"] = U @ U.T / n
    out["Gxx"] = XI @ XI.T / n
    out["Gxa"] = XI @ A.T / n
    out["Gaa"] = A @ A.T / n
    return out


def particles(M, L, c, s1, s2, e1, e2, q0, seed):
    g = np.random.default_rng(seed)
    N = lambda: g.standard_normal(M)
    E = np.mean
    r, H1 = N(), np.sqrt(q0) * N()
    zeta = [s1 * N() for _ in range(L)]
    g0, H0 = [], [H1]
    for l in range(L):
        g0.append(s2 * np.sqrt(E(relu(zeta[l]) ** 2)) * N())
        H0.append(H0[l] + c * g0[l])
    s0 = [np.sqrt(E(x ** 2)) for x in H0]
    d = [None] * (L + 1)
    d[L] = r / s0[L]
    uh, bh, b = [None] * L, [None] * L, [None] * L
    for l in reversed(range(L)):
        uh[l] = s2 * np.sqrt(E(d[l + 1] ** 2)) * N()
        b[l] = (zeta[l] > 0) * uh[l]
        bh[l] = s1 * np.sqrt(E(b[l] ** 2)) * N()
        d[l] = d[l + 1] + c * bh[l] / s0[l]
    H = H1
    out = dict(mu=[], nu=[], kap=[], nuxi=[], hat=[], hatxi=[])
    D, DX = [], []
    for l in range(L):
        S = np.sqrt(E(H ** 2))
        V1, V0 = H / S, H0[l] / s0[l]
        om = E(V0 * V1)
        zh = om * zeta[l] + np.sqrt(max(1 - om ** 2, 0)) * s1 * N()
        mu = E(bh[l] * V1) / E(b[l] ** 2)
        zt = zh + mu * b[l]
        z1 = zt - e1 * E(np.sign(V0) * V1) * np.sign(b[l])
        p0, p1 = relu(zeta[l]), relu(z1)
        p = E(d[l + 1] ** 2)
        nu, nuxi, kap = E(uh[l] * p1) / p, E(uh[l] * relu(zt)) / p, E((zeta[l] > 0) * p1)
        a = E(p0 * p1) / E(p0 ** 2)
        g1 = a * g0[l] + s2 * np.sqrt(max(E(p1 ** 2) - a ** 2 * E(p0 ** 2), 0)) * N()
        drift = nu * d[l + 1] - e2 * kap * np.sign(d[l + 1])
        D.append(drift)
        DX.append(nuxi * d[l + 1])
        out["mu"].append(mu)
        out["nu"].append(nu)
        out["nuxi"].append(nuxi)
        out["kap"].append(kap)
        out["hat"].append(s2 ** 2 * E(p1 ** 2))
        out["hatxi"].append(s2 ** 2 * E(relu(zt) ** 2))
        H = H + c * (g1 + drift)
    D, DX = np.array(D), np.array(DX)
    DA = D - DX
    out["G"] = D @ D.T / M + np.diag(out["hat"])
    out["Gxx"] = DX @ DX.T / M + np.diag(out["hatxi"])
    out["Gxa"] = DX @ DA.T / M
    out["Gaa"] = DA @ DA.T / M
    return out


def rho(G):
    L = len(G)
    return (G.sum() - np.trace(G)) / ((L - 1) * np.trace(G))


def off(G):
    return (G.sum() - np.trace(G))


if __name__ == "__main__":
    n = int(sys.argv[1])
    L, s1, s2, e1, e2, q0 = 6, 1.2, 1.3, 0.5, 0.7, 1.0
    c = 1.0 / np.sqrt(L)
    P = particles(1_000_000, L, c, s1, s2, e1, e2, q0, 0)
    F = [finite(n, L, c, s1, s2, e1, e2, q0, sd) for sd in (1, 2, 3)]
    np.set_printoptions(precision=4, suppress=True, linewidth=150)
    for k in ("mu", "nuxi", "nu", "kap"):
        print(k, "limit ", np.array(P[k]))
        print(k, "finite", np.mean([f[k] for f in F], 0), "+-", np.std([f[k] for f in F], 0))
    for k in ("G", "Gxx", "Gxa", "Gaa"):
        fo = [off(f[k] + (f[k].T if k == "Gxa" else 0) * 0) for f in F]
        print(k, "offdiag sum: limit", off(P[k]), "finite", np.mean(fo), "+-", np.std(fo), " trace: limit", np.trace(P[k]), "finite",
              np.mean([np.trace(f[k]) for f in F]))
    print("rho_1: limit", rho(P["G"]), "finite", [rho(f["G"]) for f in F])
    print("G limit\n", P["G"])
    print("G finite mean\n", np.mean([f["G"] for f in F], 0))

"""Sanity checks for EXCHANGE.md: true network vs ideal program (same weights), counting lemma, eps-smoothed coupling."""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np

relu = lambda x: np.maximum(x, 0)
rms = lambda x: float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))
L, C, S1, S2, E1, E2, Q0, R = 4, 0.5, 1.2, 1.3, 0.5, 0.7, 1.0, 1.0


def constants(M=2_000_000, seed=0):
    """Ideal constants (S_l, theta_l, kappa_l) and the limit Gram by sampling the recursion LIMIT.md 2.1."""
    g = np.random.default_rng(seed)
    N = lambda: g.standard_normal(M)
    E = np.mean
    gam2 = S1 ** 2 * S2 ** 2 / 2
    q = [Q0 + l * C ** 2 * gam2 for l in range(L + 1)]
    s0 = [np.sqrt(x) for x in q]
    r, H1 = np.sqrt(R) * N(), np.sqrt(Q0) * N()
    zeta = [S1 * N() for _ in range(L)]
    g0, H0 = [], [H1]
    for l in range(L):
        g0.append(np.sqrt(gam2) * N())
        H0.append(H0[l] + C * g0[l])
    d = [None] * (L + 1)
    d[L] = r / s0[L]
    uh, bh, b = [None] * L, [None] * L, [None] * L
    for l in reversed(range(L)):
        uh[l] = S2 * np.sqrt(R / q[l + 1]) * N()
        b[l] = (zeta[l] > 0) * uh[l]
        bh[l] = S1 * S2 * np.sqrt(R / q[l + 1] / 2) * N()
        d[l] = d[l + 1] + C * bh[l] / s0[l]
    H = H1
    Sl, th, ka, D, hat = [], [], [], [], []
    for l in range(L):
        S = np.sqrt(E(H ** 2))
        V1, V0 = H / S, H0[l] / s0[l]
        om = E(V0 * V1)
        zh = om * zeta[l] + np.sqrt(max(1 - om ** 2, 0)) * S1 * N()
        mu = E(bh[l] * V1) / E(b[l] ** 2)
        theta = E(np.sign(V0) * V1)
        z1 = zh + mu * b[l] - E1 * theta * np.sign(b[l])
        p0, p1 = relu(zeta[l]), relu(z1)
        nu, kap = E(uh[l] * p1) / E(d[l + 1] ** 2), E((zeta[l] > 0) * p1)
        a = E(p0 * p1) / E(p0 ** 2)
        g1 = a * g0[l] + S2 * np.sqrt(max(E(p1 ** 2) - a ** 2 * E(p0 ** 2), 0)) * N()
        drift = nu * d[l + 1] - E2 * kap * np.sign(d[l + 1])
        Sl.append(S), th.append(theta), ka.append(kap), D.append(drift), hat.append(S2 ** 2 * E(p1 ** 2))
        H = H + C * (g1 + drift)
    D = np.array(D)
    G = D @ D.T / M + np.diag(hat)
    rho = (G.sum() - np.trace(G)) / ((L - 1) * np.trace(G))
    return dict(s0=s0, q=q, S=Sl, th=th, ka=ka, rho=rho)


def run(n, seed, mode, K=None, eps=0.0):
    """mode 'true': the network (exact sign, own scalars); 'ideal': exact sign, constants K; 'smooth': sgn_eps, own scalars."""
    g = np.random.default_rng(seed)
    f32 = np.float32
    h1 = (np.sqrt(Q0) * g.standard_normal(n)).astype(f32)
    r = (np.sqrt(R) * g.standard_normal(n)).astype(f32)
    W1 = [(S1 / np.sqrt(n) * g.standard_normal((n, n), dtype=f32)) for _ in range(L)]
    W2 = [(S2 / np.sqrt(n) * g.standard_normal((n, n), dtype=f32)) for _ in range(L)]
    ideal = mode == "ideal"
    if mode == "smooth":
        sgn = lambda x: np.clip(x / eps, -1, 1)
        ind = lambda x: np.clip(x / eps, 0, 1)
    else:
        sgn, ind = np.sign, lambda x: (x > 0).astype(f32)
    rec = {}
    h, v0, z0, s0 = [h1], [], [], []
    for l in range(L):
        s0.append(K["s0"][l] if ideal else rms(h[l]))
        v0.append(h[l] / s0[l])
        z0.append(W1[l] @ v0[l])
        h.append(h[l] + C * (W2[l] @ relu(z0[l])))
    sT = K["s0"][L] if ideal else rms(h[L])
    vT = h[L] / sT
    d = [None] * (L + 1)
    d[L] = (r - (0 if ideal else vT * np.mean(vT * r))) / sT
    b, sb = [None] * L, [None] * L
    for l in reversed(range(L)):
        u = W2[l].T @ d[l + 1]
        b[l] = (z0[l] > 0) * u
        sb[l] = ind(z0[l]) * sgn(u)
        beta = W1[l].T @ b[l]
        d[l] = d[l + 1] + C * (beta - (0 if ideal else v0[l] * np.mean(v0[l] * beta))) / s0[l]
        rec[f"z0_{l}"], rec[f"u_{l}"], rec[f"h0_{l}"], rec[f"d_{l+1}"] = z0[l], u, h[l], d[l + 1]
    H = h1
    U = []
    for l in range(L):
        v1 = H / (K["S"][l] if ideal else rms(H))
        th = K["th"][l] if ideal else np.mean(sgn(h[l]) * v1)
        z1 = W1[l] @ v1 - E1 * th * sb[l]
        p1 = relu(z1)
        ka = K["ka"][l] if ideal else np.mean(ind(z0[l]) * p1)
        gl = W2[l] @ p1 - E2 * ka * sgn(d[l + 1])
        rec[f"z1_{l}"], rec[f"g1_{l}"] = z1, gl
        U.append(gl)
        H = H + C * gl
        rec[f"H_{l+1}"] = H
    U = np.array(U, dtype=np.float64)
    G = U @ U.T / n
    rec["rho"] = (G.sum() - np.trace(G)) / ((L - 1) * np.trace(G))
    return rec


if __name__ == "__main__":
    from math import erf, sqrt
    K = constants()
    print("limit rho_1 (recursion, 2e6 particles):", round(K["rho"], 5))
    print("\n[A] true network vs ideal program on the same weights: max over program vectors of ||x - x~||_n ; rho")
    for n in (250, 500, 1000, 2000, 4000):
        gaps, rhos = [], []
        for seed in (1, 2, 3):
            T, I = run(n, seed, "true"), run(n, seed, "ideal", K)
            gaps.append(max(rms(T[k] - I[k]) for k in T if k != "rho"))
            rhos.append((T["rho"], I["rho"]))
        print(f"n={n:5d}  max gap {np.mean(gaps):.4f}  gap*sqrt(n) {np.mean(gaps)*np.sqrt(n):.2f}  rho true {np.mean([a for a,_ in rhos]):.4f}"
              f"  rho ideal {np.mean([b for _,b in rhos]):.4f}")
    print("\n[B] counting lemma, true network: fraction of |x_i| <= eps vs the Gaussian limit 2 Phi(eps/sd) - 1 (worst vector)")
    sd = {}
    for l in range(L):
        sd[f"z0_{l}"] = S1
        sd[f"u_{l}"] = S2 * np.sqrt(R / K["q"][l + 1])
        sd[f"h0_{l}"] = np.sqrt(K["q"][l])
        sd[f"d_{l+1}"] = np.sqrt(R / K["q"][l + 1])
    for n in (500, 2000):
        T = run(n, 1, "true")
        for eps in (0.3, 0.1, 0.03, 0.01):
            worst = max(((np.mean(np.abs(T[k]) <= eps), erf(eps / sd[k] / sqrt(2)), k) for k in sd), key=lambda t: abs(t[0] - t[1]))
            mx = max(np.mean(np.abs(T[k]) <= eps) for k in sd)
            print(f"n={n:5d} eps={eps:5.2f}  max fraction {mx:.4f}  worst deviation: empirical {worst[0]:.4f} limit {worst[1]:.4f} ({worst[2]})")
    print("\n[C] exact vs eps-smoothed network (sgn_eps = clip(x/eps,-1,1), 1_eps = clip(z/eps,0,1)), same weights: max gap, rho")
    for n in (500, 2000):
        T = run(n, 1, "true")
        for eps in (0.3, 0.1, 0.03, 0.01, 0.003):
            Sm = run(n, 1, "smooth", eps=eps)
            gap = max(rms(T[k] - Sm[k]) for k in T if k != "rho")
            print(f"n={n:5d} eps={eps:6.3f}  max gap {gap:.4f}  gap/sqrt(eps) {gap/np.sqrt(eps):.3f}  rho exact {T['rho']:.4f} smooth {Sm['rho']:.4f}")

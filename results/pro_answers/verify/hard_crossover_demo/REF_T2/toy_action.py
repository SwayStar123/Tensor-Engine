"""Referee: in the toy (toy.py), measure the per-step function-space action and split the accumulated output change
into the part that projects on the teacher direction and the rest, at two widths, same eta0.
A^2 per step := (1/m) sum_v p_v ||u_t E_v||^2 / n^2 (lr = eta0/n, so (eta A)^2 = eta0^2 * this).
Usage: python toy_action.py mode V unif|zipf P tau T eta0 seeds n1 n2 ...
"""
import sys
import numpy as np
import toy

mode, V, dist, P, tau, T, eta0, seeds = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), \
    float(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8])
widths = [int(a) for a in sys.argv[9:]]
toy.MODE, toy.V, toy.ZIPF = mode, V, dist == "zipf"
B1, B2 = toy.B1, toy.B2

for n in widths:
    rows = []
    for seed in range(seeds):
        p = toy.zipf(V) if toy.ZIPF else np.full(V, 1.0 / V)
        rng = np.random.default_rng(seed)
        if mode == "gauss":
            E = rng.standard_normal((V, toy.NMAX))[:, :n]
            Ws = rng.standard_normal((toy.M, toy.NMAX))[:, :n] / np.sqrt(n)
        else:
            A = rng.standard_normal((toy.M, V))
            Q, _ = np.linalg.qr(np.random.default_rng(50_000 + seed + n).standard_normal((n, V)))
            E = np.sqrt(n) * Q.T
            Ws = A @ E / n
        drng = np.random.default_rng(10_000 + seed)
        W = np.zeros((toy.M, n))
        m1 = np.zeros_like(W)
        v2 = np.zeros_like(W)
        lrs = toy.schedule(T)
        a_step = []
        for t in range(1, T + 1):
            cnt = drng.multinomial(P, p).astype(float)
            zeta = drng.standard_normal((toy.M, V))
            R = (W - Ws) @ E.T
            G = (cnt * R - np.sqrt(cnt) * tau * zeta) @ E
            m1 = B1 * m1 + (1 - B1) * G
            v2 = B2 * v2 + (1 - B2) * G * G
            u = (m1 / (1 - B1**t)) / np.sqrt(v2 / (1 - B2**t))
            du = u @ E.T                                   # (M, V) output change per unit lr*n
            a_step.append(np.sum((du * du) @ p) / toy.M / n**2)
            W -= eta0 / n * lrs[t - 1] * u
        R = (W - Ws) @ E.T
        rows.append((np.mean(a_step[:5]), np.mean(a_step[T // 2:]), 0.5 * np.sum((R * R) @ p) / toy.M))
    r = np.array(rows)
    print(f"[{mode} V={V} {dist} P={P} tau={tau} T={T} eta0={eta0}] n={n}: A^2/n^2 first5 {r[:,0].mean():.4g} "
          f"late {r[:,1].mean():.4g}  final loss {r[:,2].mean():.4g}({r[:,2].std(ddof=1)/np.sqrt(seeds):.2g})", flush=True)

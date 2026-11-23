"""Head rows at the demo shape: row y's cotangent is d_p = 1/V - 1[y_p = y] (uniform softmax), deterministic given
the batch; on the collision Gram R_y = sum_u c_u D_u^2 / sum_u D_u^2, D_u = c_u/V - N_uy. Uniform-row and
target-weighted means of R_y / P, on iid pairs (the declared law) and on real windows. usage: a_head.py MODE nb seed"""
import sys, math
import numpy as np
D = '<scratch>/work/DATA/'
T = np.load(D + 'tokens.npy', mmap_mode='r')
V, S, B = 50304, 1024, 256
mode, nb, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
P = B * S
out = []
for b in range(nb):
    if mode == 'iid':
        i = np.sort(rng.integers(0, len(T) - 1, P))
        x, y = np.asarray(T[i], dtype=np.int64), np.asarray(T[i + 1], dtype=np.int64)
    else:
        idx = rng.choice((len(T) - 1) // S, B, replace=False)
        w = np.stack([np.asarray(T[j * S:j * S + S + 1], dtype=np.int64) for j in idx])
        x, y = w[:, :-1].ravel(), w[:, 1:].ravel()
    c = np.bincount(x, minlength=V).astype(float)
    code, n = np.unique(x * V + y, return_counts=True)
    u, yy, n = code // V, code % V, n.astype(float)
    s1 = np.bincount(yy, c[u] * n, minlength=V); s2 = np.bincount(yy, c[u] ** 2 * n, minlength=V)
    q1 = np.bincount(yy, n * n, minlength=V); q2 = np.bincount(yy, c[u] * n * n, minlength=V)
    c2, c3 = (c ** 2).sum(), (c ** 3).sum()
    R = (c3 / V ** 2 - 2 * s2 / V + q2) / (c2 / V ** 2 - 2 * s1 / V + q1)
    Ny = np.bincount(y, minlength=V)
    out.append((R.mean() / P, (Ny * R).sum() / P / P, (Ny == 0).mean(), c3 / c2 / P, R[Ny > 0].mean() / P))
o = np.array(out)
for k, name in enumerate(("uniform rows", "target-weighted", "absent fraction", "absent rows 1/P_eff", "present rows")):
    m, se = o[:, k].mean(), o[:, k].std(ddof=1) / math.sqrt(nb)
    print(f"{mode} {name:20s} {m:.6f} +- {se:.6f}" + ("" if k == 2 else f"   P_eff {1/m:7.2f}"))

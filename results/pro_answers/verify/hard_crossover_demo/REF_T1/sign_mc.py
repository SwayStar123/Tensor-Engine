"""Referee: direct sign-step Monte Carlo. Gaussian embeddings E_v ~ N(0, I_n) (collision Gram), G = D'X (m x n),
U = sign(G), A^2 = ||U X'||_F^2 / (m P) over the in-batch positions, then
P_eff = (2/pi)(n-1) / (A^2/(n s) - 1), s the realised mean x^2. Compared with the D-only E[R]/P (dsynth.py, real_pairs.py).
usage: python sign_mc.py CASE n reps"""
import sys, math
import numpy as np

DATA = '<scratch>/work/DATA/'
PU = np.load(DATA + 'unigram.npy')
T = np.load(DATA + 'tokens.npy', mmap_mode='r')
V, S, M = 50304, 1024, 256


def zipf(s):
    w = np.arange(1, V + 1, dtype=np.float64) ** -s
    return w / w.sum()


def cot(rng, case, x, y):
    P = len(x)
    uniq, inv = np.unique(x, return_inverse=True)
    z = rng.standard_normal((P, M))
    if case == 'zipf1_white':
        return z, None
    if case == 'zipf1_glob':          # mu2 = 0.05 coherent per row, residual 0.95
        return math.sqrt(0.05) * rng.standard_normal((1, M)) + math.sqrt(0.95) * z, None
    if case == 'real_shares':         # global 0.0077 per row, per-token 0.0552, residual 0.937
        return (math.sqrt(0.0077116) * rng.standard_normal((1, M))
                + math.sqrt(0.055235) * rng.standard_normal((len(uniq), M))[inv] + math.sqrt(0.93705) * z), None
    if case == 'real_proj':           # J . (u - e_y), J ~ N(0, I_V), drawn on the present targets only
        uy, iy = np.unique(y, return_inverse=True)
        J = rng.standard_normal((len(uy), M))
        Ju = (J.sum(0) + math.sqrt(V - len(uy)) * rng.standard_normal(M)) / V
        return Ju[None, :] - J[iy], None
    raise ValueError(case)


def main():
    case, n, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    B = 4
    P = B * S
    vals = []
    for rep in range(reps):
        rng = np.random.default_rng(100 * rep + n)
        if case.startswith('real_proj'):
            idx = rng.choice((len(T) - 1) // S, B, replace=False)
            w = np.stack([np.asarray(T[i * S:i * S + S + 1], dtype=np.int64) for i in idx])
            x, y = w[:, :-1].ravel(), w[:, 1:].ravel()
        else:
            p = PU if case.startswith('real') else zipf(1.0)
            x = np.minimum(np.searchsorted(np.cumsum(p), rng.random(P)), V - 1)
            y = None
        D, _ = cot(rng, case, x, y)
        uniq, inv = np.unique(x, return_inverse=True)
        E = rng.standard_normal((len(uniq), n))
        X = E[inv]
        U = np.sign(D.T @ X)
        a2 = ((U @ X.T) ** 2).mean()
        s = (X ** 2).mean()
        inv_peff = (a2 / (n * s) - 1) / ((2 / math.pi) * (n - 1))
        # the estimand on the same draw: mean over rows of R/P (exact law given D)
        c = np.bincount(inv).astype(np.float64)
        Dv = np.zeros((len(uniq), M))
        np.add.at(Dv, inv, D)
        R = ((c[:, None] * Dv ** 2).sum(0) / (Dv ** 2).sum(0)).mean() / P
        vals.append((inv_peff, R))
        print(f"{case} n={n} rep={rep} direct P_eff {1/inv_peff:8.2f}  estimand(same D) {1/R:8.2f}", flush=True)
    v = np.array(vals)
    m, se = v[:, 0].mean(), v[:, 0].std(ddof=1) / math.sqrt(reps)
    print(f"SUMMARY {case} n={n} P={P}: direct P_eff {1/m:.2f} [{1/(m+se):.2f},{1/(m-se):.2f}] (1SE)  estimand {1/v[:,1].mean():.2f}")


if __name__ == '__main__':
    main()

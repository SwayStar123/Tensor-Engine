"""Is §3's m^{-1/2} rate sharp? The first-order logit term is odd in R (G is even), so the true deviation of
A/(alpha^2 q1) from v_K and of B/(alpha^4 q2) from w_K(1+K/m) should be O(1/m). Antithetic R -> -R pairs keep the
estimator unbiased and cut its variance; m * deviation should then settle to a constant."""
import numpy as np

rng = np.random.default_rng(3)


def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def deviations(K, m, Cx, s=1.0, n=4_000_000, chunk=100_000):
    x = np.ones(m) * np.sqrt(Cx)
    va, vb = [], []
    for _ in range(n // chunk):
        Q = np.mean((rng.normal(size=(chunk, m)) * s) ** 2, 1)
        h = x + np.sqrt(Q)[:, None] * rng.normal(size=(chunk, m))
        X = rng.normal(size=(chunk, K, m))
        G = X @ X.transpose(0, 2, 1) / m
        a = b = 0
        for sign in (1, -1):
            p = softmax(sign * np.einsum("nkm,nm->nk", X, h) / m)
            r = p - np.eye(K)[0]
            Hf = np.einsum("nk,kl->nkl", p, np.eye(K)) - p[:, :, None] * p[:, None, :]
            Gr = np.einsum("nkl,nl->nk", G, r)
            a = a + Q * np.einsum("nk,nk->n", r, Gr) / 2
            b = b + Q ** 2 * np.einsum("nk,nkl,nl->n", Gr, Hf, Gr) / 2
        va.append(a)
        vb.append(b)
    a, b = np.concatenate(va), np.concatenate(vb)
    q1, q2 = s ** 2, s ** 4 * (1 + 2 / m)
    vK, wK = (K - 1) / K, (K - 1) / K ** 2
    return (a.mean() / q1 - vK, a.std() / q1 / np.sqrt(len(a)),
            b.mean() / q2 - wK * (1 + K / m), b.std() / q2 / np.sqrt(len(b)))


if __name__ == "__main__":
    for K, Cx in ((2, 1.0), (4, 1.0)):
        for m in (8, 16, 32, 64, 128):
            da, sa, db, sb = deviations(K, m, Cx)
            print(f"K={K} C_x={Cx} m={m:4d}: m*dev_a {m * da:+.4f} (se {m * sa:.4f}); m*dev_b {m * db:+.4f} "
                  f"(se {m * sb:.4f}); sqrt(m)*dev_a {np.sqrt(m) * da:+.4f}")

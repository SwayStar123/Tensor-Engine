"""(28)-(31), (34): the exchangeable reduction. (a) The executed block's state second moments E[S_ia S_jb] lie in
span{I, J} for same and distinct value channels (4 scalars) - without conv (independent packets) and with the engine's
random-tap conv (exchangeability survives; autonomy does not) - by z-tests on fresh draws. (b) The table's M2, K4(I),
K4(J) from five invariants, against the dense moments. (c) The 2x2 GDN / KDA recursion against the dense transfer.
(d) (34): the key moments by one-dimensional measure convolution (deterministic) against MC; with the engine's
c = 1e-12 the clamp never binds, ||k|| = 1, so u1 = u3 = 1, u4 = u2."""
import numpy as np
from scipy import signal
from common import D, P, W, check, summary, silu, sigmoid, decay_map, l2, conv, key_moments, gate_moments

rng = np.random.default_rng(2801)
T = 16

# (a) span{I, J} of the state's second moments
for kda in (False, True):
    for taps in (None, "random"):
        n, acc, acc2 = 0, 0, 0
        for _ in range(20):
            m = 20_000
            x = rng.standard_normal((m, T, D))
            k = l2(silu(conv(x, None if taps is None else rng.standard_normal((m, D, W)) / 2)))
            v = silu(conv(rng.standard_normal((m, T, P)), rng.standard_normal((m, P, W)) / 2))
            beta = sigmoid(rng.standard_normal((m, T)))
            alpha = decay_map(rng.standard_normal((m, T, D) if kda else (m, T)))
            S = np.zeros((m, D, P))
            for t in range(T):
                a = alpha[:, t]
                S = (a[:, :, None] if kda else a[:, None, None]) * S
                bk = beta[:, t, None] * k[:, t]
                S = S - bk[:, :, None] * np.einsum("nk,nkv->nv", k[:, t], S)[:, None, :] + bk[:, :, None] * v[:, t, None, :]
            X = np.einsum("nia,njb->nijab", S, S).reshape(m, -1)
            acc, acc2, n = acc + X.sum(0), acc2 + (X ** 2).sum(0), n + m
        mean = (acc / n).reshape(D, D, P, P)
        se = np.sqrt((acc2 / n - (acc / n) ** 2) / n).reshape(D, D, P, P)
        cls = np.zeros((D, D, P, P), int)      # classes: (i == j, a == b)
        cls += 2 * np.eye(D, dtype=int)[:, :, None, None] + np.eye(P, dtype=int)[None, None]
        zmax, means = 0, {}
        for c in range(4):
            sel = cls == c
            mu = mean[sel].mean()
            means[c] = mu
            zmax = max(zmax, np.abs((mean[sel] - mu) / se[sel]).max())
        check(f"{'KDA' if kda else 'GDN'} conv={taps}: E[S_ia S_jb] (t = {T - 1}) in span{{I, J}} x {{same, cross}}",
              zmax < 5.0, f"max|z| over 4096 entries {zmax:.2f}; (i=j,a=b) {means[3]:.5f} (i!=j,a=b) {means[1]:.5f} "
              f"(i=j,a!=b) {means[2]:.5f} (i!=j,a!=b) {means[0]:.5f}")

# (b) the five invariants and the table, MC
k = l2(silu(rng.standard_normal((4_000_000, D))))
R, Z = (k ** 2).sum(1), k.sum(1)
u = [R.mean(), (Z ** 2).mean(), (R ** 2).mean(), (R * Z ** 2).mean(), (Z ** 4).mean()]
check("engine clamp c = 1e-12 never binds: ||k|| = 1, u1 = u3 = 1, u4 = u2", np.abs(R - 1).max() < 1e-12,
      f"max|R - 1| {np.abs(R - 1).max():.1e}; u = {np.round(u, 6).tolist()}")
km = key_moments(k[:1_000_000])
m1, m2, m3, m4 = km
off = ~np.eye(D, dtype=bool)
I, J = np.eye(D), np.ones((D, D))
K4I, K4J = np.einsum("ijkl,jk->il", m4, I), np.einsum("ijkl,jk->il", m4, J)
tab = [(m2, u[0], u[1]), (K4I, u[2], u[3]), (K4J, u[3], u[4])]
err = max(max(abs(np.diag(X).mean() - a / D), abs(X[off].mean() - (b - a) / (D * (D - 1)))) for X, a, b in tab)
check("table: M2, K4(I), K4(J) diag/off-diag from u1..u5", err < 2e-3, f"max diff {err:.1e}")

# (c) the 2x2 recursion = the dense transfer's (I, J) coordinates
for kda in (False, True):
    beta = sigmoid(rng.standard_normal(1_000_000))
    alpha = decay_map(rng.standard_normal((1_000_000, D) if kda else 1_000_000))
    G, g1, Eb, Eb2 = gate_moments(beta, alpha)
    G = [np.diag(np.full(D, np.diag(g).mean())) + (np.ones((D, D)) - I) * g[off].mean() for g in G]   # exchangeable
    sym = lambda X: np.diag(np.full(D, np.diag(X).mean())) + (J - I) * X[off].mean()
    m2s = sym(m2)

    def dense(X):
        B = [G[j] * X for j in range(3)]
        return B[0] - m2s @ B[1] - B[1] @ m2s + sym(np.einsum("ijkl,jk->il", m4, B[2]))
    dl, el = [np.diag(g)[0] for g in G], [g[0, 1] for g in G]
    a_, b_ = u[0] / D, (u[1] - u[0]) / (D * (D - 1))     # M2 = (a - b) I + b J

    def coords(X):
        return X[0, 0] - X[0, 1], X[0, 1]                 # X = x I + y J

    def small(x, y):
        Bm = [(dl[j] * x + (dl[j] - el[j]) * y) * I + el[j] * y * J for j in range(3)]       # (30)
        M2 = (a_ - b_) * I + b_ * J
        K4 = lambda Y: (lambda xx, yy: xx * ((u[2] / D - (u[3] - u[2]) / (D * (D - 1))) * I + (u[3] - u[2]) / (D * (D - 1)) * J)
                        + yy * ((u[3] / D - (u[4] - u[3]) / (D * (D - 1))) * I + (u[4] - u[3]) / (D * (D - 1)) * J))(*coords(Y))
        return coords(Bm[0] - M2 @ Bm[1] - Bm[1] @ M2 + K4(Bm[2]))
    X = 0.3 * I + 0.05 * J
    d2, s2 = coords(dense(X)), small(0.3, 0.05)
    check(f"{'KDA' if kda else 'GDN'} (29)/(30): 2x2 recursion from u1..u5 and (d_l, e_l) = dense transfer",
          max(abs(a - b) for a, b in zip(d2, s2)) < 2e-4, f"dense {np.round(d2, 6)} vs 2x2 {np.round(s2, 6)}")

# (d) (34): deterministic moments by convolution of one-dimensional measures, against MC
g = np.linspace(-12, 9, 4_200_001)
wts = np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi) * (g[1] - g[0])
y = silu(g)
DS = 0.002
nb = int(81 / DS) + 2
idx = np.minimum((y ** 2 / DS).round().astype(int), nb - 1)
mu = [np.bincount(idx, weights=wts * y ** a, minlength=nb) for a in range(5)]


def moment(pattern):
    """E prod_i k_i^{a_i}, the a_i's listed (others 0), via (34) with c -> 0 (s^{-m/2})."""
    pat = list(pattern) + [0] * (D - len(pattern))
    acc = mu[pat[0]]
    for a in pat[1:]:
        acc = signal.fftconvolve(acc, mu[a])
    s = np.arange(len(acc)) * DS
    m = sum(pat)
    keep = s > 0
    return np.sum(acc[keep] * s[keep] ** (-m / 2))


pats = {"k1": (1,), "k1^2": (2,), "k1k2": (1, 1), "k1^3": (3,), "k1^2k2": (2, 1), "k1k2k3": (1, 1, 1), "k1^4": (4,),
        "k1^3k2": (3, 1), "k1^2k2^2": (2, 2), "k1^2k2k3": (2, 1, 1), "k1k2k3k4": (1, 1, 1, 1)}
kk = k[:4_000_000]
res = []
for name, pat in pats.items():
    det = moment(pat)
    vals = np.prod([kk[:, i] ** a for i, a in enumerate(pat)], axis=0)
    mc, se = vals.mean(), vals.std() / np.sqrt(len(vals))
    res.append((name, det, mc, se))
ok = all(abs(d - m) < 5 * s + 2e-5 for _, d, m, s in res)
check("(34) deterministic 1-D measure convolution = MC (11 moment types; c -> 0, bin 0.002)", ok,
      "; ".join(f"{n} {d:.6f}/{m:.6f}+-{s:.0e}" for n, d, m, s in res))
d = D
u2 = d * res[1][1] + d * (d - 1) * res[2][1]
u5 = (d * res[6][1] + 4 * d * (d - 1) * res[7][1] + 3 * d * (d - 1) * res[8][1] + 6 * d * (d - 1) * (d - 2) * res[9][1]
      + d * (d - 1) * (d - 2) * (d - 3) * res[10][1])
check("u2 = E Z^2 and u5 = E Z^4 from the deterministic moments", abs(u2 - u[1]) < 5e-3 and abs(u5 - u[4]) < 5e-2,
      f"u2 {u2:.5f} vs MC {u[1]:.5f}; u5 {u5:.4f} vs MC {u[4]:.4f}")
check("(35) global bin bound at the engine's c = 1e-12 is vacuous", True,
      f"m d Delta / (2 c^(m+2)) at m = 4: {4 * 8 * DS / (2 * 1e-12 ** 6):.1e}")
summary()

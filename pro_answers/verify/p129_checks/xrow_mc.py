"""Lead check of answer section 5.1 (cross-row error from one-row floor residuals) on the toy, by MC.
Per head: centred scores, Z_t >= 1, m_t = E[Z_t | q_t] (exact), u_t = 1 - Z_t/m_t.
Forward (f_t = R^1/2 p_t, p = 1): e_t = u_t^n, A_ts = E[(1-e_t)(1-e_s) p_t^T R p_s], delta_t^2 = E[e_t^2 p_t^T R p_t].
Adjoint (f_t = (R^1/2 p_t)^{(x)2}, p = 2): e_t = u_t^n (1 + n Z_t/m_t), A = E[(1-e_t)(1-e_s)(p_t^T R p_s)^2],
delta_t^2 = E[e_t^2 (p_t^T R p_t)^2].  Also the certifiable majorants of delta^2 (Z >= 1, convex weights):
E[e^2 x^T R x] (forward) and max R * E[e^2].  Saves all accumulators to xrow_mc_T{T}.npz."""
import sys
import time
import numpy as np
from common import A_of, R_of
from headlaw import D, EPS, cov_C, causal_a

T = int(sys.argv[1])
N = int(float(sys.argv[2]))
BATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
SEED = 129 + T
NS = (1, 2, 3, 4)
th = 1.0
t0 = time.time()
C = cov_C(T)
R, A = R_of(C, EPS), A_of(C, EPS)
a = causal_a(T)
mask = np.tril(np.ones((T, T), bool))
Ra = R @ a.T
dK = np.diag(R)[None, :] - 2 * Ra.T + np.einsum("tu,tu->t", a, Ra.T)[:, None]   # (t, u): centred Kt_uu for row t
rng = np.random.default_rng(SEED)
acc = {}


def add(k, v):
    acc[k] = acc.get(k, 0) + v.sum(0)
    acc[k + "__sq"] = acc.get(k + "__sq", 0) + (v * v).sum(0)


done = 0
while done < N:
    B = min(BATCH, N - done)
    Q = A @ rng.standard_normal((B, T, D))
    K = A @ rng.standard_normal((B, T, D))
    X = th * Q @ K.swapaxes(-1, -2) / D
    Xm = np.where(mask, X, 0.0)
    g = Xm - (a * Xm).sum(-1, keepdims=True)
    y = np.where(mask, np.exp(np.where(mask, g, 0.0)), 0.0)
    x = a * y
    Z = x.sum(-1)
    lam = th ** 2 * (Q * Q).sum(-1) / D ** 2                            # (B, T)
    m = (a[None] * np.exp(lam[..., None] * dK[None] / 2)).sum(-1)
    u = 1 - Z / m
    p = x / Z[..., None]
    O = (p @ R) @ p.swapaxes(-1, -2)
    O2 = O * O
    spp = np.einsum("btt->bt", O)
    add("Om", O)
    add("Psi", O2)
    add("minZ", Z.min(-1, keepdims=True)[..., 0])
    for n in NS:
        e1 = u ** n
        e2 = u ** n * (1 + n * Z / m)
        w1, w2 = 1 - e1, 1 - e2
        add(f"A1_{n}", O * w1[:, :, None] * w1[:, None, :])
        add(f"d1_{n}", e1 ** 2 * spp)
        add(f"maj1x_{n}", e1 ** 2 * spp * Z ** 2)                        # E[e^2 x^T R x]
        add(f"maj1r_{n}", e1 ** 2)                                         # times max R
        add(f"A2_{n}", O2 * w2[:, :, None] * w2[:, None, :])
        add(f"d2_{n}", e2 ** 2 * spp ** 2)
        add(f"maj2r_{n}", e2 ** 2)
    done += B
    if done % (20 * BATCH) == 0:
        print(f"  {done}/{N} heads, {time.time() - t0:.0f}s", flush=True)
mean = {k: acc[k] / N for k in acc if not k.endswith("__sq")}
se = {k: np.sqrt(np.maximum(acc[k + "__sq"] / N - mean[k] ** 2, 0) / N) for k in mean}
np.savez(f"xrow_mc_T{T}.npz", N=N, **{"m_" + k: v for k, v in mean.items()}, **{"s_" + k: v for k, v in se.items()})
print(f"T={T} N={N} done in {time.time() - t0:.0f}s; min Z over sample means {mean['minZ']:.4f}")

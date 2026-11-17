"""A cheaper exact estimator for the raw forward entries on the executed block: queries and values are independent of
the key/gate packets, so E[o_t . o_s / p | packets] = <Qq_ts, L_t R L_s^T> (L_t the (4) coefficients, Qq the query pair
law, R the raw value moments) exactly. Sampling packets only (Rao-Blackwellising q and v): per-sample variance against
plain MC, block 0 distinct tokens, engine conv, T = 32, GDN and KDA. Unbiasedness checked against plain MC."""
import time
import numpy as np
from common import D, P, W, check, summary, silu, sigmoid, decay_map, l2, conv, scan

rng = np.random.default_rng(28012)
T, N = 32, 10_000


def qv(n):
    q = l2(silu(conv(rng.standard_normal((n, T, D)), rng.standard_normal((n, D, W)) / 2)))
    v = silu(conv(rng.standard_normal((n, T, P)), rng.standard_normal((n, P, W)) / 2))
    return q, v


Qq, R = 0, 0
for _ in range(10):
    q, v = qv(50_000)
    Qq = Qq + np.einsum("ntd,nse->tsde", q, q, optimize=True) / 500_000
    R = R + np.einsum("ntp,nsp->ts", v, v) / (500_000 * P)
for kda in (False, True):
    k = l2(silu(conv(rng.standard_normal((N, T, D)), rng.standard_normal((N, D, W)) / 2)))
    beta = sigmoid(rng.standard_normal((N, T)))
    alpha = decay_map(rng.standard_normal((N, T, D) if kda else (N, T)))
    q, v = qv(N)
    t0 = time.time()
    o = scan(q, k, v, beta, alpha)
    plain = np.einsum("ntp,nsp->nts", o, o) / P
    tp = time.time() - t0
    t0 = time.time()
    L = np.zeros((N, D, T))
    Ls = []
    for t in range(T):
        a = alpha[:, t]
        L = (a[:, :, None] if kda else a[:, None, None]) * L
        bk = beta[:, t, None] * k[:, t]
        L = L - bk[:, :, None] * np.einsum("nk,nkv->nv", k[:, t], L)[:, None, :]
        L[:, :, t] += bk
        Ls.append(L)
    Ls = np.stack(Ls, 1)                                   # (N, T, d, T)
    LR = Ls @ R
    rb = np.stack([np.einsum("ndu,nsdu->ns", LR[:, t],
                             np.einsum("sde,nseu->nsdu", Qq[t], Ls, optimize=True), optimize=True) for t in range(T)], 1)
    trb = time.time() - t0
    iu = np.tril_indices(T)
    ratio = plain.var(0)[iu] / rb.var(0)[iu]
    z = np.abs(plain.mean(0) - rb.mean(0))[iu] / np.sqrt(plain.var(0)[iu] / N + rb.var(0)[iu] / N)
    name = "KDA" if kda else "GDN"
    check(f"{name}: Rao-Blackwellised packets-only estimator agrees with plain MC (528 entries)", z.max() < 4.5,
          f"max|z| {z.max():.2f}")
    check(f"{name}: per-sample variance reduction (reported)", True,
          f"median x{np.median(ratio):.1f}, min x{ratio.min():.1f}, diag median x{np.median(np.diag(plain.var(0) / rb.var(0))):.1f}; "
          f"cost {trb / tp:.1f}x plain's per head; net gain median x{np.median(ratio) * tp / trb:.1f}")
summary()

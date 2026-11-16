"""P114 §4.1 / §7.3 on P83's executed network (resmlp.Setup: tanh, L = 2, K = 3, B = 4, eps = 0.1, SGD on block 0's
W_up). Per hidden tape, the readout is integrated exactly by (4.1)-(4.2) with B_s = (eta/n^2)(y_H.y_s) M_H M_s^T,
M_s = dh_s/du (u = W_up y). Checks: (i) the network's frozen tangent T0 equals -sum_s w_s Z B_s Z^T r0_s draw by draw;
(ii) (4.1)-(4.2) against Monte Carlo over R on a fixed tape; then the width sweep of the frozen gain and frozen GGN and
the (7.9) split of the frozen 1/n coefficient into kernel bias, trace fluctuation and readout-Wishart parts.
Usage: python p83decomp.py check | python p83decomp.py sweep n tapes seed"""
import sys
import json
import numpy as np
from resmlp import Setup

st = Setup(act="tanh", L=2, ell=0)
K, B = st.K, st.B
w = np.full(B, 1 / B)
r0 = st.r0                                               # (K, B+1); column B is held out


def tape_mats(W):
    """M_s = dh_s/du_s for all B+1 columns (cols, n, n) and the block-0 normalised inputs y (n, cols); S = 1."""
    W0, U, D, R = W
    z = W0 @ st.X
    n = z.shape[0]
    s0 = np.sqrt((z * z).mean(0) + st.eps)
    y0 = z / s0
    h0 = U[0] @ y0
    dz = st.alpha * D[0][None, :, :] * st.dphi(h0).T[:, None, :]          # (cols, n, n)
    z = z + st.alpha * D[0] @ st.phi(h0)
    for j in range(1, st.L):
        s = np.sqrt((z * z).mean(0) + st.eps)
        dy = dz / s[:, None, None] - z.T[:, :, None] * np.einsum("cn,cnm->cm", z.T, dz)[:, None, :] / (n * s[:, None, None] ** 3)
        y = z / s
        h = U[j] @ y
        dz = dz + st.alpha * np.einsum("ab,cbm->cam", D[j], st.dphi(h).T[:, :, None] * np.einsum("ab,cbm->cam", U[j], dy))
        z = z + st.alpha * D[j] @ st.phi(h)
    s = np.sqrt((z * z).mean(0) + st.eps)
    M = dz / s[:, None, None] - z.T[:, :, None] * np.einsum("cn,cnm->cm", z.T, dz)[:, None, :] / (n * s[:, None, None] ** 3)
    return M, y0


def bmats(W):
    M, y0 = tape_mats(W)
    n = y0.shape[0]
    return [st.eta / n ** 2 * (y0[:, B] @ y0[:, s]) * M[B] @ M[s].T for s in range(B)]


def frozen(Bs):
    """(4.1) gain, (4.2) GGN, and its three parts: trB trB, tr(BB), (K-1) tr(BB^T)."""
    rr = r0[:, :B].T @ r0[:, :B]
    tr = np.array([b.trace() for b in Bs])
    A = (w * (r0[:, B] @ r0[:, :B]) * tr).sum()
    P1 = np.einsum("s,t,st,s,t->", w, w, rr, tr, tr) / K
    P2 = sum(w[s] * w[t] * rr[s, t] * (Bs[s] * Bs[t].T).sum() for s in range(B) for t in range(B)) / K
    P3 = (K - 1) * sum(w[s] * w[t] * rr[s, t] * (Bs[s] * Bs[t]).sum() for s in range(B) for t in range(B)) / K
    return A, P1, P2, P3, tr


def one(n, rng):
    W0, U, D, R = st.draw(n, 1, rng)
    return (W0[0], [u[0] for u in U], [d[0] for d in D], R[0]), (W0, U, D, R)


if __name__ == "__main__" and sys.argv[1] == "check":
    rng = np.random.default_rng(5)
    nf = 0
    for n in (16, 48):
        Wt, Wb = one(n, rng)
        Bs = bmats(Wt)
        for _ in range(3):
            R = rng.standard_normal((1, K, n)) / n
            T0 = st.jets((Wb[0], Wb[1], Wb[2], R))["T0"][0]
            Z = R[0] * n
            pred = -sum(w[s] * Z @ Bs[s] @ Z.T @ r0[:, s] for s in range(B))
            err = np.abs(T0 - pred).max() / np.abs(T0).max()
            nf += err > 1e-10
            print(f"{'PASS' if err < 1e-10 else 'FAIL'}  T0 = -sum w Z B_s Z^T r0 (n={n})  rel err {err:.1e}")
        A, P1, P2, P3, _ = frozen(Bs)
        Zs = rng.standard_normal((400_000, K, n))
        T = -sum(w[s] * np.einsum("ska,ab,stb,t->sk", Zs, Bs[s], Zs, r0[:, s]) for s in range(B))
        H0 = np.eye(K) / K - 1 / K ** 2
        a = -(T @ r0[:, B])
        g = np.einsum("sk,kl,sl->s", T, H0, T)
        za = (a.mean() - A) / (a.std() / np.sqrt(len(a)))
        zg = (g.mean() - (P1 + P2 + P3)) / (g.std() / np.sqrt(len(g)))
        zc = (g.mean() - P1) / (g.std() / np.sqrt(len(g)))
        ok = abs(za) < 4 and abs(zg) < 4 and abs(zc) > 4
        nf += not ok
        print(f"{'PASS' if ok else 'FAIL'}  (4.1)/(4.2) vs MC over R on a fixed tape (n={n})  z_a {za:.2f} z_GGN {zg:.2f}"
              f"; control without the Wishart terms z {zc:.1f}")
    print(f"p83decomp check: {nf} FAIL")
elif __name__ == "__main__":
    n, tapes, seed = (int(a) for a in sys.argv[2:5])
    rng = np.random.default_rng(10 ** 7 + 31 * n + seed)
    rows = []
    for _ in range(tapes):
        Wt, _ = one(n, rng)
        A, P1, P2, P3, tr = frozen(bmats(Wt))
        rows.append([A, P1, P2, P3, *tr])
    json.dump({"n": n, "seed": seed, "rows": rows}, open(f"logs/decomp_{n}_{seed}.json", "w"))
    x = np.array(rows)
    print(n, tapes, x.mean(0)[:4].tolist(), flush=True)

"""Answer 5.1 at T = 32 with the exact one-row majorants (xrow_opt method: L2-optimal floor polynomial per query node,
delta_t^2 <= E[(1 - Z P(Z))^2 x^T R x], chi_8 quadrature, 48 nodes) for every row; per-row order n_t chosen so the
max-entry bound d_t b_s + b_t d_s + d_t d_s <= TAU max|Omega|; then the vertex counts and tuple counts A_ts needs."""
import math
import time
import numpy as np
from common import R_of
from headlaw import EPS, cov_C, SameRow, chi8_nodes, central_from_raw

T = 32
TAU = 1e-3
R = R_of(cov_C(T), EPS)
z = np.load("xrow_mc_T32.npz")
beta = np.sqrt(np.diag(z["m_Om"]))
rho2, wq = chi8_nodes(48, 1.0)


def nmax_of(t):
    return 5 if t <= 7 else 4 if t <= 15 else 3 if t <= 21 else 2


def res_opt(M, M64, m, n):
    for k in range(n, 0, -1):
        out = []
        for MM, mm, dt in ((M, m, np.longdouble), (M64, float(m), float)):
            c = [central_from_raw(MM, mm, j) for j in range(2 * k + 1)]
            G = np.array([[c[i + j] - 2 * c[i + j + 1] + c[i + j + 2] for j in range(k)] for i in range(k)], dtype=dt)
            b = np.array([c[j] - c[j + 1] for j in range(k)], dtype=dt)
            x = np.linalg.solve(G.astype(float), b.astype(float)).astype(dt)
            x = x + np.linalg.solve(G.astype(float), (b - G @ x).astype(float))
            out.append(float(c[0] - 2 * b @ x + x @ G @ x))
        if 0 <= out[0] <= float(M[0]) * (1 + 1e-9) and abs(out[0] - out[1]) <= 1e-2 * max(out[0], 1e-300):
            return out[0]
    return float(M[0])


t0 = time.time()
delta = {}                                   # (t, n) -> delta_t majorant
for t in range(1, T):
    nm = nmax_of(t)
    sr = SameRow(R, t, kmax=2 * nm)
    sr64 = [(lc.astype(float), qf.astype(float), cnt.astype(float)) for lc, qf, cnt in sr.st]
    acc = np.zeros(nm + 1)
    for r2, w in zip(rho2, wq):
        M, m = sr.moments(r2)
        cc = r2 / (2 * 64)
        M64 = [np.sum(np.exp(lc + cc * qf) * cnt) for lc, qf, cnt in sr64]
        for n in range(1, nm + 1):
            acc[n] += w * res_opt(M, M64, m, n)
    for n in range(1, nm + 1):
        delta[(t, n)] = math.sqrt(acc[n])
    print(f"t={t:2d} beta {beta[t]:.4f}  eps(n) " + " ".join(f"{delta[(t, n)] / beta[t]:.2e}" for n in range(1, nm + 1))
          + f"   [{time.time() - t0:.0f}s]", flush=True)
delta.update({(0, n): 0.0 for n in range(1, 6)})            # row 0: one key, p = 1, Z = 1


def bound(nt):
    d = np.array([delta[(t, nt[t])] for t in range(T)])
    Bd = np.outer(d, beta) + np.outer(beta, d) + np.outer(d, d)
    np.fill_diagonal(Bd, 0)                                   # same-row entries are certified directly (floor/Stieltjes)
    return Bd


for lab, cap in (("uniform n=1", 1), ("uniform n=2", 2), ("uniform n=3 (rows>21 at 2)", 3), ("max available", 5)):
    nt = [min(cap, nmax_of(t)) if t else 1 for t in range(T)]
    print(f"{lab}: max-entry bound / max|Omega| = {bound(nt).max():.3e}")
# greedy: raise n_t on the row of the worst entry until the bound meets TAU or orders run out
nt = [1] * T
while True:
    Bd = bound(nt)
    if Bd.max() <= TAU:
        break
    t, s = np.unravel_index(np.argmax(Bd), Bd.shape)
    cand = [r for r in (t, s) if r and nt[r] < nmax_of(r)]
    if not cand:
        break
    r = max(cand, key=lambda r: delta[(r, nt[r])])
    nt[r] += 1
Bd = bound(nt)
print(f"greedy n_t (tau={TAU}): {nt}\n  max-entry bound {Bd.max():.3e} at {np.unravel_index(np.argmax(Bd), Bd.shape)}; "
      f"Frobenius {np.linalg.norm(Bd) / np.linalg.norm(z['m_Om']):.3e} of ||Omega||_F")
pairs = [(t, s) for t in range(T) for s in range(t)]
nv = np.array([nt[t] + nt[s] for t, s in pairs])
tup = sum((t + 1) ** nt[t] * (s + 1) ** nt[s] / math.factorial(nt[t] - 1) / math.factorial(nt[s] - 1) for t, s in pairs)
print(f"  A_ts vertices r = n_t + n_s: histogram {dict(zip(*np.unique(nv, return_counts=True)))}; multiset tuples over all pairs "
      f"per Wishart node {tup:.3e}; x 1152 nodes x ~15 ns = {tup * 1152 * 15e-9:.3e} s per block (one sequence)")

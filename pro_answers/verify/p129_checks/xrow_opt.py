"""Exact (conditional-moment x chi_8 quadrature) one-row residual majorants for answer 5.1, forward case.
delta_t^2 = E[e_t^2 p^T R p] <= E[e_t^2 X], X = x^T R x (Z >= 1), e_t = 1 - Z P(Z), P of degree n-1.
Taylor P (answer's floor residual e = u^n) vs the L2-optimal P per query node (least squares on the moment Gram).
Optional query cutoff x_c: h_t = 0 for |q|^2 > x_c * R_tt, whose residual is <= max R * P(chi2_8 > x_c).
Nodes where float64 and longdouble central moments disagree (cancellation at small |q|) fall back to the largest
reliable order. eps_t = delta_t / beta_t with beta_t^2 = Omega_tt from xrow_mc_T32.npz (MC, se < 1e-4 rel)."""
import math
import numpy as np
from scipy import special, stats
from common import check, summary, R_of
from headlaw import EPS, cov_C, SameRow, chi8_nodes, central_from_raw

R = R_of(cov_C(32), EPS)
z = np.load("xrow_mc_T32.npz")
beta2 = np.diag(z["m_Om"])
rho2, wq = chi8_nodes(48, 1.0)          # |q_t|^2 = R_tt chi2_8 (R_tt = 1)
NMAX = {1: 6, 2: 6, 3: 6, 4: 6, 5: 5, 7: 5, 11: 4, 15: 4, 23: 2, 31: 2}


def node_res(M, m, n, opt):
    """min over P (or Taylor P) of E[(1 - Z P(Z))^2 X] at one node; M[k] = E[X Z^k] (longdouble)."""
    c = [central_from_raw(M, m, k) for k in range(2 * n + 1)]          # E[X v^k], v = 1 - Z/m
    if not opt:
        return c[2 * n]
    # g_j = (1 - v) v^j, j < n  (Taylor: all c_j = 1 gives v^n)
    G = np.array([[c[i + j] - 2 * c[i + j + 1] + c[i + j + 2] for j in range(n)] for i in range(n)], dtype=np.longdouble)
    b = np.array([c[j] - c[j + 1] for j in range(n)], dtype=np.longdouble)
    x = np.linalg.solve(G.astype(float), b.astype(float)).astype(np.longdouble)
    for _ in range(2):                                                     # iterative refinement in longdouble
        x = x + np.linalg.solve(G.astype(float), (b - G @ x).astype(float))
    return c[0] - 2 * b @ x + x @ G @ x


for t, nmax in NMAX.items():
    sr = SameRow(R, t, kmax=2 * nmax)
    sr64 = [(lc.astype(float), qf.astype(float), cnt.astype(float)) for lc, qf, cnt in sr.st]
    res = {(n, o): np.zeros(len(rho2)) for n in range(1, nmax + 1) for o in (0, 1)}
    used = np.zeros(len(rho2), int)
    for i, r2 in enumerate(rho2):
        M, m = sr.moments(r2)
        cc = sr.th ** 2 * r2 / (2 * 64)
        M64 = [np.sum(np.exp(lc + cc * qf) * cnt) for lc, qf, cnt in sr64]
        nok = 0
        for n in range(1, nmax + 1):
            a_, b_ = float(node_res(M, m, n, 0)), float(node_res(M64, float(m), n, 0))
            if a_ > 0 and abs(a_ - b_) <= 1e-2 * a_:
                nok = n
        used[i] = nok
        for n in range(1, nmax + 1):
            nn = min(n, max(nok, 1))
            res[(n, 0)][i] = max(float(node_res(M, m, nn, 0)), 0.0)
            k = n
            while k >= 1:                                                  # largest reliable optimal order <= n
                a_, b_ = float(node_res(M, m, k, 1)), float(node_res(M64, float(m), k, 1))
                if 0 <= a_ <= float(M[0]) * (1 + 1e-9) and abs(a_ - b_) <= 1e-2 * max(a_, 1e-300):
                    break
                k -= 1
            res[(n, 1)][i] = a_ if k >= 1 else float(M[0])
    line = []
    for n in range(1, nmax + 1):
        d2t, d2o = wq @ res[(n, 0)], wq @ res[(n, 1)]
        line.append(f"n={n}: Taylor {math.sqrt(d2t / beta2[t]):.2e} opt {math.sqrt(d2o / beta2[t]):.2e}")
        if n <= 2:
            mc = z[f"m_maj1x_{n}"][t]
            if True:
                se = z[f"s_maj1x_{n}"][t]
                check(f"t={t} n={n}: quadrature Taylor majorant E[u^2n X] vs MC", abs(d2t - mc) < 4 * se + 1e-3 * mc,
                      f"quad {d2t:.4e} MC {mc:.4e} +- {se:.1e}")
    print(f"t={t} (beta^2 {beta2[t]:.3f}; nodes with reduced order: {(used < nmax).sum()}/{len(rho2)}, lowest |q|^2 ok-order {used[:4].tolist()}):")
    print("   eps_t = majorant/beta:  " + "; ".join(line))
    # conditional profile at n = nmax (optimal): where does delta^2 come from?
    d2 = res[(nmax, 1)] * wq
    cum = np.cumsum(d2[::-1])[::-1] / d2.sum()
    for xc in (16, 26, 40, 60):
        k = np.searchsorted(rho2, xc)
        tail = stats.chi2.sf(xc, 8)
        cut = (d2[:k].sum() + tail * 1.0) / beta2[t]
        print(f"   n={nmax} opt with cutoff |q|^2 <= {xc}: eps {math.sqrt(cut):.2e} (share of delta^2 above cutoff {cum[k] if k < len(cum) else 0:.2f}, tail charge {tail:.1e})")
# Taylor residual majorant E[u^2n X] for n = 3, 4: does the chi_8 quadrature converge (finite) or grow (divergent)?
sr = SameRow(R, 15, kmax=8)
for n in (2, 3, 4):
    vals = []
    for nq in (24, 48, 96, 160):
        rr, ww = chi8_nodes(nq, 1.0)
        vals.append(sum(w * float(node_res(*sr.moments(r2), n, 0)) for r2, w in zip(rr, ww)))
    print(f"t=15 Taylor E[u^{2*n} X] with 24/48/96/160 Laguerre nodes: " + ", ".join(f"{v:.3e}" for v in vals))
    if n >= 3:
        check(f"t=15 n={n}: Taylor-residual majorant grows with quadrature range (moment divergence, finding)", vals[-1] > 10 * vals[0],
              f"{vals[0]:.2e} -> {vals[-1]:.2e}")
# conditional MC check of the optimal-P residual at fixed |q|^2 (t = 3, n = 3, 4)
rng = np.random.default_rng(7)
t = 3
sr = SameRow(R, t, kmax=8)
for r2 in (8.0, 26.0, 50.0):
    M, m = sr.moments(r2)
    L = np.linalg.cholesky(sr.A * r2 / 64 + 1e-15 * np.eye(t + 1))
    for n in (3, 4):
        c = [central_from_raw(M, m, k) for k in range(2 * n + 1)]
        G = np.array([[c[i + j] - 2 * c[i + j + 1] + c[i + j + 2] for j in range(n)] for i in range(n)], dtype=float)
        b = np.array([c[j] - c[j + 1] for j in range(n)], dtype=float)
        x = np.linalg.solve(G, b)
        acc = []
        for _ in range(20):
            g = (L @ rng.standard_normal((t + 1, 100000))).T
            y = np.exp(g) / (t + 1)
            Z = y.sum(1)
            X = np.einsum("nu,uv,nv->n", y, sr.Rp, y)
            v = 1 - Z / m
            e = 1 - sum(x[j] * (1 - v) * v ** j for j in range(n))
            acc.append(np.mean(e * e * X))
        mc, se = np.mean(acc), np.std(acc) / np.sqrt(len(acc))
        q = float(node_res(M, m, n, 1))
        check(f"t=3 |q|^2={r2} n={n}: optimal-P residual (moments) vs conditional MC (2e6)", abs(q - mc) < 4 * se + 1e-9 * float(M[0]),
              f"moments {q:.4e} MC {mc:.4e} +- {se:.1e}")
summary()

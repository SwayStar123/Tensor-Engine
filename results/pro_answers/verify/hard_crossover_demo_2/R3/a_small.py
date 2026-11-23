"""Part A check (i): small V, Zipf unigram, synthetic target-dependence law q(y|v). Compares
 mc      brute Monte Carlo of E[sum c_u D_u^2 / sum D_u^2]/P over batches from the declared law and Gaussian rows
 cond    the theorem applied per batch (Sig = N H N', exact given the batch), averaged over the same batches
 table   Sig(c) = C (K - 1/V) C + C (1 - beta): only (p, beta, K) and the counts c ~ multinomial
 det     the same with c = P p (no count noise)
 limit   P -> inf:  E[D' diag(p) D / D'D], D ~ N(0, diag(p)(K - 1/V)diag(p))
 roe     ratio of expectations; bounds from scalars.
 sign    direct sign-step A^2 (Gaussian inputs, n = 256) backed out to 1/P_eff."""
import math, sys
import numpy as np
from lap import ratio_tokens, ratio_general

def law(V, s, theta, rng):
    p = np.arange(1, V + 1.0) ** -s
    p /= p.sum()
    succ = rng.permutation(V)
    base = rng.dirichlet(np.full(V, 0.3), size=V) * 0.5 + 0.5 * p[None, :]
    q = (1 - theta) * base
    q[np.arange(V), succ] += theta
    return p, q

def run(V, s, theta, P, nb, rows, seed, sign_n=0):
    rng = np.random.default_rng(seed)
    p, q = law(V, s, theta, rng)
    K = q @ q.T
    beta = np.diag(K).copy()
    Kt = K - 1 / V
    H = np.eye(V) - 1 / V
    cdf = np.cumsum(q, 1)
    mc, cond, table, sg = [], [], [], []
    for b in range(nb):
        x = rng.choice(V, P, p=p)
        y = (rng.random(P)[:, None] > cdf[x]).sum(1)
        N = np.zeros((V, V))
        np.add.at(N, (x, y), 1)
        c = N.sum(1)
        g = rng.standard_normal((rows, V))
        D = (g - g.mean(1, keepdims=True)) @ N.T
        mc.append(((D * D * c).sum(1) / (D * D).sum(1)).mean() / P)
        live = c > 0
        cond.append(ratio_tokens((N @ H @ N.T)[np.ix_(live, live)], c[live]) / P)
        Sig = c[:, None] * Kt * c[None, :] + np.diag(c * (1 - beta))
        table.append(ratio_tokens(Sig[np.ix_(live, live)], c[live]) / P)
        if sign_n and b < 40:
            n, m = sign_n, rows
            E = rng.standard_normal((V, n))
            U = np.sign(D @ E)
            UE = U @ E.T
            a2 = ((UE ** 2) * c[None, :]).sum() / (m * P)
            sbar = (c[:, None] * E ** 2).sum() / (P * n)
            sg.append((a2 / (n * sbar) - 1) / ((2 / math.pi) * (n - 1)))
    f = lambda v: (np.mean(v), np.std(v, ddof=1) / math.sqrt(len(v)))
    c0 = P * p
    det = ratio_tokens(c0[:, None] * Kt * c0[None, :] + np.diag(c0 * (1 - beta)), c0) / P
    lim = ratio_tokens(p[:, None] * Kt * p[None, :], p)
    e1, e2, e3 = P * p, P * p + P * (P - 1) * p ** 2, P * p + 3 * P * (P - 1) * p ** 2 + P * (P - 1) * (P - 2) * p ** 3
    gg = beta - 1 / V
    roe = (e3 * gg + e2 * (1 - beta)).sum() / (P * (e2 * gg + e1 * (1 - beta)).sum())
    Sd = c0[:, None] * Kt * c0[None, :] + np.diag(c0 * (1 - beta))
    EN, ED, END = (c0 * np.diag(Sd)).sum(), np.trace(Sd), (c0 * np.diag(Sd)).sum() * np.trace(Sd) + 2 * (c0[:, None] * Sd ** 2).sum()
    print(f"V={V} zipf={s} theta={theta} P={P}: b1={p@beta:.4f} pi2={(p**2).sum():.4f}")
    for name, v in (("mc", mc), ("cond", cond), ("table", table)) + ((("sign", sg),) if sg else ()):
        m, se = f(v)
        print(f"   {name:6s} 1/P_eff {m:.5f} +- {se:.5f}   P_eff {1/m:8.3f}")
    d = np.array(mc) - np.array(cond)
    print(f"   mc - cond paired: {d.mean():+.5f} +- {d.std(ddof=1)/math.sqrt(nb):.5f}")
    d = np.array(table) - np.array(cond)
    print(f"   table - cond paired: {d.mean():+.5f} +- {d.std(ddof=1)/math.sqrt(nb):.5f}  (relative {d.mean()/np.mean(cond):+.3%})")
    print(f"   det c=Pp {det:.5f} (P_eff {1/det:.3f})  limit {lim:.5f} (P_eff {1/lim:.3f})  roe {roe:.5f} (P_eff {1/roe:.3f})")
    print(f"   scalar bounds on 1/P_eff (c=Pp): >= EN^2/(P E[ND]) = {EN**2/(P*END):.5f};  <= c_max/P = {c0.max()/P:.5f}; roe(det) {EN/(P*ED):.5f}")

if __name__ == "__main__":
    # dense general-pair check of the theorem itself (random S, Gamma, K = 12)
    rng = np.random.default_rng(0)
    A = rng.standard_normal((12, 5)); S = A @ A.T
    Bm = rng.standard_normal((12, 12)); G = Bm @ Bm.T / 12
    L = np.linalg.cholesky(G)
    d = rng.standard_normal((2_000_000, 12)) @ L.T
    r = ((d @ S) ** 2).sum(1) / np.einsum('ij,ij->i', d @ S, d)
    print(f"theorem, random pair K=12 rank-5 S: quadrature {ratio_general(S, G):.5f}  MC {r.mean():.5f} +- {r.std()/math.sqrt(len(r)):.5f}")
    # P300 #9's commuting counterexample is reproduced by the same routine
    print(f"2x2 rho=1/2, Gamma=I: {ratio_general(np.array([[1,.5],[.5,1.]]), np.eye(2))/2:.6f} (P300: 0.566987)")
    run(64, 1.1, 0.5, 256, 400, 64, 1, sign_n=256)
    run(64, 1.1, 0.5, 4096, 300, 64, 2, sign_n=256)
    run(64, 1.1, 0.0, 1024, 300, 64, 3)
    run(256, 1.0, 0.3, 1024, 200, 64, 4)
    run(256, 1.0, 0.3, 65536, 60, 64, 5)

"""Referee check of T1/T2: E||J sign(J^T E X) X^T||_F^2 vs m n Ta + m n(n-1) Tb + m(m-1) n Tc + m(m-1)n(n-1) Td.
Own code. Also: the H-weighted version (loss Hessian diag(pi)-pi pi^T per position) and V_eff under Zipf targets."""
import math, sys
import numpy as np
C = 2/math.pi

def make(V, P, case, rng):
    if case == "iso_distinct":
        S = np.eye(P); lam = np.ones(V); y = rng.integers(0, V, P); probs = np.full(V, 1/V)
    elif case == "shared_collide":          # collisions from 24 input tokens + shared direction 0.3
        tok = rng.integers(0, 24, P); S = 0.7*(tok[:,None]==tok[None,:]) + 0.3; lam = np.ones(V)
        y = rng.integers(0, V, P); probs = np.full(V, 1/V)
    elif case == "aniso":
        tok = rng.integers(0, 32, P); S = (tok[:,None]==tok[None,:]).astype(float)
        lam = np.exp(1.0*rng.standard_normal(V)); lam /= lam.mean(); y = rng.integers(0, V, P); probs = np.full(V, 1/V)
    elif case == "zipf_iso":                # heavy-tailed e: targets Zipf(1), softmax = unigram (e = pi - onehot)
        k = np.arange(1, V+1); probs = 1/k; probs /= probs.sum()
        tok = rng.integers(0, 32, P); S = (tok[:,None]==tok[None,:]).astype(float); lam = np.ones(V)
        y = rng.choice(V, P, p=probs)
    E = np.tile(probs[:,None], (1, P)); E[y, np.arange(P)] -= 1.0
    return S, lam, E, probs

def terms(S, lam, E, H, ns, rng):
    """Ta..Td in metric H (H=None: Frobenius), by independent sampling of one J column / one xi column."""
    V, P = E.shape
    Hm = np.eye(V) if H is None else H
    L = np.linalg.cholesky(S + 1e-10*np.eye(P))
    Ta = np.sum(lam*np.diag(Hm)) * np.trace(S)
    M = E @ S @ E.T
    J = rng.standard_normal((ns, V))*np.sqrt(lam)
    a = J @ E                                  # E^T J, (ns, P)
    Sa = a @ S
    JHJ = np.einsum("iv,vw,iw->i", J, Hm, J)
    Tb = C*np.mean(JHJ*(Sa**2).sum(1)/np.einsum("ip,ip->i", a, Sa))
    xi = rng.standard_normal((ns, P)) @ L.T
    t = xi @ E.T                               # (ns, V)
    Lt = t*lam
    q = (t*Lt).sum(1)
    LtH = Lt @ Hm
    Tc = C*np.mean((xi**2).sum(1)*(LtH*Lt).sum(1)/q)
    mean = np.einsum("sv,sp->vp", Lt/np.sqrt(q)[:,None], xi)/ns   # E[Lam t xi^T / sqrt(t'Lam t)]
    Td = C*np.trace(mean.T @ Hm @ mean)
    # bias of the plug-in ||mean||^2: subtract variance/ns (unbiased)
    return Ta, Tb, Tc, Td

def mc(S, lam, E, H, m, n, reps, rng):
    V, P = E.shape; L = np.linalg.cholesky(S + 1e-10*np.eye(P)); out = []
    for _ in range(reps):
        J = rng.standard_normal((V, m))*np.sqrt(lam)[:,None]; X = L @ rng.standard_normal((P, n))
        D = J @ np.sign(J.T @ E @ X) @ X.T     # V x P
        out.append(np.sum(D*D) if H is None else np.einsum("vp,vw,wp->", D, H, D))
    out = np.array(out); return out.mean(), out.std(ddof=1)/math.sqrt(reps)

if __name__ == "__main__":
    rng = np.random.default_rng(12345)
    V, P = 128, 64
    for case in ("iso_distinct", "shared_collide", "aniso", "zipf_iso"):
        S, lam, E, probs = make(V, P, case, rng)
        metrics = [("F", None)]
        if case == "zipf_iso":
            metrics.append(("H(pi)", np.diag(probs) - np.outer(probs, probs)))
        for mname, H in metrics:
            Ta, Tb, Tc, Td = terms(S, lam, E, H, 300000, rng)
            Pj, Ve, Qe = C*Ta/Tb, C*Ta/Tc, C*Ta/Td
            extra = ""
            if H is None and np.allclose(lam, 1):
                extra = f" | Tc closed c*trS = {C*np.trace(S):.4f} vs sampled {Tc:.4f}"
            print(f"\n## {case} metric {mname}: P^J {Pj:.2f}  V_eff {Ve:.2f}  Q_eff {Qe:.1f}  P^J*V_eff {Pj*Ve:.1f}{extra}")
            if case == "zipf_iso":
                print(f"   1/sum pi^2 = {1/np.sum(probs**2):.1f}; V = {V}")
            for m, n in ((8, 8), (32, 128), (128, 32), (128, 128)):
                got, se = mc(S, lam, E, H, m, n, 300, rng)
                law = m*n*Ta + m*n*(n-1)*Tb + m*(m-1)*n*Tc + m*(m-1)*n*(n-1)*Td
                print(f"m {m:4d} n {n:4d}: MC/(mnTa) {got/(m*n*Ta):9.4f} ± {se/(m*n*Ta):.4f}   law {law/(m*n*Ta):9.4f}   z {(got-law)/se:+.2f}")

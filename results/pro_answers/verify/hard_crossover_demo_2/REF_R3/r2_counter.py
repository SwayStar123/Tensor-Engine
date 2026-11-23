"""Referee: equal per-token beta_v, different estimand. Hidden-row estimand: d_p = g_{y_p} - mean(g), g~N(0,I_V);
D_u = sum_{p: x_p=u} d_p; ratio = sum c_u D_u^2 / sum D_u^2; 1/P_eff = E[ratio]/P."""
import numpy as np, math, warnings
warnings.filterwarnings('ignore')
from r1_a1_lib import exact
V, th = 64, 0.3
p = np.arange(1, V+1.0)**-1.1; p /= p.sum()
rng = np.random.default_rng(2024)
perm = rng.permutation(V)
qA = np.full((V, V), (1-th)/V); qA[np.arange(V), perm] += th
qB = np.full((V, V), (1-th)/V); qB[:, 7] += th
H = np.eye(V) - 1.0/V
for name, q in (("A distinct successors", qA), ("B shared successor", qB)):
    beta = (q*q).sum(1)
    # P->inf limit: D ~ N(0, Sig), Sig = diag(p) q H q' diag(p) (exact cov of D/P given c=Pp, dropping O(1/P) noise)
    Sig = (p[:, None]*q) @ H @ (q.T*p[None, :])
    lim = exact(np.diag(p), Sig)[0]  # E[D'diag(p)D/D'D]? need ratio form: use S=diag(sqrt p)?? see below
    # ratio sum p D^2 / sum D^2 with D~N(0,Sig): this is E[x'Cx/x'x]; use eig route directly by MC to be safe
    L = np.linalg.cholesky(Sig + 1e-15*np.eye(V))
    z = rng.standard_normal((200000, V)) @ L.T
    limmc = ((z*z*p).sum(1)/(z*z).sum(1)).mean()
    roe = (p**3*(beta-1/V)).sum()/(p**2*(beta-1/V)).sum()
    out = []
    for P in (65536,):
        r = []
        for b in range(400):
            c = rng.multinomial(P, p)
            N = np.array([rng.multinomial(c[u], q[u]) for u in range(V)], float)
            g = rng.standard_normal((32, V)); g -= g.mean(1, keepdims=True)
            D = g @ N.T
            r.append(((D*D*c).sum(1)/(D*D).sum(1)).mean()/P)
        r = np.array(r)
        print(f"{name}: beta range [{beta.min():.6f},{beta.max():.6f}]  P={P} MC 1/P_eff {r.mean():.5f} +- {r.std(ddof=1)/math.sqrt(len(r)):.5f} (P_eff {1/r.mean():.2f})  P->inf limit MC {limmc:.5f} (P_eff {1/limmc:.2f})  roe P_eff {1/roe:.2f}")

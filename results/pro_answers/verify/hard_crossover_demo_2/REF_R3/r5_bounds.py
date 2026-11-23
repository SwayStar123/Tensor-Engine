"""Referee: A4 scalar bounds. (i) C-S lower bound E[N/D] >= (EN)^2/E[ND], E[ND]=tr(CS)trS+2tr(CS^2), on table form.
(ii) upper bound p_max: valid for c=Pp table form; test on sampled counts. (iii) roe vs exact, both directions?"""
import numpy as np, math, warnings
warnings.filterwarnings('ignore')
from r1_a1_lib import exact
rng = np.random.default_rng(99)
def table(p, q, P):
    V = len(p); c = P*p; K = q@q.T; beta = np.diag(K)
    return c, c[:, None]*(K-1/V)*c[None, :] + np.diag(c*(1-beta))
def ratio_exact(Sig, c):
    Sig = Sig/np.trace(Sig)
    w, U = np.linalg.eigh(Sig); w = np.maximum(w, 0)
    R = U*np.sqrt(w)  # D = R z
    # E[z'R'CRz / z'R'Rz]: generalised; use A1 with S = I? write D'CD/D'D = d'S^2d/d'Sd with ... use MC-free route:
    # equivalently E[D'CD/D'D], D~N(0,Sig): integral int det(I+2t Sig)^-1/2 tr(C Sig (I+2t Sig)^-1) dt
    a = w*((U*U).T@c)
    from scipy.integrate import quad
    f = lambda u: (lambda t: np.prod((1+2*t*w)**-0.5)*(a/(1+2*t*w)).sum())(u/(1-u))/(1-u)**2
    return quad(f, 0, 1, limit=400)[0]
# (i) C-S bound + E[ND] formula check by MC on a random table
V = 40; p = rng.dirichlet(np.ones(V)*0.3); q = rng.dirichlet(np.ones(V)*0.2, V)
c, Sig = table(p, q, 2000.0); C = np.diag(c)
L = np.linalg.cholesky(Sig + 1e-9*np.eye(V)); D = rng.standard_normal((400000, V))@L.T
N_, D_ = (D*D*c).sum(1), (D*D).sum(1)
END = np.trace(C@Sig)*np.trace(Sig) + 2*np.trace(C@Sig@Sig)
print(f"E[ND] formula {END:.6e}  MC {np.mean(N_*D_):.6e} +- {np.std(N_*D_)/math.sqrt(len(N_)):.1e}")
ex = ratio_exact(Sig, c)
print(f"1/P_eff exact {ex/2000:.5f}  MC {np.mean(N_/D_)/2000:.5f}  C-S lower {np.trace(C@Sig)**2/END/2000:.5f}  p_max {p.max():.5f}")
# (ii) sampled counts, uniform p, deterministic successors (beta=1): E[ratio]/P vs p_max
V, P = 64, 64
p = np.ones(V)/V; perm = rng.permutation(V); q = np.eye(V)[perm]
r = []
for b in range(4000):
    x = rng.choice(V, P, p=p); y = perm[x]
    Nm = np.zeros((V, V)); np.add.at(Nm, (x, y), 1); cc = Nm.sum(1)
    g = rng.standard_normal((8, V)); g -= g.mean(1, keepdims=True)
    Dd = g@Nm.T
    r.append(((Dd*Dd*cc).sum(1)/(Dd*Dd).sum(1)).mean()/P)
print(f"sampled counts V=64 P=64 beta=1: 1/P_eff {np.mean(r):.5f} +- {np.std(r)/math.sqrt(len(r)):.5f}  vs p_max {p.max():.5f}  (bound violated if larger)")
# (iii) roe = sum p^3 g / sum p^2 g, g = beta-1/V, against exact table form at large P: search both signs
lo = hi = 0
ex_lo = ex_hi = None
for trial in range(300):
    V = 20; p = rng.dirichlet(np.ones(V)*rng.uniform(0.2, 2)); q = rng.dirichlet(np.ones(V)*rng.uniform(0.05, 2), V)
    if trial % 3 == 0:  # rare tokens share a successor, frequent ones distinct
        o = np.argsort(p); q[o[:V//2]] = 0.1/V; q[o[:V//2], 0] += 0.9
    K = q@q.T; beta = np.diag(K); gg = beta-1/V
    roe = (p**3*gg).sum()/(p**2*gg).sum()
    c, Sig = table(p, q, 1e6)
    e = ratio_exact(Sig, c)/1e6
    if e > roe*1.01: hi += 1; ex_hi = ex_hi or (e, roe)
    if e < roe*0.99: lo += 1; ex_lo = ex_lo or (e, roe)
print(f"roe vs exact (P=1e6 table form), 300 random laws: exact>roe by >1%: {hi} (e.g. {ex_hi}); exact<roe by >1%: {lo} (e.g. {ex_lo})")

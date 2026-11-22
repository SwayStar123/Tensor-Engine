"""B: Monte Carlo for sbar := E sign(sum_i chi_i relu(zeta_i)), zeta ~ N(0, rho0) (sigma1 drops out), and for
g(d) := E sign(sum_i d_i relu(zeta_i)) on the span of a vector read. numpy only."""
import numpy as np
rng = np.random.default_rng(0)
def relus(rho, M):
    g = rng.standard_normal((M // 2, len(rho))); g = np.concatenate([g, -g])
    return np.maximum(g @ np.linalg.cholesky(rho + 1e-12 * np.eye(len(rho))).T, 0)
exch = lambda S, r: r + (1 - r) * np.eye(S)
M = 4_000_000
print(f"standard error of each sbar below: {1/np.sqrt(M):.4f}")
R3e, R3i, R2e = relus(exch(3, .3), M), relus(np.eye(3), M), relus(exch(2, .3), M)
for name, R, chi in (("S=3 exch .3, chi=(1,-.2992,-.2992)", R3e, (1, -.2992, -.2992)), ("S=3 iid, chi=(2,-1,-1)", R3i, (2, -1, -1)),
                     ("S=3 exch .3, chi=(2,-1,-1)", R3e, (2, -1, -1)), ("S=2 exch .3, chi=(1,-1)", R2e, (1, -1)),
                     ("S=2 exch .3, chi=(1,-.3)", R2e, (1, -.3)), ("S=2 exch .3, chi=(1,1)", R2e, (1, 1)),
                     ("S=3 exch .3, chi=(1,1,1)", R3e, (1, 1, 1))):
    chi = np.array(chi, float)
    print(f"{name}: sbar = {np.sign(R @ chi).mean():+.4f}, mean chi = {chi.mean():+.4f}")
lo, hi = 0.0, 1.0                                 # root b of sbar(1,-b,-b) = 0, common random numbers
for _ in range(30):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if np.sign(R3e @ np.array([1, -mid, -mid])).mean() > 0 else (lo, mid)
print(f"root of sbar(1,-b,-b), S=3 exch .3: b = {lo:.4f} (mean chi = {(1-2*lo)/3:+.4f})")
for r in (0.0, .6):
    Rr = relus(exch(3, r), M); lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.sign(Rr @ np.array([1, -mid, -mid])).mean() > 0 else (lo, mid)
    print(f"   same root at kernel correlation {r}: b = {lo:.4f}")
print("generic chi (iid N(0,1) entries, iid positions), 200 draws, 20000 samples each (se .007): median |sbar|, fraction |sbar| < .05")
for S in (8, 64, 512):
    R = relus(np.eye(S), 20_000); chis = rng.standard_normal((200, S))
    sb = np.abs(np.sign(R @ chis.T).mean(0))
    print(f"   S={S}: median {np.median(sb):.3f}, 10% quantile {np.quantile(sb,.1):.3f}, fraction < .05: {(sb < .05).mean():.3f}")
print("vector read: g(d) on the read's span (S=4, exch .3), 1e6 samples per d (se .001)")
R4 = relus(exch(4, .3), 1_000_000)
B = np.array([[1, -1, 0, 0], [0, 0, 1, -1]], float)
gs = [np.sign(R4 @ (rng.standard_normal(2) @ B)).mean() for _ in range(20)]
print(f"   span{{(1,-1,0,0),(0,0,1,-1)}}: max |g(d)| over 20 d = {np.max(np.abs(gs)):.4f}  (g = 0 identically: swap 1<->2 and 3<->4)")
R4s = R4[:50_000]
def Eg2(C, nd=2000):                              # d = C r, r ~ N(0, I); E g(d)^2 with the 1/M bias removed
    d = rng.standard_normal((nd, C.shape[1])) @ C.T
    g = np.sign(R4s @ d.T).mean(0)
    return (g ** 2).mean() - 1 / len(R4s)
print(f"   same span, E_d g(d)^2 = {Eg2(B.T):+.5f}")
for t in range(3):
    C = rng.standard_normal((4, 2))
    print(f"   random rank-2 span #{t}: E_d g(d)^2 = {Eg2(C):.4f}")
V = 6; y = [0, 1, 0, 2]
chi = np.full((4, V), 1 / V); chi[np.arange(4), y] -= 1
print(f"   softmax cross-entropy at zero logits, V=6, targets {y} (columns of unused outputs are positive): rank {np.linalg.matrix_rank(chi)}, E_d g(d)^2 = {Eg2(chi):.4f}")
chi2 = np.full((4, 2), .5); chi2[np.arange(4), [0, 1, 0, 1]] -= 1
print(f"   V=2, targets (0,1,0,1) (rank 1, d ~ (1,-1,1,-1)): E_d g(d)^2 = {Eg2(chi2):+.5f}")

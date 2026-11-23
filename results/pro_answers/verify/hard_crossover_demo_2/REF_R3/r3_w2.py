"""Referee: w2 law B2 on a synthetic collision batch vs direct sign-step MC of A^2 = nD + n(n-1)C.
x_{u,j} = silu(a) b, a,b ~ N(0,1/3) iid over tokens u and coordinates j; G = Dm X (rows x n); U = sign G;
A^2 = mean_{p,i} (U_i . x_p)^2 averaged over X; P_eff = (2/pi) D / C."""
import numpy as np, math
from scipy.integrate import quad
rng = np.random.default_rng(31337)
sa = math.sqrt(1/3); sb = math.sqrt(1/3)
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(160); gh_w = gh_w/gh_w.sum()
s_nodes = (sa*gh_x)/(1+np.exp(-sa*gh_x))        # silu(a)
Es2 = (gh_w*s_nodes**2).sum(); Es4 = (gh_w*s_nodes**4).sum(); Eabs = (gh_w*np.abs(s_nodes)).sum()
print(f"E s^2 {Es2:.5f}  kurtosis of x {3*Es4/Es2**2:.3f}  single-token factor (E|s|)^2/Es^2 {Eabs**2/Es2:.4f}")
phi = lambda z: (gh_w*np.exp(-z*s_nodes**2)).sum()
psi = lambda z: (gh_w*s_nodes**2*np.exp(-z*s_nodes**2)).sum()
def I_w(Dv):
    """I_w = E_s[s_w^2 / sqrt(sum_v D_v^2 s_v^2)] for each w, by 1/sqrt(X) = pi^-1/2 int t^-1/2 e^{-tX} dt."""
    D2 = Dv**2/ (Dv**2).sum()
    def logPhi(t): return sum(math.log(phi(t*d)) for d in D2)
    out = []
    for w in range(len(Dv)):
        f = lambda u: (lambda t: t**-0.5*psi(t*D2[w])/phi(t*D2[w])*math.exp(logPhi(t)))(u/(1-u))/(1-u)**2
        out.append(quad(f, 0, 1, limit=300)[0]/math.sqrt(math.pi)/math.sqrt((Dv**2).sum()))
    return np.array(out)
def sample_X(V, n):
    a = sa*rng.standard_normal((V, n)); b = sb*rng.standard_normal((V, n))
    return a/(1+np.exp(-a))*b
def direct(Dm, c, n, draws, X_of=None):
    P = c.sum(); Dx = sb**2*Es2; acc = []
    for _ in range(draws):
        X = sample_X(Dm.shape[1], n)
        Dmd = Dm(X) if callable(Dm) else Dm
        U = np.sign(Dmd@X)
        A2 = ((U@X.T)**2*c).sum(1)/P          # per row
        acc.append(A2.mean())
    acc = np.array(acc); m, se = acc.mean(), acc.std(ddof=1)/math.sqrt(draws)
    C = (m-n*Dx)/(n*(n-1)); Cse = se/(n*(n-1))
    inv = C/((2/math.pi)*Dx)
    return inv, Cse/((2/math.pi)*Dx)
# batch: Zipf tokens, bigram targets
V, P, R, n = 24, 240, 48, 96
p = np.arange(1, V+1.0)**-1.1; p /= p.sum()
q = rng.dirichlet(np.ones(V)*0.3, V)
x = rng.choice(V, P, p=p); y = np.array([rng.choice(V, p=q[u]) for u in x])
c = np.bincount(x, minlength=V).astype(float)
g = rng.standard_normal((R, V)); g -= g.mean(1, keepdims=True)
d = g[:, y]                                   # rows x P cotangents
Z = np.zeros((P, V)); Z[np.arange(P), x] = 1
Dm = d@Z                                      # rows x V token sums D_w
law = np.mean([(c*Dm[i]**2*I_w(Dm[i])**2).sum()/(P*Es2) for i in range(R)])
gauss = np.mean([(c*Dm[i]**2).sum()/((Dm[i]**2).sum()*P) for i in range(R)])
inv, se = direct(Dm, c, n, 1500)
print(f"collision batch V={V} P={P} rows={R} n={n}: law 1/P_eff {law:.5f} (P_eff {1/law:.2f})  direct sign MC {inv:.5f} +- {se:.5f} (P_eff {1/inv:.2f})  z {(law-inv)/se:+.2f}  Gaussian estimand P_eff {1/gauss:.2f}")
n2 = 24
inv2, se2 = direct(Dm, c, n2, 6000)
print(f"same batch n={n2}: direct {inv2:.5f} +- {se2:.5f}  z {(law-inv2)/se2:+.2f}  (law has no n)")
# single dominant token: c concentrated, D dominated by one token
Dd = np.zeros((1, V)); Dd[0, 0] = 10.0; Dd[0, 1:] = 0.01*rng.standard_normal(V-1)
lawd = (c*Dd[0]**2*I_w(Dd[0])**2).sum()/(P*Es2); gd = (c*Dd[0]**2).sum()/((Dd[0]**2).sum()*P)
print(f"dominant token: law/Gaussian = {lawd/gd:.4f} (claimed limit 0.532)")
# premise break: cotangent depends on the coordinates (d_p,i += kappa * x_p . r_i / sqrt(n))
r = rng.standard_normal((R, n))
for kappa in (0.5, 2.0):
    def Dm_dep(X, kappa=kappa):
        return Dm + kappa*(r@X.T)/math.sqrt(n)*c[None, :]    # token sums of the extra term
    # law on realised d is ill-defined per draw; evaluate law at the mean realised Dm over draws (fixed X-average)
    Xs = [sample_X(V, n) for _ in range(20)]
    lawk = np.mean([np.mean([(c*Dq**2*I_w(Dq)**2).sum()/(P*Es2) for Dq in Dm_dep(X)[:8]]) for X in Xs[:4]])
    invk, sek = direct(Dm_dep, c, n, 1500)
    print(f"cotangent dependent on coordinates kappa={kappa}: law on realised d {lawk:.5f}  direct {invk:.5f} +- {sek:.5f}  ratio direct/law {invk/lawk:.2f}")

"""P92 §7-§8, §13.2: the 2x2 traceless-symmetric family Sigma = kappa P_S + P_T (eps = eps0 sqrt(2 kappa + 2)).
j_T, j_S by 2-D quadrature of (7.3) (polar form), cross-checked by Stein Monte Carlo of the executed map; crossings in
kappa at eps0 = 0 and 0.5; the sign set over (kappa, eps0); Lambda(eps0) of (8.1) and its sign changes."""
import numpy as np
from scipy import integrate, optimize
from ns import phi, q, dq

rng = np.random.default_rng(925)


def composite(a, b, panels, nodes):
    x, w = np.polynomial.legendre.leggauss(nodes)
    e = np.linspace(a, b, panels + 1)
    h = np.diff(e)[:, None] / 2
    return ((x + 1) * h + e[:-1, None]).ravel(), (w * h).ravel()


FINE = composite(0, 12, 24, 24), composite(0, np.pi / 2, 800, 16)    # resolves q's features near 0 at large kappa
COARSE = composite(0, 12, 12, 16), composite(0, np.pi / 2, 200, 16)  # sign map only: |error| ~ 3e-5 near eps0 = 0


def j_ST(kappa, eps0, grid=FINE):
    """u = sqrt(kappa) R sin th, v = R cos th, R ~ chi_4 law of the standardised Gaussian, split-angle density
    2 sin cos. Returns (j_S, j_T) of (7.3)."""
    (R, wR), (TH, wT) = grid
    r_, th = np.meshgrid(R, TH, indexing="ij")
    u, v = np.sqrt(kappa) * r_ * np.sin(th), r_ * np.cos(th)
    rr = np.hypot(u, v)
    eps = eps0 * np.sqrt(2 * kappa + 2)
    tp, tm = (v + u) / (np.sqrt(2) * (rr + eps)), (v - u) / (np.sqrt(2) * (rr + eps))
    Bv, Cv = (q(tp) - q(tm)) / np.sqrt(2), (q(tp) + q(tm)) / np.sqrt(2)
    dens = 0.5 * r_ ** 3 * np.exp(-r_ ** 2 / 2) * 2 * np.sin(th) * np.cos(th)
    W = np.outer(wR, wT) * dens
    return (W * u * Bv).sum() / (2 * kappa), (W * v * Cv).sum() / 2


S = np.array([[1, 0, 0, -1], [0, 1, 1, 0]]) / np.sqrt(2)          # traceless symmetric
T = np.array([[1, 0, 0, 1], [0, 1, -1, 0]]) / np.sqrt(2)


def stein(kappa, eps0, N=4_000_000):
    out = []
    for _ in range(N // 500_000):
        zs, zt = rng.standard_normal((500_000, 2)), rng.standard_normal((500_000, 2))
        g = (np.sqrt(kappa) * zs @ S + zt @ T).reshape(-1, 2, 2)
        f = phi(g, eps0 * np.sqrt(2 * kappa + 2)).reshape(-1, 4)
        out.append(((zt @ T) * f).sum(1) / 2)
    x = np.concatenate(out)
    return x.mean(), x.std() / np.sqrt(len(x))


for kappa, e0 in ((25, 0.5), (1000, 0.0), (1000, 0.4), (5, 1.0)):
    jS, jT = j_ST(kappa, e0)
    m, se = stein(kappa, e0)
    print(f"kappa={kappa} eps0={e0}: quadrature j_T={jT:+.6f} j_S={jS:+.6f}; Stein j_T={m:+.6f}+-{se:.6f}")
    assert abs(m - jT) < 5 * se + 1e-4



def jT_1d(k):          # §7.4's half-angle form at eps0 = 0
    def f(t):
        Ak = (1 - t * t) ** 2 + 4 * t * t / k
        return t * (1 - t * t) ** 2 * (1 + t * t) / Ak ** 2.5 * (q((1 - t * t + 2 * t) / (np.sqrt(2) * (1 + t * t)))
                                                               + q((1 - t * t - 2 * t) / (np.sqrt(2) * (1 + t * t))))
    e = np.linspace(0, 1, 2001)
    return 3 * np.sqrt(np.pi) / k * sum(integrate.quad(f, a, b, epsabs=1e-15, epsrel=1e-12)[0] for a, b in zip(e[:-1], e[1:]))


for k in (845, 846):
    i1 = jT_1d(k) * k / (3 * np.sqrt(np.pi))
    print(f"int f_{k} = {i1:+.10f}; 2-D quadrature j_T = {j_ST(k, 0)[1]:+.3e}, 1-D j_T = {jT_1d(k):+.3e}")
assert 2210678483e-12 <= jT_1d(845) * 845 / (3 * np.sqrt(np.pi)) <= 2232182467e-12
assert -1644914214e-12 <= jT_1d(846) * 846 / (3 * np.sqrt(np.pi)) <= -1623451042e-12
k0 = optimize.brentq(jT_1d, 840, 850, xtol=1e-7)
k5 = optimize.brentq(lambda k: j_ST(k, 0.5)[1], 10, 40, xtol=1e-6)
print(f"crossing at eps0=0: kappa* = {k0:.4f} (claim 845.576); at eps0=0.5: {k5:.3f} (claim ~19.65)")
assert 845 < k0 < 846

ks = np.unique(np.round(np.logspace(0, 4, 21), 3))
es = np.concatenate([[0], np.logspace(-2, np.log10(400), 20)])
vals = np.array([[j_ST(k, e, COARSE) for e in es] for k in ks])
sgn = np.sign(vals[..., 1])
jS_min = vals[..., 0].min()
print(f"min j_S over a grid = {jS_min:+.3e} (7.4 claims > 0)")
assert jS_min > 0
print("sign of j_T over (kappa rows, eps0 cols); '-' = indefinite")
print("eps0 columns:", " ".join(f"{e:.3g}" for e in es))
for i in range(len(ks)):
    print(f"k={ks[i]:>8.1f} " + "".join("+" if s > 0 else "-" for s in sgn[i]))
neg = [(ks[i], es[j]) for i, j in zip(*np.where(sgn < 0))]
print("smallest kappa with an indefinite J at some eps0:", min(n[0] for n in neg))


def Lam(e0):           # (8.1), Sigma = P_S / 2
    f = lambda r: r * np.exp(-r * r / 2) / (r + np.sqrt(2) * e0) * dq(np.array(r / (np.sqrt(2) * (r + np.sqrt(2) * e0))))
    return np.sqrt(2) * integrate.quad(f, 0, 10, limit=500, epsabs=1e-14)[0]


claims = {0.5: (-0.771008883342, -0.771006688665), 1: (0.464933630354, 0.464936044431),
          50: (-0.006875323215, -0.006871747485), 60: (-0.013803632301, -0.013800236742)}
for e0, (lo, hi) in claims.items():
    v = Lam(e0)
    print(f"Lambda({e0}) = {v:+.12f}; claimed enclosure [{lo}, {hi}]")
    assert lo <= v <= hi
grid = np.concatenate([np.linspace(0.001, 5, 2000), np.linspace(5, 1000, 4000)])
L = np.array([Lam(e) for e in grid])
ch = grid[1:][np.sign(L[1:]) != np.sign(L[:-1])]
print("sign changes of Lambda(eps0) on (0, 1000]:", np.round(ch, 3), "; last sign", np.sign(L[-1]))

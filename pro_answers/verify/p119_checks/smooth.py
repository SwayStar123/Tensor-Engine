"""P119 §6.1-6.3: Gaussian-smoothing derivative bound (6.1), RMS-normalised covariance bound (6.2), chain-rule constants
(6.3)-(6.4), integrand bounds (6.5), GDN scan bounds (6.6)-(6.7), the decay-gate counterexample (6.8), importance
weights (6.9)-(6.10) and E_q w^2 = (2/sqrt3)^D."""
import math
import numpy as np
import torch
from scipy import integrate, stats
from common import check, summary

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(1190)
a = {k: math.sqrt(math.factorial(2 * k)) / 2 ** k for k in (1, 2, 3)}
check("a_k values", abs(a[1] - 1 / math.sqrt(2)) < 1e-15 and abs(a[2] - math.sqrt(1.5)) < 1e-15
      and abs(a[3] - 3 * math.sqrt(5) / 2) < 1e-14, f"{a}")


def whit(S, X):
    w, V = np.linalg.eigh(S)
    Si = V @ np.diag(w ** -0.5) @ V.T
    return np.linalg.norm(Si @ X @ Si)


# (6.1) score L2 norm: ||d^k phi/phi [H1..Hk]||_2 <= sqrt((2k)!)/2^k prod ||Sigma^-1/2 H Sigma^-1/2||_F (exact GH, d=3)
def score_terms(Y, Hs):
    """d^k/dt1..dtk log-density ratio of N(0, I + sum t_i H_i) at t=0, k<=2, whitened coordinates."""
    def q(H):
        return 0.5 * (np.einsum("ni,ij,nj->n", Y, H, Y) - np.trace(H))
    if len(Hs) == 1:
        return q(Hs[0])
    H1, H2 = Hs
    return q(H1) * q(H2) - np.einsum("ni,ij,nj->n", Y, (H1 @ H2 + H2 @ H1) / 2, Y) + 0.5 * np.trace(H1 @ H2)


gx, gw = np.polynomial.hermite_e.hermegauss(6)          # exact for the degree-8 squared scores
Y = np.array(np.meshgrid(gx, gx, gx, indexing="ij")).reshape(3, -1).T
WY = np.prod(np.array(np.meshgrid(gw, gw, gw, indexing="ij")).reshape(3, -1).T, 1) / math.sqrt(2 * math.pi) ** 3
worst = {1: 0, 2: 0}
for _ in range(40):
    Hs = [(lambda M: (M + M.T) / 2)(rng.standard_normal((3, 3))) for _ in range(2)]
    if _ % 4 == 0:
        v = rng.standard_normal(3)
        Hs = [np.outer(v, v)] * 2                   # rank-one equal directions: the 1-D extremal case
    for k in (1, 2):
        s = score_terms(Y, Hs[:k])
        ratio = np.sqrt(np.sum(WY * s ** 2)) / (a[k] * np.prod([np.linalg.norm(H) for H in Hs[:k]]))
        worst[k] = max(worst[k], ratio)
check("(6.1) score norm <= a_k prod ||H||_F (k=1,2)", max(worst.values()) <= 1 + 1e-9,
      f"max ratio k=1 {worst[1]:.4f}, k=2 {worst[2]:.4f} (1 = attained by rank-one H)")
# check score_terms is the true second derivative of the density (finite differences on log-density ratio)
H1, H2 = [(lambda M: (M + M.T) / 4)(rng.standard_normal((3, 3))) for _ in range(2)]
y = rng.standard_normal((5, 3))
dens = lambda S: stats.multivariate_normal(np.zeros(3), S).pdf(y)
h = 1e-4
fd = (dens(np.eye(3) + h * H1 + h * H2) - dens(np.eye(3) + h * H1 - h * H2) - dens(np.eye(3) - h * H1 + h * H2)
      + dens(np.eye(3) - h * H1 - h * H2)) / (4 * h * h) / dens(np.eye(3))
check("score_terms = density 2nd derivative (FD)", np.max(np.abs(fd - score_terms(y, [H1, H2]))) < 1e-5,
      f"max diff {np.max(np.abs(fd - score_terms(y, [H1, H2]))):.1e}")

# (6.1) on a discontinuous clamp integrand: F(Sigma)=P(X1>0.3, X2<X1) (exact bivariate normal CDF), D^2 F by FD
def Fclamp(S):
    # X1 > 0.3 and X2 - X1 < 0: (X1, X2-X1) Gaussian; P = P(U > 0.3, W < 0)
    M = np.array([[1, 0], [-1, 1]])
    Sw = M @ S @ M.T
    return stats.multivariate_normal(np.zeros(2), Sw).cdf(np.array([np.inf, 0])) - \
        stats.multivariate_normal(np.zeros(2), Sw).cdf(np.array([0.3, 0]))


worst = 0
for _ in range(12):
    G = rng.standard_normal((2, 2))
    S = G @ G.T + 0.3 * np.eye(2)
    H = (lambda M: (M + M.T) / 2)(rng.standard_normal((2, 2)))
    h = 2e-3
    d2 = (Fclamp(S + h * H) - 2 * Fclamp(S) + Fclamp(S - h * H)) / h ** 2
    ratio = abs(d2) / (a[2] * math.sqrt(Fclamp(S)) * whit(S, H) ** 2)     # ||f||_2 = sqrt(P) for an indicator
    worst = max(worst, ratio)
check("(6.1) clamp integrand: |D^2F| <= a_2 ||f||_2 ||S^-1/2 H S^-1/2||^2", worst <= 1, f"max ratio {worst:.3f}")


# (6.2) R(C)_{ij} = C_ij / sqrt((C_ii+eps)(C_jj+eps)); whitened j-th derivative <= 2 j!/c0^j prod ||H||
def Rmap(C, eps):
    d = torch.sqrt(torch.diagonal(C) + eps)
    return C / d[:, None] / d[None, :]


def dR(C, H, eps, j):
    f = lambda t: Rmap(C + t * H, eps)
    g = f
    for _ in range(j):
        g = (lambda gg: (lambda t: torch.func.jvp(gg, (t,), (torch.ones(()),))[1]))(g)
    return g(torch.zeros(())).numpy()


worst = {1: 0, 2: 0, 3: 0}
arg = {}
for trial in range(600):
    T = int(rng.integers(2, 6))
    kind = trial % 4
    G = rng.standard_normal((T, T))
    if kind == 0:
        C = G @ G.T + rng.uniform(0.01, 1) * np.eye(T)
    elif kind == 1:                                   # strongly correlated, small floor
        v = rng.standard_normal(T)
        C = rng.uniform(1, 100) * np.outer(v, v) + rng.uniform(1e-3, 0.1) * np.eye(T)
    elif kind == 2:                                   # heterogeneous diagonal scales
        Dg = np.diag(np.exp(rng.uniform(-3, 3, T)))
        C = Dg @ (G @ G.T / T + 0.05 * np.eye(T)) @ Dg
    else:
        C = np.eye(T) + 0.9 * (np.ones((T, T)) - np.eye(T)) * rng.uniform(0.5, 1)
    eps = float(10 ** rng.uniform(-4, 0))
    c0 = np.linalg.eigvalsh(C).min()
    H = (lambda M: (M + M.T) / 2)(rng.standard_normal((T, T)))
    if trial % 3 == 0:
        H = np.diag(np.diag(H))                       # diagonal directions stress the normaliser terms
    R = Rmap(torch.tensor(C), eps).numpy()
    for j in (1, 2, 3):
        Dj = dR(torch.tensor(C), torch.tensor(H), eps, j)
        ratio = whit(R, Dj) / (2 * math.factorial(j) / c0 ** j * np.linalg.norm(H) ** j)
        if ratio > worst[j]:
            worst[j], arg[j] = ratio, (kind, T, eps)
check("(6.2) whitened D^j R <= 2 j!/c0^j prod||H|| (j=1,2,3; 600 C, H)", max(worst.values()) <= 1,
      f"max ratios {', '.join(f'j={j}: {worst[j]:.3f}' for j in worst)}")
# FD check of the jvp derivative itself
C = np.eye(3) + 0.4
H = (lambda M: (M + M.T) / 2)(rng.standard_normal((3, 3)))
h = 1e-4
fd2 = (Rmap(torch.tensor(C + h * H), 0.1) - 2 * Rmap(torch.tensor(C), 0.1) + Rmap(torch.tensor(C - h * H), 0.1)).numpy() / h ** 2
dd2 = np.max(np.abs(fd2 - dR(torch.tensor(C), torch.tensor(H), 0.1, 2)))
check("jvp D^2R = FD", dd2 < 1e-5, f"max diff {dd2:.1e}")

# (6.3) attention head law: F(C) = E[(1/d) o_t . o_s] with Gaussian q,k,v ~ N(0, R(C)); D^2 vs bound, T=2
d, T, eps = 2, 2, 0.1


def attnF(C, Z):
    R = Rmap(torch.tensor(C), eps).numpy()
    Lc = np.linalg.cholesky(R)
    q = np.einsum("tu,nuc->ntc", Lc, Z[:, :, :d])
    k = np.einsum("tu,nuc->ntc", Lc, Z[:, :, d:2 * d])
    v = np.einsum("tu,nuc->ntc", Lc, Z[:, :, 2 * d:])
    sc = np.einsum("ntc,nuc->ntu", q, k) / d
    sc = np.where(np.tril(np.ones((T, T)))[None] > 0, sc, -np.inf)
    p = np.exp(sc - sc.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o = np.einsum("ntu,nuc->ntc", p, v)
    return np.einsum("nc,nc->n", o[:, 1], o[:, 1]).mean() / d     # (t,s) = (1,1) entry


Z = rng.standard_normal((4_000_000, T, 3 * d))
C = np.array([[1.0, 0.6], [0.6, 1.3]])
H = np.array([[0.3, -0.5], [-0.5, 0.2]])
h = 0.08
d2 = (attnF(C + h * H, Z) - 2 * attnF(C, Z) + attnF(C - h * H, Z)) / h ** 2
c0 = np.linalg.eigvalsh(C - 2 * h * np.abs(np.linalg.eigvalsh(H)).max() * np.eye(2)).min()
r = 3 * d
bound = (1 + 2 / d) ** 0.5 / c0 ** 2 * (4 * a[2] * r + 4 * a[1] * math.sqrt(r)) * np.linalg.norm(H) ** 2
check("(6.3)+(6.5) |D^2 E_head[o.o/d]| <= bound (attention, d=2, T=2)", abs(d2) <= bound,
      f"FD (common random numbers) {d2:.4f}, bound {bound:.2f}")

# (6.5) G bound: E[(o_t.o_s/d)^2]^1/2 <= sigma_v^2 sqrt(1+2/d) for attention outputs
for dd in (1, 4, 8):
    Zs = rng.standard_normal((400_000, 3, 3 * dd))
    R = Rmap(torch.tensor(np.array([[1, .9, .8], [.9, 1, .9], [.8, .9, 1.]]) * 3), 0.01).numpy()
    Lc = np.linalg.cholesky(R)
    q, k, v = (np.einsum("tu,nuc->ntc", Lc, Zs[:, :, i * dd:(i + 1) * dd]) for i in range(3))
    sc = np.einsum("ntc,nuc->ntu", q, k) / dd + np.log(np.tril(np.ones((3, 3))) + 1e-300)
    p = np.exp(sc - sc.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o = np.einsum("ntu,nuc->ntc", p, v)
    m2 = np.sqrt(np.mean((np.einsum("nc,nc->n", o[:, 2], o[:, 2]) / dd) ** 2))
    check(f"(6.5) attention G bound d={dd}", m2 <= math.sqrt(1 + 2 / dd), f"{m2:.4f} <= {math.sqrt(1 + 2 / dd):.4f}")


# GDN: ||S_t||_F <= sum ||v_r||; (6.6) directional bound; (6.7) E W^4
def scan(al, be, k, v, q):
    S = np.zeros((v.shape[1], k.shape[1]))
    out = []
    for t in range(len(al)):
        S = al[t] * S @ (np.eye(k.shape[1]) - be[t] * np.outer(k[t], k[t])) + be[t] * np.outer(v[t], k[t])
        out.append(S @ q[t])
    return np.array(out), S


worst_s, worst_d = 0, 0
for _ in range(300):
    Tt, dk, dv = int(rng.integers(2, 9)), 4, 4
    unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1) * rng.uniform(0.5, 1, (len(X), 1))
    al, be = rng.uniform(0, 1, Tt), rng.uniform(0, 1, Tt)
    k, q, v = unit(rng.standard_normal((Tt, dk))), unit(rng.standard_normal((Tt, dk))), rng.standard_normal((Tt, dv))
    o, S = scan(al, be, k, v, q)
    W = np.linalg.norm(v, axis=1).sum()
    worst_s = max(worst_s, np.linalg.norm(S) / W)
    dal, dbe = rng.standard_normal(Tt), rng.standard_normal(Tt)
    dk_, dv_, dq_ = rng.standard_normal((Tt, dk)), rng.standard_normal((Tt, dv)), rng.standard_normal((Tt, dk))
    hh = 1e-6
    op, _ = scan(al + hh * dal, be + hh * dbe, k + hh * dk_, v + hh * dv_, q + hh * dq_)
    om, _ = scan(al - hh * dal, be - hh * dbe, k - hh * dk_, v - hh * dv_, q - hh * dq_)
    do = (op - om) / (2 * hh)
    for t in range(Tt):
        rhs = W * math.sqrt(Tt) * (np.linalg.norm(dal) + np.linalg.norm(dbe) + 2 * np.linalg.norm(dk_)) \
            + math.sqrt(Tt) * np.linalg.norm(dv_) + W * np.linalg.norm(dq_[t])
        worst_d = max(worst_d, np.linalg.norm(do[t]) / rhs)
check("GDN ||S_t||_F <= sum_r ||v_r|| (contractive transitions)", worst_s <= 1, f"max ratio {worst_s:.3f}")
check("(6.6) ||delta o_t|| bound", worst_d <= 1, f"max ratio {worst_d:.3f}")
Tt, dv, sv = 6, 4, 1.3
Wv = np.linalg.norm(rng.standard_normal((400_000, Tt, dv)) * sv, axis=2).sum(1)
check("(6.7) E W^4 <= T^4 sigma^4 d(d+2)", np.mean(Wv ** 4) <= Tt ** 4 * sv ** 4 * dv * (dv + 2),
      f"{np.mean(Wv ** 4):.0f} <= {Tt ** 4 * sv ** 4 * dv * (dv + 2):.0f}")

# (6.8) E[alpha_m'(Z)^2] ~ m/(6 sqrt(2 pi))
for m in (10.0, 100.0, 1000.0):
    sp = lambda z: (lambda s: s * (1 - s))(1 / (1 + np.exp(-m * z)))
    val = integrate.quad(lambda z: m * m * sp(z) ** 2 * np.exp(-z * z / 2) / math.sqrt(2 * math.pi), -40 / m, 40 / m,
                         limit=200)[0]
    print(f"  (6.8) m={m:g}: E alpha'^2 = {val:.5f}, m/(6 sqrt(2pi)) = {m / (6 * math.sqrt(2 * math.pi)):.5f}")
check("(6.8) asymptotic", abs(val / (1000 / (6 * math.sqrt(2 * math.pi))) - 1) < 1e-3, f"ratio {val / (1000 / (6 * math.sqrt(2 * math.pi))):.6f}")

# (6.9) importance weight bound and E_q w^2 = (2/sqrt 3)^D for Sigma = bI, q = N(0, 2b I)
D, b_, gam = 5, 1.7, 3.4
w_ = lambda X, S: stats.multivariate_normal(np.zeros(D), S).pdf(X) / stats.multivariate_normal(np.zeros(D), gam * np.eye(D)).pdf(X)
X = rng.standard_normal((2_000_000, D)) * math.sqrt(gam)
ww = w_(X, b_ * np.eye(D))
z = (np.mean(ww ** 2) - (2 / math.sqrt(3)) ** D) / (np.std(ww ** 2) / math.sqrt(len(ww)))
check("E_q w^2 = (2/sqrt3)^D", abs(z) < 4, f"MC {np.mean(ww ** 2):.4f} vs {(2 / math.sqrt(3)) ** D:.4f}, z={z:.2f}")
check("10^1023.5 at D=16384", abs(16384 * math.log10(2 / math.sqrt(3)) - 1023.5) < 0.1,
      f"log10 = {16384 * math.log10(2 / math.sqrt(3)):.2f}")
worst = 0
for _ in range(20):
    G = rng.standard_normal((D, D))
    S = G @ G.T / D + 0.4 * np.eye(D)
    ev = np.linalg.eigvalsh(S)
    gm = 1.5 * ev.max()
    Xs = rng.standard_normal((20000, D)) * math.sqrt(gm) * 1.5
    wv = stats.multivariate_normal(np.zeros(D), S).pdf(Xs) / stats.multivariate_normal(np.zeros(D), gm * np.eye(D)).pdf(Xs)
    bd = (gm / ev.min()) ** (D / 2) * np.exp(-0.5 * (1 / ev.max() - 1 / gm) * np.sum(Xs ** 2, 1))
    worst = max(worst, np.max(wv / bd))
check("(6.9) w_C(x) <= (gamma/a)^{D/2} exp(-(1/b-1/gamma)|x|^2/2)", worst <= 1, f"max ratio {worst:.3f}")

# (6.10) log-weight derivatives bounded by l1, l2 for Sigma(t) = S + t H1 + t^2 H2/2 (k1 = ||H1||, k2 = ||H2||)
worst1 = worst2 = 0
for _ in range(30):
    G = rng.standard_normal((D, D))
    S = G @ G.T / D + 0.5 * np.eye(D)
    H1 = (lambda M: (M + M.T) / 4)(rng.standard_normal((D, D)))
    H2 = (lambda M: (M + M.T) / 4)(rng.standard_normal((D, D)))
    k1, k2, aa = np.linalg.norm(H1, 2), np.linalg.norm(H2, 2), np.linalg.eigvalsh(S).min()
    x = rng.standard_normal(D) * rng.uniform(0.2, 3)
    lw = lambda t: stats.multivariate_normal(np.zeros(D), S + t * H1 + t * t * H2 / 2).logpdf(x)
    hh = 1e-4
    d1 = (lw(hh) - lw(-hh)) / (2 * hh)
    d2 = (lw(hh) - 2 * lw(0) + lw(-hh)) / hh ** 2
    u = np.linalg.norm(x)
    l1 = k1 / 2 * (u * u / aa ** 2 + D / aa)
    l2 = k2 / 2 * (u * u / aa ** 2 + D / aa) + k1 ** 2 * (u * u / aa ** 3 + D / (2 * aa ** 2))
    worst1, worst2 = max(worst1, abs(d1) / l1), max(worst2, abs(d2) / l2)
check("(6.10) |d log w| <= l1, |d^2 log w| <= l2", max(worst1, worst2) <= 1, f"max ratios {worst1:.3f}, {worst2:.3f}")
summary()

"""Task 5: moment constants, the chi-square product formula, (M0), recomputed by the referee (mpmath, 50 digits)."""
import math

import mpmath as mp
import numpy as np

mp.mp.dps = 50
HALF = mp.mpf(32)          # d/2 for d = 64


def Ey(p):
    """E (64/chi^2_64)^p = 32^p Gamma(32 - p)/Gamma(32), p < 32."""
    return HALF**p * mp.gamma(HALF - p) / mp.gamma(HALF)


def up(x, nd=6):
    return math.ceil(float(x) * 10**nd - 1e-9) / 10**nd


print("== (D) table m(n, d) = (E y^{n d/2})^{1/n}")
claimed_m = {(1, 1): 1.011913, (1, 2): 1.032259, (1, 3): 1.061679, (1, 4): 1.101076,
             (2, 1): 1.016002, (2, 2): 1.049322, (2, 3): 1.102262, (2, 4): 1.178367}
for (n, d), c in claimed_m.items():
    v = Ey(mp.mpf(n * d) / 2) ** (mp.mpf(1) / n)
    print(f"  m({n},{d}) = {mp.nstr(v, 12)}   claimed (rounded up) {c}   {'OK' if up(v) == c else 'MISMATCH'}"
          f"{'' if float(v) <= c else '  ** claimed value is BELOW the true value **'}")

print("== r(k, N) = min_p (N E y^p)^{k/(2p)}")
claimed_r = {64: [1.334813, 1.781726, 2.378271, 3.174546], 32: [1.299849, 1.689607, 2.196233, 2.854770]}
for N, cl in claimed_r.items():
    f = lambda p: (N * Ey(p)) ** (1 / (2 * p))
    pstar = mp.findroot(lambda p: mp.diff(lambda t: mp.log(f(t)), p), 15)
    best_int = min(range(1, 32), key=lambda p: f(mp.mpf(p)))
    print(f"  N={N}: real argmin p* = {mp.nstr(pstar, 8)}, r(1) = {mp.nstr(f(pstar), 12)}; integer argmin p = {best_int}, "
          f"value {mp.nstr(f(mp.mpf(best_int)), 12)}; p = 14: {mp.nstr(f(mp.mpf(14)), 12)}")
    for k in range(1, 5):
        v = f(pstar) ** k
        vi = f(mp.mpf(best_int)) ** k
        print(f"     k={k}: real-p min {mp.nstr(v, 10)}, integer-p min {mp.nstr(vi, 10)}, claimed {cl[k - 1]}  "
              f"{'OK (real p)' if up(v) == cl[k - 1] else ('OK (integer p)' if up(vi) == cl[k - 1] else 'MISMATCH')}")
    print(f"     admissibility p >= n k/2 at n = 2, k = 4 needs p >= 4: p* = {mp.nstr(pstar, 5)} OK; p < 32 OK")

print("== kcalc Cor. 7: ||Z2K||_2 <= rho^2 (a0 + a1 rho) (64 E y^14)^{2/14} + 16 rho^2 (64 E y^14)^{1/14}")
c2 = (64 * Ey(14)) ** (mp.mpf(1) / 14)
a0, a1 = mp.mpf(4317) / 64, mp.mpf('205.875')
print(f"  (64 E y^14)^(1/14) = {mp.nstr(c2, 12)} (gap 1: 1.7824745)")
print(f"  rho^2 coefficient {mp.nstr(a0 * c2**2 + 16 * c2, 10)} (claimed 242.84); rho^3 coefficient {mp.nstr(a1 * c2**2, 10)} (claimed 654.11)")
# independent re-derivation of a0, a1 from the statement's constants
k3, t4 = mp.mpf(2) / 8, mp.mpf(63) / 64
c4, b4 = 13 + 8 * k3 + t4, 31 + 14 * k3 + t4
print(f"  c4 = {c4} (1023/64 = {mp.mpf(1023) / 64}), b4 = {b4} (2271/64 = {mp.mpf(2271) / 64}), a0 = 2c4+b4 = {2 * c4 + b4}, a1 = 4c4+4b4 = {4 * c4 + 4 * b4}")
print(f"  on G (R* <= 2): rho^2: 16 a0 + 64 = {16 * (2 * c4 + b4) + 64} (claimed 1143.25); rho^3: 16 a1 = {16 * (4 * c4 + 4 * b4)} (claimed 3294)")

print("== qcalc Q7: sqrt E (Z2Q)^2 <= rho^2 [cQQ (1+rho) (E y^4)^{1/2} + (a2 + a3 rho)(64 E y^14)^{1/14} (E y^2)^{1/2} + 2 (E y^2)^{1/2}]")
cf2, cb = mp.mpf(63) / 64, mp.mpf(1) / 8
cQQ = (2 + mp.sqrt(cf2)) ** 2
a2, a3 = 20 + 16 * cb + 2 * cf2, 38 + 40 * cb + 8 * cf2
e4, e2 = mp.sqrt(Ey(4)), mp.sqrt(Ey(2))
print(f"  cQQ = {mp.nstr(cQQ, 10)} (claimed <= 8.953003), a2 = {a2} (23.96875), a3 = {a3} (50.875)")
print(f"  rho^2 coefficient {mp.nstr(cQQ * e4 + a2 * c2 * e2 + 2 * e2, 10)} (claimed 57.48); rho^3 coefficient "
      f"{mp.nstr(cQQ * e4 + a3 * c2 * e2, 10)} (claimed 105.71)")
print(f"  on G: c2 = 16 cQQ + 16 a2 + 8 = {mp.nstr(16 * cQQ + 16 * a2 + 8, 10)} (claimed <= 534.75); c3 = 16 cQQ + 16 a3 = "
      f"{mp.nstr(16 * cQQ + 16 * a3, 10)} (claimed <= 957.25)")
print(f"  with the best real p for the max (N = 64) instead of 14: rho^2 {mp.nstr(cQQ * e4 + a2 * mp.mpf('1.781726') * e2 + 2 * e2, 8)}")

print("== P(chi^2_64 < 16)")
P = mp.gammainc(32, 0, 8, regularized=True)
print(f"  P = {mp.nstr(P, 15)}; 320 P = {mp.nstr(320 * P, 8)} (gap 1: 1.329e-10, 4.254e-08)")

print("== chi-square of N(0,C) against N(0,C^): quadrature in dimension 1 and 2 (one copy), then R copies")
for (s2,) in [(1.3,), (0.6,), (1.9,)]:
    q = lambda x: mp.npdf(x, 0, mp.sqrt(s2))
    p = lambda x: mp.npdf(x, 0, 1)
    val = mp.quad(lambda x: q(x) ** 2 / p(x), [-mp.inf, -3, 0, 3, mp.inf])
    mu = mp.mpf(s2) - 1
    print(f"  d=1 sigma^2={s2}: integral q^2/p = {mp.nstr(val, 12)}, (1-mu^2)^(-1/2) = {mp.nstr((1 - mu**2) ** -0.5, 12)}")
mp.mp.dps = 20
for (a, b) in [(0.3, 0.6), (0.5, -0.1), (-0.4, 0.2)]:
    Ch, C = mp.matrix([[1, a], [a, 1]]), mp.matrix([[1, b], [b, 1]])
    Chi, Ci = Ch**-1, C**-1
    dq, dp = mp.det(C), mp.det(Ch)

    def dens(M, det, x, y):
        return mp.exp(-(M[0, 0] * x * x + 2 * M[0, 1] * x * y + M[1, 1] * y * y) / 2) / (2 * mp.pi * mp.sqrt(det))
    val = mp.quad(lambda x, y: dens(Ci, dq, x, y) ** 2 / dens(Chi, dp, x, y), [-14, 0, 14], [-14, 0, 14])
    # eigenvalues mu of C^^{-1/2} (C - C^) C^^{-1/2} = eigenvalues of C^^{-1} (C - C^)
    M = np.linalg.solve(np.array(Ch.tolist(), dtype=float), np.array((C - Ch).tolist(), dtype=float))
    mus = np.linalg.eigvals(M).real
    print(f"  d=2 C^_12={a}, C_12={b}: quadrature {mp.nstr(val, 10)}, prod (1-mu_i^2)^(-1/2) = {np.prod((1 - mus**2) ** -0.5):.10f}, mu = {mus}")
rng = np.random.default_rng(7)
T, Rc, N = 4, 12, 2_000_000
G = rng.standard_normal((T, T + 2))
Ch = G @ G.T
d = np.sqrt(np.diag(Ch))
Ch = 0.6 * Ch / d[:, None] / d[None, :] + 0.4 * np.eye(T)
E = rng.uniform(-0.06, 0.06, (T, T))
E = (E + E.T) / 2
np.fill_diagonal(E, 0)
C = Ch + E
mus = np.linalg.eigvalsh(np.linalg.inv(np.linalg.cholesky(Ch)) @ E @ np.linalg.inv(np.linalg.cholesky(Ch)).T)
exact = np.prod((1 - mus**2) ** (-Rc / 2))
Lq = np.linalg.cholesky(C)
X = rng.standard_normal((N, Rc, T)) @ Lq.T                # samples of Q
Ci, Chi = np.linalg.inv(C), np.linalg.inv(Ch)
quad = lambda M: np.einsum('nra,ab,nrb->n', X, M, X)
loglr = -0.5 * (quad(Ci) - quad(Chi)) - 0.5 * Rc * (np.linalg.slogdet(C)[1] - np.linalg.slogdet(Ch)[1])
lr = np.exp(loglr)
print(f"  T={T}, R={Rc} copies: 1 + chi^2 = E_Q[dQ/dP]: MC {lr.mean():.5f} +- {lr.std() / N**0.5:.5f}; "
      f"prod (1-mu_i^2)^(-R/2) = {exact:.5f}; mu = {mus}")
lam, alpha = np.linalg.eigvalsh(Ch).min(), np.linalg.norm(np.abs(E)) / np.linalg.eigvalsh(Ch).min()
print(f"  alpha = |e|_F/lambda = {alpha:.4f}; theta^2 bound exp((R/2) alpha^2/(1-alpha^2)) - 1 = "
      f"{math.exp(Rc / 2 * alpha**2 / (1 - alpha**2)) - 1:.5f} >= chi^2 = {exact - 1:.5f}")
# transfer inequality for W = max_t (1/|x_t|^2-like statistic): W = max over positions of T/sum_r x^2
W = lambda Y: (Rc / (Y**2).sum(1)).max(1) ** 2
XP = rng.standard_normal((N, Rc, T)) @ np.linalg.cholesky(Ch).T
wq, wp = W(X), W(XP)
chi = math.sqrt(exact - 1)
print(f"  transfer: E_Q W = {wq.mean():.4f} <= E_P W + chi sd_P(W) = {wp.mean():.4f} + {chi:.4f} * {wp.std():.4f} = "
      f"{wp.mean() + chi * wp.std():.4f}   (and with sqrt E_P W^2: {wp.mean() + chi * math.sqrt((wp**2).mean()):.4f})")

print("== (M0): E prod_b |x_b|^{-p m_b} <= E |xi|^{-p M} in one role, d = 6, strong correlation")
d, N = 6, 4_000_000
for c in [0.0, 0.9, 0.99, 0.999, 1.0]:
    x1 = rng.standard_normal((N, d))
    x2 = c * x1 + math.sqrt(1 - c * c) * rng.standard_normal((N, d))
    for (m1, m2) in [(1.0, 1.0), (1.5, 0.5)]:
        v = (np.sum(x1**2, 1) ** (-m1 / 2) * np.sum(x2**2, 1) ** (-m2 / 2))
        Mtot = m1 + m2
        rhs = 2 ** (-Mtot / 2) * math.gamma((d - Mtot) / 2) / math.gamma(d / 2)
        print(f"  c={c}: E |x1|^-{m1} |x2|^-{m2} = {v.mean():.5f} +- {v.std() / N**0.5:.5f}   bound E|xi|^-{Mtot} = {rhs:.5f}")

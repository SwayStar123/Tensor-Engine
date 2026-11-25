"""Checks for analysis.md Part C: the Gaussian chi-square identity and the size of the transfer bounds.

1. 1 + chi^2(N(0,S1) || N(0,S0)) = prod_i (1 - mu_i^2)^(-1/2) by 2-D quadrature, and its R-fold tensorisation by
   Monte Carlo (E_Q[dQ/dP] = 1 + chi^2), for random 2x2 / 4x4 pairs.
2. For synthetic 64x64 correlation matrices C^ and radii e: theta^2 from A3(b) (alpha = |e|_F/lambda_min) against the
   sharpened bounds C2-C3 of analysis.md and against the exact value at one admissible Delta (sign pattern of e).
3. The interpolation factor of C4 at the reference thetas.
"""
import math
import numpy as np
from scipy import integrate

rng = np.random.default_rng(0)
R = 320


def mus(s0, s1):
    w, v = np.linalg.eigh(s0)
    ih = v @ np.diag(w ** -0.5) @ v.T
    return np.linalg.eigvalsh(ih @ (s1 - s0) @ ih)


def gauss(s):
    si, det = np.linalg.inv(s), np.linalg.det(s)
    return lambda z: math.exp(-0.5 * z @ si @ z) / (2 * math.pi * math.sqrt(det)) if len(z) == 2 else None


print('1a. 2-D quadrature of int phi1^2/phi0 vs prod (1-mu^2)^(-1/2)')
for _ in range(4):
    a = rng.normal(size=(2, 2))
    s0 = a @ a.T + 0.5 * np.eye(2)
    b = rng.normal(size=(2, 2)) * 0.25
    s1 = s0 + (b + b.T) / 2
    mu = mus(s0, s1)
    p0, p1 = gauss(s0), gauss(s1)
    lim = 12 * math.sqrt(max(np.linalg.eigvalsh(s0).max(), np.linalg.eigvalsh(s1).max()))
    val = integrate.dblquad(lambda y, x: p1(np.array([x, y])) ** 2 / p0(np.array([x, y])), -lim, lim, -lim, lim,
                            epsabs=1e-12, epsrel=1e-10)[0]
    print(f'   mu = {np.round(mu, 4)}  quadrature {val:.10f}  formula {np.prod((1 - mu ** 2) ** -0.5):.10f}')

print('1b. R-fold product, 4 positions: Monte Carlo E_Q[dQ/dP] (2e6 draws) vs prod (1-mu^2)^(-R/2)')
for rr in (1, 3, 8):
    a = rng.normal(size=(4, 4))
    s0 = a @ a.T / 4 + 0.5 * np.eye(4)
    b = rng.normal(size=(4, 4)) * 0.08
    s1 = s0 + (b + b.T) / 2
    mu = mus(s0, s1)
    n = 2_000_000
    z = rng.multivariate_normal(np.zeros(4), s1, size=(n, rr))
    i0, i1 = np.linalg.inv(s0), np.linalg.inv(s1)
    logl = (-0.5 * np.einsum('nri,ij,nrj->n', z, i1 - i0, z)
            - 0.5 * rr * (np.linalg.slogdet(s1)[1] - np.linalg.slogdet(s0)[1]))
    lr = np.exp(logl)
    print(f'   R = {rr}: MC {lr.mean():.5f} +- {lr.std() / math.sqrt(n):.5f}   formula {np.prod((1 - mu ** 2) ** (-rr / 2)):.5f}')

print('2. theta^2 bounds for 64x64 C^ (R = 320, one admissible Delta = sign pattern * e for the exact value)')


def theta2_bounds(c, e):
    lam = np.linalg.eigvalsh(c).min()
    alpha = np.linalg.norm(e) / lam
    ci = np.abs(np.linalg.inv(c))
    alpha2p = min(alpha ** 2, np.trace(ci @ e @ ci @ e))
    beta = min(math.sqrt(alpha2p), np.linalg.eigvalsh(e).max() / lam)
    a3b = math.expm1(R / 2 * alpha ** 2 / (1 - alpha ** 2)) if alpha < 1 else math.inf
    c2 = math.expm1(R / 2 * alpha2p / (1 - beta ** 2)) if beta < 1 else math.inf
    k = min(int(alpha2p / beta ** 2), 64)
    r = alpha2p - k * beta ** 2
    c3 = math.expm1(-R / 2 * (k * math.log1p(-beta ** 2) + math.log1p(-r))) if beta < 1 else math.inf
    sgn = np.sign(rng.normal(size=c.shape))
    sgn = np.triu(sgn, 1) + np.triu(sgn, 1).T
    mu = mus(c, c + sgn * e)
    exact = math.expm1(-R / 2 * np.log1p(-mu ** 2).sum()) if np.abs(mu).max() < 1 else math.inf
    return lam, alpha, math.sqrt(alpha2p), beta, a3b, c2, c3, exact


idx = np.arange(64)
mats = {'AR(1) 0.5^|a-b|': 0.5 ** np.abs(idx[:, None] - idx[None, :]),
        'two rows, within-row 0.3': np.kron(np.eye(2), 0.7 * np.eye(32) + 0.3 * np.ones((32, 32)))}
for name, c in mats.items():
    for eps in (1e-4, 3e-4, 1e-3):
        e = eps * (np.ones((64, 64)) - np.eye(64))
        lam, al, alp, be, a3b, c2, c3, ex = theta2_bounds(c, e)
        print(f'   {name:26s} eps={eps:.0e} lam_min={lam:.4f} alpha={al:.4f} alpha\'={alp:.4f} beta={be:.4f} | '
              f'theta: A3b {math.sqrt(a3b):.4f}  C2 {math.sqrt(c2):.4f}  C3 {math.sqrt(c3):.4f}  exact@one-Delta {math.sqrt(ex):.4f}')

print('3. C4 factor (2 TV)^(1-2/p) chi^(2/p) with TV <= min(1, sqrt(KL/2)), KL <= (R/4) a^2/(1-a)^2,')
print('   alpha solved from the A3(b) theta (sum mu^2 <= alpha^2, max|mu| <= alpha); compare with theta itself')
for th in (0.41, 0.94, 3.43):
    x = math.log1p(th ** 2) / (R / 2)  # = a^2/(1-a^2)
    a = math.sqrt(x / (1 + x))
    tv = min(1.0, math.sqrt(R / 4 * a ** 2 / (1 - a) ** 2 / 2))
    row = '  '.join(f'p={p}: {(2 * tv) ** (1 - 2 / p) * th ** (2 / p):.3f}' for p in (2, 4, 8, 15))
    print(f'   theta={th}: alpha={a:.5f} TV<={tv:.3f}  {row}')

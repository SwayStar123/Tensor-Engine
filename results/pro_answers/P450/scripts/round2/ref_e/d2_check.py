"""Referee checks for D2 and D1 (E_symmetry.md section 1).

D2: S = <a, b>, a = W h, b = W phi(h) - (W h) * phi'(h), h = U xi (iid N(0, s^2) coords), W iid N(0, sW^2/n).
Claims checked:
 (1) E[S | h] = sW^2 n D_n(h) exactly; E[S] = -sW^2 s^4 E[phi'''(sZ)] at every n (finite-n mean is NOT zero).
 (2) liveness: E[(Z^b)^2] = sW^2 (E phi^2 - 2 s^2 (E phi')^2 + s^2 E phi'^2); zero for phi(x) = c x.
 (3) E[H^3], E[H R^2] for phi = x^3 by an independent exact route (Isserlis via sympy.stats-free moment table).
 (4) tanh: E[H R^2] = -sW^2 s^4 E[tanh'''] by quadrature, and E[H^3] by Monte Carlo.
 (5) Haar averaging over W -> O1 W O2 gives ||W||_F^2 D_n(h): checked numerically by random rotations.
D1: x = h*h, y = h, S = sum_i (Wx)_i^2 y_i^2 - (Wy)_i^2 x_i^2; finite group average with/without W -> W^T.
"""
import itertools
import numpy as np
import sympy as sp
from scipy import integrate

rng = np.random.default_rng(12345)

# ---------- (1) finite-n mean for phi = x^3 ----------
s, sW = 1.1, 0.9
for n in (10, 40):
    reps = 200000 if n == 10 else 40000
    tot, tot_cond = [], []
    for _ in range(reps // 1000):
        h = rng.normal(0, s, (1000, n))
        W = rng.normal(0, sW / np.sqrt(n), (1000, n, n))
        a = np.einsum('rij,rj->ri', W, h)
        bW = np.einsum('rij,rj->ri', W, h**3)
        b = bW - a * 3 * h**2
        S = (a * b).sum(1)
        Dn = (h * h**3).mean(1) - (h**2).mean(1) * (3 * h**2).mean(1)
        tot.append(S)
        tot_cond.append(S - sW**2 * n * Dn)
    S, R = np.concatenate(tot), np.concatenate(tot_cond)
    pred = -sW**2 * s**4 * 6
    print(f'D2 x^3 n={n}: E[S] MC = {S.mean():+.4f} +- {S.std() / np.sqrt(len(S)):.4f}, predicted {pred:+.4f}; '
          f'E[S - sW^2 n D_n] = {R.mean():+.4f} +- {R.std() / np.sqrt(len(R)):.4f}')

# ---------- (2) liveness ----------
def gauss_E(f, s):
    return integrate.quad(lambda z: f(s * z) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi), -14, 14, limit=400)[0]

for name, phi, dphi in (('x', lambda x: 1.7 * x, lambda x: 1.7 + 0 * x), ('x^3', lambda x: x**3, lambda x: 3 * x**2),
                        ('tanh', np.tanh, lambda x: 1 - np.tanh(x)**2), ('x+0.5', lambda x: x + .5, lambda x: 1 + 0 * x)):
    v = gauss_E(lambda x: phi(x)**2, s) - 2 * s**2 * gauss_E(dphi, s)**2 + s**2 * gauss_E(lambda x: dphi(x)**2, s)
    print(f'liveness E[(Z^b)^2]/sW^2, phi={name}: {v:.6f}')

# ---------- (3) phi = x^3 exact moments, independent route ----------
X, Y, Z = sp.symbols('X Y Z')
ss, sg = sp.symbols('s sigma', positive=True)
# (g, g') = Cholesky of sigma^2 [[15 s^6, 3 s^4],[3 s^4, s^2]]  -- do it by hand, g' first
gp = sg * ss * Z
# g = c1 g' + c2 Y with Cov(g, g') = 3 sigma^2 s^4 -> c1 = 3 s^3 / s ... in terms of Z: g = sigma(3 s^3 Z + sqrt(15-9) s^3 Y)
g = sg * (3 * ss**3 * Z + sp.sqrt(6) * ss**3 * Y)
h = ss * X
H = sp.expand(g * gp - gp**2 * 3 * h**2)
mom = {0: 1}
def m(k):
    return 0 if k % 2 else sp.factorial2(k - 1)
def E(expr):
    P = sp.Poly(sp.expand(expr), X, Y, Z)
    return sp.factor(sum(c * m(i) * m(j) * m(k) for (i, j, k), c in P.terms()))
print('D2 x^3: E[H] =', E(H), ' E[H^3] =', E(H**3), ' E[H R^2] =', E(H * (X**2 + Y**2 + Z**2)))

# ---------- (4) tanh ----------
t1 = lambda x: 1 - np.tanh(x)**2
t3 = lambda x: -2 * (1 - np.tanh(x)**2) * (1 - 3 * np.tanh(x)**2)
for s_ in (0.5, 1.0, 2.0):
    # E[H R^2] via the split: E[H h^2/s^2] + 4 E[H-part in (g,g')] (second is 0); direct quadrature of first
    k11 = gauss_E(lambda x: np.tanh(x)**2, s_)
    k12 = gauss_E(lambda x: x * np.tanh(x), s_)
    k22 = s_**2
    Et1 = gauss_E(t1, s_)
    first = k12 * 1.0 - k22 * gauss_E(lambda x: t1(x) * x * x, s_) / s_**2
    # Monte Carlo of E[H R^2] and E[H^3] directly
    N = 4_000_000
    hh = rng.normal(0, s_, N)
    L = np.linalg.cholesky(np.array([[k11, k12], [k12, k22]]))
    w = rng.normal(size=(2, N))
    gg, ggp = L @ w
    HH = gg * ggp - ggp**2 * t1(hh)
    Kinv = np.linalg.inv(np.array([[k11, k12], [k12, k22]]))
    R2 = hh**2 / s_**2 + np.einsum('in,ij,jn->n', np.vstack([gg, ggp]), Kinv, np.vstack([gg, ggp]))
    print(f'tanh s={s_}: E[H R^2] quad-split={first:+.5f}  -s^4E[tanh\'\'\']={-s_**4 * gauss_E(t3, s_):+.5f}  '
          f'MC={np.mean(HH * R2):+.4f}+-{np.std(HH * R2) / np.sqrt(N):.4f};  E[H^3] MC={np.mean(HH**3):+.4f}'
          f'+-{np.std(HH**3) / np.sqrt(N):.4f}; E[H] MC={np.mean(HH):+.5f}')

# ---------- (5) Haar average over W -> O1 W O2 ----------
def haar(n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))

n = 30
h = rng.normal(0, s, n)
W = rng.normal(0, sW / np.sqrt(n), (n, n))
phi, dphi = np.tanh, t1
def S_of(W):
    a = W @ h
    return a @ (W @ phi(h) - a * dphi(h))
vals = [S_of(haar(n) @ W @ haar(n)) for _ in range(40000)]
Dn = np.mean(h * phi(h)) - np.mean(h * h) * np.mean(dphi(h))
print(f'Haar O(n)xO(n) avg of S (n={n}, tanh): {np.mean(vals):+.4f} +- {np.std(vals) / np.sqrt(len(vals)):.4f}; '
      f'||W||_F^2 D_n = {np.sum(W**2) * Dn:+.4f}')

# ---------- D1 finite-n group average ----------
n = 5
h = rng.normal(size=n)
x, y = h * h, h
W = rng.normal(size=(n, n))
def S1(W):
    return np.sum((W @ x)**2 * y**2 - (W @ y)**2 * x**2)
signs = list(itertools.product((1, -1), repeat=n))
avg_c = np.mean([S1(W * np.array(c)[None, :]) for c in signs])
avg_ct = 0.5 * (avg_c + np.mean([S1(W.T * np.array(c)[None, :]) for c in signs]))
print(f'D1 n={n}: S={S1(W):+.4f}  col-flip avg={avg_c:+.4f}  col-flip+transpose avg={avg_ct:+.2e}')
# D1 E[F^3], E[F R^2] independent: F = 3 X^2 Y^2 - X^4 Z^2
F1 = 3 * X**2 * Y**2 - X**4 * Z**2
print('D1: E[F] =', E(F1), ' E[F^3] =', E(F1**3), ' E[F R^2] =', E(F1 * (X**2 + Y**2 + Z**2)))

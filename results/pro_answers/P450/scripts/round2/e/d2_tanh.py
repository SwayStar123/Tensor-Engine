"""D2 with phi = tanh: limit zero (Stein), radial moment, third moment, and finite-n Monte Carlo.

S = <W h, W tanh(h) - (W h) * tanh'(h)>,  h = U xi (U: n x d, N(0, sU^2/d)),  W: n x n, N(0, sW^2/n).
Group average over all signed permutations of the entries of U and W:  c n^2 D_n(h),
D_n(h) = mean(h tanh h) - mean(h^2) mean(tanh' h)   (empirical Stein discrepancy).
"""
import numpy as np
import sympy as sp
from scipy import integrate

# --- limit quantities at variance s^2, sigma = 1 ---
def Eh(f, s):
    return integrate.quad(lambda z: f(s * z) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi), -12, 12, limit=200)[0]

t1 = lambda x: 1 - np.tanh(x)**2                                   # tanh'
t3 = lambda x: -2 * (1 - np.tanh(x)**2) * (1 - 3 * np.tanh(x)**2)  # tanh'''
# E[F^3] symbolically in (K, t) by Isserlis, then integrate over h
k11, k12, k22, t = sp.symbols('k11 k12 k22 t')
Y, Zs = sp.symbols('Y Z')
L = sp.Matrix([[sp.sqrt(k11), 0], [k12 / sp.sqrt(k11), sp.sqrt(k22 - k12**2 / k11)]])
g, gp = L * sp.Matrix([Y, Zs])
F3 = sp.Poly(sp.expand((g * gp - gp**2 * t)**3), Y, Zs)
gm = lambda k: 0 if k % 2 else (sp.factorial2(k - 1) if k else 1)
EF3 = sp.lambdify((k11, k12, k22, t), sp.simplify(sum(c * gm(m[0]) * gm(m[1]) for m, c in F3.terms())))
for s in (0.5, 1.0, 2.0):
    K11, K12, K22 = Eh(lambda x: np.tanh(x)**2, s), Eh(lambda x: x * np.tanh(x), s), s * s
    stein = K12 - K22 * Eh(t1, s)
    rad = -s**4 * Eh(t3, s)
    f3 = integrate.quad(lambda z: EF3(K11, K12, K22, t1(s * z)) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi), -12, 12)[0]
    print(f's={s}: E[H]={stein:+.2e}  E[H R^2]={rad:+.5f}  E[F^3]={f3:+.5f}')

# --- finite n ---
rng = np.random.default_rng(0)
d, sU, sW = 3, 1.3, 0.8
xi = np.array([1.0, -0.5, 0.25])
for n in (500, 2000, 4000):
    vals, Dn = [], []
    for rep in range(40):
        U = rng.normal(0, sU / np.sqrt(d), (n, d))
        h = U @ xi
        W = rng.normal(0, sW / np.sqrt(n), (n, n))
        a, b = W @ h, W @ np.tanh(h)
        q = b - a * t1(h)
        vals.append(a @ q / (np.linalg.norm(a) * np.linalg.norm(q)))
        Dn.append(np.mean(h * np.tanh(h)) - np.mean(h * h) * np.mean(t1(h)))
    vals, Dn = np.array(vals), np.array(Dn)
    print(f'n={n}: mean rho={vals.mean():+.4f}  sqrt(n)*sd(rho)={np.sqrt(n) * vals.std():.3f}  '
          f'sqrt(n)*sd(D_n)={np.sqrt(n) * Dn.std():.3f}  min|D_n|*sqrt(n)={np.sqrt(n) * np.abs(Dn).min():.2e}')

# copy representation after integrating out W: Htilde(h0, h1) = h1 tanh(h1) - h1^2 tanh'(h0);
# its O(2)-average at radius r must vanish for every r (Theorem W-copies)
for r in (0.3, 1.0, 2.5, 6.0):
    avg = integrate.quad(lambda th: r * np.sin(th) * np.tanh(r * np.sin(th))
                         - (r * np.sin(th))**2 * t1(r * np.cos(th)), 0, 2 * np.pi, limit=200)[0] / (2 * np.pi)
    print(f'O(2)-average of Htilde at r={r}: {avg:+.2e}')

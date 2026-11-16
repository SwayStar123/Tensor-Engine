"""Checks of the answer's plain-MLP statements: Prop 5.1 (exact kernel variance, linear phi), Prop 7.3 (tensor lower
bound, phi = u^2/2), Prop 8.4 (realised-residual parity failure at n = 1), and the size of the explicit constant C_K
of Theorem 3.1 (3.2)-(3.7). Jets are taken by finite differences of the network itself, not from the answer's formulas."""
import math
import numpy as np

rng = np.random.default_rng(3)
fails = 0


def mlp(Ws, R, x, phi):
    h = Ws[0] @ x
    for W in Ws[1:]:
        h = W @ phi(h)
    return R @ phi(h)


# Prop 5.1: phi = id, ell = L; K_11 = eta * ||grad_{W^L} f_1||^2; E|K - k|^2 = k^2[(1+2/n)^L - 1]
L, n, d0, S = 3, 8, 2, 400000
x = np.array([1.0, 0.5])
q0 = x @ x / d0
k = q0                                                   # eta = sigma = sigma_R = 1
h = np.einsum("sij,j->si", rng.standard_normal((S, n, d0)) / np.sqrt(d0), x)
for _ in range(L - 2):
    h = np.einsum("sij,sj->si", rng.standard_normal((S, n, n)) / np.sqrt(n), h)
R1 = rng.standard_normal((S, n)) / n
Kn = (R1 ** 2).sum(1) * (h ** 2).sum(1)
v = ((Kn - k) ** 2)
pred = k ** 2 * ((1 + 2 / n) ** L - 1)
z = (v.mean() - pred) / (v.std() / np.sqrt(S))
ok = abs(z) < 4 and abs(Kn.mean() - k) / (Kn.std() / np.sqrt(S)) < 4
fails += not ok
print(f"Prop 5.1: E|K-k|^2 = {v.mean():.5f} +- {v.std() / np.sqrt(S):.5f}, predicted {pred:.5f} (z={z:.1f}); "
      f"E K = {Kn.mean():.4f} vs k = {k:.4f}", "PASS" if ok else "FAIL")

# Prop 7.3: L = ell = 2, d0 = 1, x = 1, phi = u^2/2. T_111 = d^2/dc^2 f_1(W2 + c grad_{W2} f_1) by finite differences.
phi = lambda u: u ** 2 / 2
for n, S in ((4, 400000), (16, 100000)):             # E q^6 has Z^24 tails: test the conditional identity
    for rep in range(3):
        W1 = np.broadcast_to(rng.standard_normal((1, n, 1)), (S, n, 1))
        W2 = rng.standard_normal((S, n, n)) / np.sqrt(n)
        R = rng.standard_normal((S, 2, n)) / n
        a1 = phi(W1[:, :, 0])
        h2 = np.einsum("sij,sj->si", W2, a1)
        G = (h2 * R[:, 0])[:, :, None] * a1[:, None, :]   # grad of f_1 wrt W2: (phi'(h2) * R_1) a1^T
        f1 = lambda c: (R[:, 0] * phi(np.einsum("sij,sj->si", W2 + c * G, a1))).sum(1)
        e = 1e-3
        T = (f1(e) - 2 * f1(0) + f1(-e)) / e ** 2         # exact: f1 is quadratic in c
        q = (W1[0, :, 0] ** 4).sum() / (4 * n)
        lhs, se = (T ** 2).mean(), (T ** 2).std() / np.sqrt(S)
        exact = 45 * q ** 6 / n
        z = (lhs - exact) / se
        ok = abs(z) < 4
        fails += not ok
        print(f"Prop 7.3 n={n}: E[T^2|W1] = {lhs:.4g} +- {se:.2g}; 45 q^6/n = {exact:.4g} (z={z:.1f})",
              "PASS" if ok else "FAIL")

# Prop 8.4: n = 1, K = 2, y = 1: E[r0^T T[r_n, r_n]] > e^-5 tanh(1/16)/(1024 pi^1.5) and = (C/4) E[d^3 tanh(Ad/2)]
S = 2000000
U, V = rng.standard_normal(S), rng.standard_normal(S)
R = rng.standard_normal((S, 2))
a1 = U ** 2 / 2
h2 = V * a1
a2 = h2 ** 2 / 2
f = R * a2[:, None]
p = np.exp(f - f.max(1, keepdims=True))
p /= p.sum(1, keepdims=True)
r = p.copy()
r[:, 0] -= 1
r0 = np.array([-0.5, 0.5])
grad = (r * R).sum(1) * h2 * a1                           # direction J^T r for the single weight W2 (n = 1)
fc = lambda c: R * (((V + c * grad) * a1) ** 2 / 2)[:, None]
e = 1e-3
Tr = (fc(e) - 2 * fc(0) + fc(-e)) / e ** 2                 # T[r, r] (eta = 1), exact for a quadratic
val = Tr @ r0
d = R[:, 0] - R[:, 1]
A, C = V ** 2 * U ** 4 / 8, V ** 2 * U ** 12 / 64
closed = C / 4 * d ** 3 * np.tanh(A * d / 2)
lb = math.exp(-5) * math.tanh(1 / 16) / (1024 * math.pi ** 1.5)
# compare the exact formula -C/2 d^3 q^2 pointwise (finite-difference vs closed form)
qd = 1 / (1 + np.exp(A * d))
pt = np.abs(val - (-C / 2 * d ** 3 * qd ** 2)).max() / np.abs(val).max()
med = np.median(val)
ok = pt < 1e-6 and closed.mean() > lb
fails += not ok
print(f"Prop 8.4: pointwise formula rel err {pt:.1e}; E (antisymmetrised closed form) = {closed.mean():.4g} "
      f"(median of raw {med:.2g}); bound {lb:.3g}", "PASS" if ok else "FAIL")

# Theorem 3.1 constant C_K, tanh (C_phi = 2, P = 1), sigma = M_x = eta = sigma_R = 1, K = 3
g = lambda q: math.prod(range(q - 1, 0, -2)) ** (1 / q)
Cp, a, Dd, d = 2.0, 2, 4, 6
def H(j, q):
    return 1.0 if j == 1 else Cp * (1 + d * g(a * q) * H(j - 1, a * q)) ** a
def E(j, q):
    if j == 0:
        return 0.0
    Nj = 2 * g(q) * Cp ** 2 * (1 + d * g(Dd * q) * H(j, Dd * q)) ** Dd
    Lj = 2 * Cp ** 2 * d ** 2 * (1 + d * (d + 1) * g(Dd) * H(j, 2 * q * Dd)) ** Dd
    return Nj + Lj * E(j - 1, 2 * q)
for Ldep in (1, 2, 3):
    CK = math.sqrt(3 * 5) * E(Ldep, 2)
    print(f"Thm 3.1: C_K(L={Ldep}) = {CK:.3g}  (needs n > C_K^2 = {CK ** 2:.2g} for a bound below 1)")
print("FAILS", fails)

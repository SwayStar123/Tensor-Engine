"""T1 item 2 counterexample: V = 2, three positions, frozen features y_u = RMSNorm(U xi_u), readout trained.

Gram K = cos(xi_u, xi_u'): K_uu' = K_uu'' = 1/2 (so K_uu' + K_uu'' = 1), K_u'u'' = 1/4. Labels: u -> 0, u', u'' -> 1.
Prediction: position u has c_u = 0 and its logits do not move at step 1 (limit), so S_u at theta_1 -> 0 for every t
(sqrt(n) S_u stays O(1)); the batch total descends. At theta_2, S_u is O(t^2) and nonzero.
Also the exact limit recursion (sign, sgd) by Gaussian formulas. Seeds fixed.
"""
import numpy as np

V = 2
labels = np.array([0, 1, 1])
xis = np.array([[1.0, 0.0, 0.0], [0.5, np.sqrt(3) / 2, 0.0], [0.5, 0.0, np.sqrt(3) / 2]])
K = xis @ xis.T
NS = (3.4445, -4.7750, 2.0315)


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def ns5(M):
    X = M / np.linalg.norm(M)
    a, b, c = NS
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X


def run(n, t, steps, opt, seed, zero_init=False):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, 3))
    x = xis @ U.T
    y = x / np.sqrt((x ** 2).mean(1, keepdims=True))
    R = np.zeros((V, n)) if zero_init else rng.standard_normal((V, n))
    m = np.zeros_like(R)
    v = np.zeros_like(R)
    out = []
    for s in range(steps + 1):
        z = y @ R.T / n
        chi = softmax(z)
        chi[np.arange(3), labels] -= 1
        out.append((chi * z).sum(1))
        if s == steps:
            break
        G = chi.T @ y  # n * dL/dR
        if opt == "sign":
            D = np.sign(G)
        elif opt == "sgd":
            D = G  # raw dL/dR = G / n with lr t*n
        elif opt == "adam":
            b1, b2 = 0.9, 0.99
            m = b1 * m + (1 - b1) * G
            v = b2 * v + (1 - b2) * G ** 2
            D = (m / (1 - b1 ** (s + 1))) / np.sqrt(v / (1 - b2 ** (s + 1)))
        elif opt == "lion":
            D = np.sign(0.9 * m + 0.1 * G)
            m = 0.99 * m + 0.01 * G
        elif opt == "muon":
            m = 0.95 * m + G
            D = ns5(m) * np.sqrt(n)
        R = R - t * D
    return out


def limit_sign(t, steps):
    """Exact n -> infinity recursion for sign descent, readout-only, Gaussian features with Gram K."""
    z = np.zeros((3, V))
    res = []
    for s in range(steps + 1):
        chi = softmax(z)
        chi[np.arange(3), labels] -= 1
        res.append((chi * z).sum(1))
        if s == steps:
            break
        for vv in range(V):
            a = chi[:, vv]
            z[:, vv] -= t * np.sqrt(2 / np.pi) * (K @ a) / np.sqrt(a @ K @ a)
    return res


def limit_sgd(t, steps):
    z = np.zeros((3, V))
    res = []
    for s in range(steps + 1):
        chi = softmax(z)
        chi[np.arange(3), labels] -= 1
        res.append((chi * z).sum(1))
        if s == steps:
            break
        z = z - t * K @ chi
    return res


print("limit recursion, sign:  S at theta_1 and theta_2 (positions u, u', u'')")
for t in [0.05, 0.2, 1.0]:
    r = limit_sign(t, 2)
    print(f"t={t}: theta_1 {np.round(r[1], 6)}  theta_2 {np.round(r[2], 6)}  S_u(theta_2)/t^2 {r[2][0] / t ** 2:.5f}")
print("limit recursion, sgd:")
for t in [0.05, 0.2, 1.0]:
    r = limit_sgd(t, 2)
    print(f"t={t}: theta_1 {np.round(r[1], 6)}  theta_2 {np.round(r[2], 6)}  S_u(theta_2)/t^2 {r[2][0] / t ** 2:.5f}")

print("\nfinite n: sqrt(n)*S_u at theta_1 (should stay O(1)), S at theta_2 vs limit; 3 seeds each")
for opt in ["sign", "adam", "lion", "sgd", "muon"]:
    for n in [10 ** 4, 10 ** 5, 10 ** 6]:
        t = 0.2
        rows = []
        for seed in range(3):
            o = run(n, t, 2, opt, seed)
            rows.append((np.sqrt(n) * o[1][0], o[2][0], o[1][1], o[1][2]))
        rows = np.array(rows)
        print(f"{opt:5s} n={n:7d}: sqrt(n) S_u(th1) {np.round(rows[:, 0], 3)}  S_u(th2) {np.round(rows[:, 1], 5)}"
              f"  S_u'(th1) {np.round(rows[:, 2], 4)}  S_u''(th1) {np.round(rows[:, 3], 4)}")

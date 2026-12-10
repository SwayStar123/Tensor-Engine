"""Referee check of T4a Lemma Q: bias-corrected Adam Q_eps is bounded by C_Q, |grad| <= (|a| + C_Q sqrt(b*)/4)/eps,
||Hess|| <= L/eps^2 off 0, and Q_eps is C^{1,1} but not C^2 at 0 (m = 1: Q'' jumps from +2/eps^2 to -2/eps^2).
Random histories, worst ratios printed (must be <= 1). Seed fixed."""
import numpy as np

rng = np.random.default_rng(7)


def coeffs(m, b1, b2):
    l = np.arange(1, m + 1)
    a = (1 - b1) * b1 ** (m - l) / (1 - b1 ** m)
    b = (1 - b2) * b2 ** (m - l) / (1 - b2 ** m)
    return a, b


def Q(g, a, b, eps):
    return g @ a / (np.sqrt((g ** 2) @ b) + eps)


def grad_hess(g, a, b, eps):
    N = np.sqrt(np.sum(b * g ** 2))
    dN = b * g / N
    d2N = (np.diag(b) - np.outer(b * g, b * g) / N ** 2) / N
    s = a @ g
    gr = a / (N + eps) - s * dN / (N + eps) ** 2
    H = (-np.outer(a, dN) - np.outer(dN, a)) / (N + eps) ** 2 - s * d2N / (N + eps) ** 2 \
        + 2 * s * np.outer(dN, dN) / (N + eps) ** 3
    return gr, H


worst = np.zeros(3)
for trial in range(20000):
    m = rng.integers(1, 7)
    b1, b2 = rng.uniform(0, 0.99), rng.uniform(0.01, 0.999)
    eps = 10 ** rng.uniform(-3, 1)
    a, b = coeffs(m, b1, b2)
    CQ, bs = np.sqrt(np.sum(a ** 2 / b)), b.max()
    L = 2 * np.linalg.norm(a) * np.sqrt(bs) + (1 + 8 / 27) * CQ * bs
    g = rng.standard_normal(m) * 10 ** rng.uniform(-4, 2) * eps
    gr, H = grad_hess(g, a, b, eps)
    worst = np.maximum(worst, [abs(Q(g, a, b, eps)) / CQ,
                               np.linalg.norm(gr) * eps / (np.linalg.norm(a) + CQ * np.sqrt(bs) / 4),
                               np.linalg.norm(H, 2) * eps ** 2 / L])
print("worst ratios (bound, grad, hess):", np.round(worst, 4))
eps, h = 0.5, 1e-4
q2 = lambda x: (Q(np.array([x + h]), *coeffs(1, .9, .99), eps) - 2 * Q(np.array([x]), *coeffs(1, .9, .99), eps)
                + Q(np.array([x - h]), *coeffs(1, .9, .99), eps)) / h ** 2
print(f"m=1, eps=0.5: Q''(+1e-3)={q2(1e-3):.4f}, Q''(-1e-3)={q2(-1e-3):.4f} (theory -/+ 2/eps^2 = -/+{2 / eps ** 2})")

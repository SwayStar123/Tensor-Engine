"""The answers' reference ("comparison") dynamics and certificates, re-implemented from the referee's re-derivation:
astra (1)-(7), sol (1)-(7). numpy only."""
from math import exp, pi, sqrt

import numpy as np

_x, _w = np.polynomial.legendre.leggauss(200)
ZN = 4.5 * (_x + 1)                                         # z in [0, 9]: the active half of a standard normal
ZW = 4.5 * _w * np.exp(-0.5 * ZN * ZN) / sqrt(2 * pi)       # weights summing to 1/2


def adam_weights(betas, t):
    """Bias-corrected first- and second-moment weights p_tk, q_tk on gradients k = 1..t."""
    out = []
    for b in betas:
        w = (1 - b) * b ** (t - np.arange(1, t + 1))
        out.append(w / (1 - b ** t))
    return out


def C(betas, t):
    p, q = adam_weights(betas, t)
    return sqrt((p * p / q).sum())


def F_single(r, chis, etas, betas, sigma1, s, eps_hat):
    """F_t(r) at t = len(chis): batch 1, probe = the training input; g_k = r chi_k X / s, X = sigma1 z_+."""
    r = np.asarray(r, float)[:, None]
    X = sigma1 * ZN[None, :]
    total = np.zeros(r.shape[0])
    for j in range(1, len(chis) + 1):
        p, q = adam_weights(betas, j)
        P, Q = float(p @ chis[:j]), sqrt(float(q @ np.square(chis[:j])))
        total += etas[j - 1] * (ZW * X * (r * X * P / s) / (np.abs(r) * X * Q / s + eps_hat)).sum(1)
    return total


def rho_ref(V, sigma1, sigma2):
    H0 = sigma1 ** 2 * sigma2 ** 2 / 2
    return V / (H0 + V)


def astra_cert(a, L, T, etas, betas, eps_hat, sigma1, sigma2, s, R, M, Mp, V, b1=0.0, slack=1.01):
    """astra (4)-(5): (e_t, r_t^-, r_t^+) at t = T, V = V_T of the reference."""
    K10, K20 = 2 * sigma1 * slack, 2 * sigma2 * slack
    budget = sum(etas[j] * C(betas, j + 1) for j in range(T))
    K1, K2 = K10 + b1, K20 + budget
    theta = a * K1 * K2
    sm = s - theta
    if sm <= 0:
        return float("inf"), -1 / (L - 1), 1.0
    ax = b1 + 2 * K10 * theta / s
    ad = R / sm * (exp(theta / sm) - 1 + 3 * theta / s)
    ag = M * (K1 * ad + R / s * ax) + Mp * (2 * R * theta / s) * (R / s) * K1
    e = K2 * ax + K1 * ag * sum(2 * etas[j] * C(betas, j + 1) / eps_hat for j in range(T))
    H0 = sigma1 ** 2 * sigma2 ** 2 / 2
    S, P = sqrt(H0 + V), sqrt(H0 / L + V)
    lo = max(P - e, 0) ** 2 / (S + e) ** 2
    hi = min(1.0, (P + e) ** 2 / (S - e) ** 2) if e < S else 1.0
    return e, (L * lo - 1) / (L - 1), (L * hi - 1) / (L - 1)


def sol_cert(a, L, T, etas, betas, eps_hat, sigma1, sigma2, s_star, R, A, M, b=0.0, slack=1.01):
    """sol (6)-(7): the half-width L e_t / (L - 1) of the enclosure of rho_T about the reference (inf: refused)."""
    budget = sum(etas[j] * C(betas, j + 1) for j in range(T))
    K1, K2 = 2 * sigma1 * slack + b, 2 * sigma2 * slack + budget
    K, s = K1 * K2, s_star / 2
    if a * K > s_star / 2:
        return float("inf")
    dx, df = 2 * K1 * a * K / s_star + b, 2 * R * a * K / s_star
    Md = R / s * exp(a * K / s)
    dd = R / s * (exp(a * K / s) - 1) + 4 * R * a * K / s ** 2
    theta = (M * df * Md + A * dd) * K1 + A * (R / s) * dx
    e = (K2 * dx + 2 * K1 * theta * sum(etas[j] * C(betas, j + 1) / eps_hat for j in range(T))) / (
        sigma1 * sigma2 / sqrt(2))
    return L * e / (L - 1) if e < 1 else float("inf")

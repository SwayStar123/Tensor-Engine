import math
import numpy as np
from scipy import special

FAILS = []


def check(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)
    if not ok:
        FAILS.append(name)


def summary():
    print(f"{len(FAILS)} FAIL" + (": " + ", ".join(FAILS) if FAILS else ""))


def gp(p, d):
    """g_p(d) = (E chi_d^p)^(1/p) (answer (2.4))."""
    return math.exp((p / 2 * math.log(2) + special.gammaln((d + p) / 2) - special.gammaln(d / 2)) / p)


def sym_unit(rng, M, k=None):
    U = rng.standard_normal((M, M) if k is None else (k, M, M))
    U = U + np.swapaxes(U, -1, -2)
    return U / np.linalg.norm(U, axis=(-2, -1), keepdims=True)


def sqrtm_psd(C):
    w, Q = np.linalg.eigh(C)
    return (Q * np.sqrt(np.clip(w, 0, None))[..., None, :]) @ np.swapaxes(Q, -1, -2)


def A_of(C, eps):
    """A(C) = D^-1/2 C^1/2, D = diag(C_tt + eps) (answer (2.1))."""
    return sqrtm_psd(C) / np.sqrt(np.diagonal(C, axis1=-2, axis2=-1) + eps)[..., :, None]


def R_of(C, eps):
    s = np.sqrt(np.diagonal(C, axis1=-2, axis2=-1) + eps)
    return C / (s[..., :, None] * s[..., None, :])


def a_consts(M, c0, eps):
    de = c0 + eps
    return (math.sqrt(M), 1 / (2 * de) + 1 / (2 * math.sqrt(c0 * de)),
            3 / (4 * de ** 2) + 1 / (2 * de ** 1.5 * math.sqrt(c0)) + 1 / (4 * de ** 0.5 * c0 ** 1.5))


def U_consts(p, M, T, d, c0, eps, tau):
    a0, a1, a2 = a_consts(M, c0, eps)
    g, g2 = gp(p, d), gp(2 * p, d)
    U0 = math.sqrt(T) * a0 * g
    U1 = a1 * g * (math.sqrt(T) + abs(tau) * a0 ** 2 * g ** 2)
    U2 = g * (math.sqrt(T) * a2 + abs(tau) * (a0 ** 2 * a2 + 3 * a0 * a1 ** 2) * g ** 2 + 4 * tau ** 2 * a0 ** 3 * a1 ** 2 * g2 ** 4)
    return U0, U1, U2


def G_consts(p, M, T, d, c0, eps, tau):
    U0, U1, U2 = U_consts(2 * p, M, T, d, c0, eps, tau)
    return U0 ** 2 / d, 2 * U0 * U1 / d, 2 * (U1 ** 2 + U0 * U2) / d


def causal_mask(B, T):
    m = np.tril(np.ones((T, T), bool))
    return np.kron(np.eye(B, dtype=bool), m)


def attn_out(C, Zq, Zk, Zv, eps, B, T, tau=None):
    """O = softmax_causal(tau Q K^T) V with Q = A(C) Zq etc. Z: (..., M, d)."""
    d = Zq.shape[-1]
    tau = 1 / d if tau is None else tau
    A = A_of(C, eps)
    Q, K, V = A @ Zq, A @ Zk, A @ Zv
    E = tau * Q @ np.swapaxes(K, -1, -2)
    E = np.where(causal_mask(B, T), E, -np.inf)
    E = E - E.max(-1, keepdims=True)
    P = np.exp(E)
    P /= P.sum(-1, keepdims=True)
    return P @ V, P

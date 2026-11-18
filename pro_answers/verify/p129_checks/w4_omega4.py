"""P129 section 6: exact theta^4 coefficient of Omega_ts = E[p_t^T R p_s] (Q = K = R, uniform causal prefixes a_t).
omega4(R, d=8) -> (T, T) matrix Omega_4, theta-free (Omega ~ Omega_0 + theta^2 Omega_2 + theta^4 Omega_4)."""
import numpy as np


def gram_moments(Q, t, s, d, mean_gram=False):
    """E[lam_ab lam_cd], lam_ab = q_a.q_b/d^2, for the monomials the pair (t,s) needs."""
    def E(a, b, c, e):
        if mean_gram:
            return Q[a, b] * Q[c, e] / d ** 2
        return (d * Q[a, b] * Q[c, e] + Q[a, c] * Q[b, e] + Q[a, e] * Q[b, c]) / d ** 3
    return dict(tttt=E(t, t, t, t), ssss=E(s, s, s, s), ttts=E(t, t, t, s), ssts=E(s, s, t, s),
                ttss=E(t, t, s, s), tsts=E(t, s, t, s))


def _cen(M, a, b):
    """(I - 1 a^T) M (I - b 1^T), rows weighted by a, columns by b."""
    return M - (M @ b)[:, None] - (a @ M)[None, :] + a @ M @ b


def _F(Um, a):
    """E h_4(x_u) for every u; x ~ N(0, Um), a.x = 0 pathwise."""
    A = np.diag(Um)
    al = a @ A
    U2 = Um * Um
    return (A * A / 8 - A * al / 4 - 0.5 * U2 @ a - 0.5 * Um @ (a * A) + al ** 2 / 4 + 0.5 * a @ U2 @ a - 0.125 * a @ (A * A))


def cond_coefficients(R, K, t, s):
    """Coefficients c_m with Omega_4(t,s) = sum_m c_m E[lam-monomial m] (U = lam_tt Ktt, V = lam_ss Kss, W = lam_ts Kts)."""
    nt, ns = t + 1, s + 1
    a, b = np.full(nt, 1 / nt), np.full(ns, 1 / ns)
    Ktt, Kss, Kts = _cen(K[:nt, :nt], a, a), _cen(K[:ns, :ns], b, b), _cen(K[:nt, :ns], a, b)
    Rts = R[:nt, :ns]
    A, B = np.diag(Ktt), np.diag(Kss)
    al, be = a @ A, b @ B
    wab = a[:, None] * b[None, :] * Rts
    c = {}
    c["tttt"] = (a * (Rts @ b)) @ _F(Ktt, a)
    c["ssss"] = (b * (Rts.T @ a)) @ _F(Kss, b)
    G = 0.5 * (A - al)[:, None] * Kts - Ktt @ (a[:, None] * Kts) - 0.5 * ((a * A) @ Kts)[None, :]
    c["ttts"] = (wab * G).sum()
    Gp = 0.5 * (B - be)[None, :] * Kts - (Kts * b[None, :]) @ Kss - 0.5 * (Kts @ (b * B))[:, None]
    c["ssts"] = (wab * Gp).sum()
    c["ttss"] = 0.25 * (wab * np.outer(A - al, B - be)).sum()
    W2 = Kts * Kts
    c["tsts"] = 0.5 * (wab * (W2 - (W2 @ b)[:, None] - (a @ W2)[None, :] + a @ W2 @ b)).sum()
    return c


def omega4(R, d=8, mean_gram=False):
    T = R.shape[0]
    out = np.zeros((T, T))
    for t in range(T):
        for s in range(t + 1):
            c, m = cond_coefficients(R, R, t, s), gram_moments(R, t, s, d, mean_gram)
            out[t, s] = out[s, t] = sum(c[k] * m[k] for k in c)
    return out


def omega2_cond(R, d=8):
    """Answer's second-order coefficient integrated with E lam = Q/d (the conditional formula is linear in the Gram)."""
    T = R.shape[0]
    out = np.zeros((T, T))
    for t in range(T):
        for s in range(t + 1):
            nt, ns = t + 1, s + 1
            a, b = np.full(nt, 1 / nt), np.full(ns, 1 / ns)
            Ht, Hs = np.eye(nt) - np.ones((nt, 1)) * a, np.eye(ns) - np.ones((ns, 1)) * b
            Ktt, Kss, Kts = Ht @ R[:nt, :nt] @ Ht.T, Hs @ R[:ns, :ns] @ Hs.T, Ht @ R[:nt, :ns] @ Hs.T
            ltt, lss, lts = R[t, t] / d, R[s, s] / d, R[t, s] / d
            A, B = ltt * np.diag(Ktt), lss * np.diag(Kss)
            M = 0.5 * (A - a @ A)[:, None] + lts * Kts + 0.5 * (B - b @ B)[None, :]
            out[t, s] = out[s, t] = (a[:, None] * b[None, :] * R[:nt, :ns] * M).sum()
    return out

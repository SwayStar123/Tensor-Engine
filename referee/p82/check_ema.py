"""Theorem 13 (EMA transfer) by simulation of the actual filters on iid gradients N(mu, Sigma_delta), delta = 1e-3
(the Theorem 9 law), t = 60 steps: d/dmu E Phi_eps(m_t) along H0 against (c/sqrt v) j_+(Sigma, eps/sqrt v), for the
plain EMA (beta = 0.95) and the engine's Muon filter, Nesterov G + mu M with M <- mu M + G (weights w_0 = 1 + mu,
w_j = mu^(j+1)): any linear filter gives c = sum w, v = sum w^2. Also prints c/sqrt(v), the factor by which the filter
raises the mean-to-noise ratio the linear response must stay small against."""
import numpy as np
from ns import phi

rng = np.random.default_rng(6)
s2 = np.sqrt(2)
Hs = [np.eye(2) / s2, np.diag([1, -1]) / s2, np.array([[0, 1], [1, 0]]) / s2, np.array([[0, 1], [-1, 0]]) / s2]
Bm = np.stack([h.ravel() for h in Hs])
delta = 1e-3
Sh = Bm.T * np.array([np.sqrt(delta), 1, 1, np.sqrt(delta)])
S = np.trace(Sh @ Sh.T)
T, N = 60, 200_000


def jplus(eps, n=N):
    g = (rng.standard_normal((n, 4)) @ Sh.T).reshape(n, 2, 2)
    h = 1e-6 * np.linalg.norm(g, axis=(1, 2))[:, None, None]
    fd = ((phi(g + h * Hs[0], eps) - phi(g - h * Hs[0], eps)) * Hs[0]).sum((1, 2)) / (2 * h[:, 0, 0])
    return fd.mean(), fd.std() / np.sqrt(n)


for beta in (0.5, 0.95):
    filters = {"EMA": (1 - beta) * beta ** np.arange(T),
               "Nesterov": np.concatenate([[1 + beta], beta ** (np.arange(1, T) + 1)])}
    for name, w in filters.items():
        c, v = w.sum(), (w ** 2).sum()
        for eps0 in (0.0, 0.03):
            eps = eps0 * np.sqrt(S)
            noise = np.einsum("j,jnk->nk", w, rng.standard_normal((T, N, 4)) @ Sh.T).reshape(N, 2, 2)
            h = 1e-4
            lhs = ((phi(noise + c * h * Hs[0], eps) - phi(noise - c * h * Hs[0], eps)) * Hs[0]).sum((1, 2)) / (2 * h)
            rhs, se = jplus(eps / np.sqrt(v))
            print(f"beta={beta} {name}: c/sqrt(v) = {c / np.sqrt(v):.3f}, eps0={eps0}: simulated {lhs.mean():+.4f} "
                  f"+- {lhs.std() / np.sqrt(N):.4f}, (10.1) {c / np.sqrt(v) * rhs:+.4f} +- {c / np.sqrt(v) * se:.4f}")
            assert abs(lhs.mean() - c / np.sqrt(v) * rhs) < 5 * np.hypot(lhs.std() / np.sqrt(N), c / np.sqrt(v) * se)
print("EMA transfer: all passed")

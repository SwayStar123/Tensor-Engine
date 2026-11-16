"""A one-hidden-layer μP toy with an exactly known limit: h = relu(W x), f = R h, R ~ N(0, 1/n^2), the step on W by SGD
at lr lam * n. Its limit tangent is P115 (22): fdot_a = -lam sum_i q_i k_ai r0_{c_i}, k_ai = <x_a, x_i> P(g_a > 0, g_i > 0),
with exact particles Z = w . X, w ~ N(0, I/d0); psi_ai(Z) = q_i <x_a, x_i> 1{Z_a > 0} 1{Z_i > 0}."""
import numpy as np


class Toy:
    def __init__(self, rng, K, n_train, n_held, d0=16, zipf=1.0, lam=1.0, x=None, labels=None):
        self.K, self.lam, self.d0 = K, lam, d0
        if x is None:
            x = rng.standard_normal((n_train + n_held, d0)) + 0.6     # a shared direction: kernels mostly positive
        self.xT, self.xH = x[:n_train], x[n_train:n_train + n_held]
        if labels is None:
            pi = 1.0 / np.arange(1, K + 1) ** zipf
            pi /= pi.sum()
            labels = rng.choice(K, size=n_train + n_held, p=pi)
        self.cT, self.dH = labels[:n_train], labels[n_train:n_train + n_held]
        self.q = np.full(n_train, 1 / n_train)
        self.v = np.full(n_held, 1 / n_held)
        self.G = self.xH @ self.xT.T                                    # <x_a, x_i>
        self.Wt = self.G * self.q[None]                                 # q_i <x_a, x_i>
        cls, inv = np.unique(self.cT, return_inverse=True)
        self.classes, self.order = cls, np.argsort(inv, kind="stable")
        self.starts = np.r_[0, np.flatnonzero(np.diff(inv[self.order])) + 1]
        self.held_col = np.array([np.searchsorted(cls, d) if d in cls else -1 for d in self.dH])
        k = self.Wt * self._orthant2(self.xH, self.xT)                   # q_i k_ai
        self.tbar = self._by_class(k)                                    # N_H x D, exact
        self.A = lam * (self.v @ (self._held(self.tbar) - self.tbar.sum(1) / K))
        self.B = lam**2 / K * (self.v @ self._cnorm(self.tbar, self.tbar))

    @staticmethod
    def _cos(a, b):
        return (a @ b.T) / np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))

    def _orthant2(self, a, b):
        return 0.25 + np.arcsin(np.clip(self._cos(a, b), -1, 1)) / (2 * np.pi)

    def _by_class(self, M):
        """Sum the last-but-trailing training axis (axis 1) by class: (N_H, N_T, ...) -> (N_H, D, ...)."""
        return np.add.reduceat(M[:, self.order], self.starts, axis=1)

    def _held(self, T):
        out = np.zeros(T.shape[0] if T.ndim == 2 else T.shape[::2])
        has = self.held_col >= 0
        out[has] = T[np.flatnonzero(has), self.held_col[has]]
        return out

    def _cnorm(self, x, y):
        """x^T C_D y over the class axis 1, C_D = I - 11^T / K."""
        return (x * y).sum(1) - x.sum(1) * y.sum(1) / self.K

    def particles(self, rng, V):
        w = rng.standard_normal((V, self.d0)) / np.sqrt(self.d0)
        return (self.xH @ w.T > 0).astype(float), (self.xT @ w.T > 0).astype(float)

    def features(self, eH, eT):
        """t_ac(Z_p): (N_H, D, V)."""
        return self._by_class(self.Wt[:, :, None] * eH[:, None, :] * eT[None, :, :])

    def estimates(self, eH, eT):
        """(gain mean, U-statistic B, plug-in B, E_R[b] of the sampled-readout particle program, mean ||F||^2)."""
        V = eH.shape[1]
        T = self.features(eH, eT)
        S = T.sum(2)
        lam, K = self.lam, self.K
        gain = lam * (self.v @ (self._held(S / V) - S.sum(1) / V / K))
        own = np.einsum("adp,adp->ap", T, T) - T.sum(1) ** 2 / K           # ||T_ap||_C^2
        ownsum = self.v @ own.sum(1)
        full = self.v @ self._cnorm(S, S)
        U = lam**2 / K * (full - ownsum) / (V * (V - 1))
        plug = lam**2 / K * full / V**2
        F2 = lam**2 / K * ownsum / V
        sampled = plug + K / V * F2                                         # E_R[b | particles], derived in the report
        return gain, U, plug, sampled, F2

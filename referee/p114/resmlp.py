"""Copied unchanged from cl-referee-p83 (tools/referee_p83/resmlp.py). P83 referee: executed muP residual MLP (pre-RMSNorm blocks, final RMSNorm, untied N(0,1/n^2) readout), one SGD step
on block ELL's W_up. Exact first and second logit jets along the step by hand-written second-order forward mode
(checked against finite differences), against the width-limit kernel recursion of P83 (9.2)-(9.5), with and without
the final RMSNorm factor the answer omits. numpy only."""
import sys
import numpy as np

PHI = {"tanh": (np.tanh, lambda u: 1 / np.cosh(u) ** 2, lambda u: -2 * np.tanh(u) / np.cosh(u) ** 2),
       "silu": (lambda u: u / (1 + np.exp(-u)),
                lambda u: (lambda l: l + u * l * (1 - l))(1 / (1 + np.exp(-u))),
                lambda u: (lambda l: 2 * l * (1 - l) + u * l * (1 - l) * (1 - 2 * l))(1 / (1 + np.exp(-u))))}


class Setup:
    def __init__(self, act="tanh", L=2, ell=0, r=1, alpha=1.0, sigma=1.0, eps=0.1, eta=1.0, K=3, B=4, d0=6, seed=0):
        self.phi, self.dphi, self.ddphi = PHI[act]
        self.L, self.ell, self.r, self.alpha, self.sigma, self.eps, self.eta, self.K, self.B, self.d0 = \
            L, ell, r, alpha, sigma, eps, eta, K, B, d0
        rng = np.random.default_rng(1000 + seed)
        X = rng.standard_normal((d0, B + 1))
        self.X = X / np.sqrt((X ** 2).mean(0))          # ||x||^2 = d0: bounded inputs
        self.final = True
        self.y = np.arange(B + 1) % K                    # held-out row is column B
        self.r0 = np.full((K, B + 1), 1 / K)
        self.r0[self.y, np.arange(B + 1)] -= 1

    # ---------- width limit ----------
    def _gauss2(self, C, f, g, m=80):
        x, w = np.polynomial.hermite_e.hermegauss(m)
        w = w / w.sum()
        P = C.shape[0]
        out = np.empty((P, P))
        for a in range(P):
            for b in range(P):
                caa, cbb, cab = C[a, a], C[b, b], C[a, b]
                l11 = np.sqrt(caa)
                l21 = cab / l11
                l22 = np.sqrt(max(cbb - l21 ** 2, 0.0))
                u = l11 * x[:, None]
                v = l21 * x[:, None] + l22 * x[None, :]
                out[a, b] = (w[:, None] * w[None, :] * f(u) * g(v)).sum()
        return out

    def limit(self, final_norm=True):
        s2, al2 = self.sigma ** 2, self.alpha ** 2
        Q = s2 * self.X.T @ self.X / self.d0
        V = None
        for j in range(self.L):
            s = np.sqrt(np.diag(Q) + self.eps)
            N = Q / np.outer(s, s)
            A = self._gauss2(s2 * N, self.phi, self.phi)
            Ad = self._gauss2(s2 * N, self.dphi, self.dphi)
            if j == self.ell:
                V = al2 * s2 * Ad * N
            elif j > self.ell:
                V = V * (1 + al2 * s2 * s2 * Ad / np.outer(s, s))
            Q = Q + al2 * s2 * A
        sL = np.sqrt(np.diag(Q) + self.eps)
        k = self.eta * V / (np.outer(sL, sL) if final_norm else 1.0)
        B = self.B
        T = -(k[B, :B] * self.r0[:, :B]).sum(1) / B
        H0 = np.eye(self.K) / self.K - 1 / self.K ** 2
        return dict(k=k, T=T, b=T @ H0 @ T, a=-self.r0[:, B] @ T)

    # ---------- executed network, S seeds at once ----------
    def draw(self, n, S, rng):
        m = self.r * n
        g = rng.standard_normal
        W0 = g((S, n, self.d0)) * self.sigma / np.sqrt(self.d0)
        U = [g((S, m, n)) * self.sigma / np.sqrt(n) for _ in range(self.L)]
        D = [g((S, n, m)) * self.sigma / np.sqrt(m) for _ in range(self.L)]
        R = g((S, self.K, n)) / n
        return W0, U, D, R

    def _norm2(self, z, zd, zdd):
        n = z.shape[1]
        mu = (z * z).sum(1, keepdims=True) / n
        s = np.sqrt(mu + self.eps)
        y = z / s
        if zd is None:
            return s, y, None, None
        mud = 2 * (z * zd).sum(1, keepdims=True) / n
        mudd = 2 * ((zd * zd).sum(1, keepdims=True) + (z * zdd).sum(1, keepdims=True)) / n
        sd = mud / (2 * s)
        sdd = mudd / (2 * s) - mud ** 2 / (4 * s ** 3)
        yd = zd / s - z * sd / s ** 2
        ydd = zdd / s - 2 * zd * sd / s ** 2 - z * sdd / s ** 2 + 2 * z * sd ** 2 / s ** 3
        return s, y, yd, ydd

    def forward(self, W, X, Delta=None):
        """Logits; with Delta (a perturbation of U[ell]) also their first and second derivatives along U[ell] + c Delta."""
        W0, U, D, R = W
        z = W0 @ X
        zd = zdd = None
        cache = []
        for j in range(self.L):
            s, y, yd, ydd = self._norm2(z, zd, zdd)
            h = U[j] @ y
            cache.append((s, y, h))
            if Delta is not None and j == self.ell:
                hd, hdd = Delta @ y, np.zeros_like(h)
                zd, zdd = np.zeros_like(z), np.zeros_like(z)
            elif zd is not None:
                hd, hdd = U[j] @ yd, U[j] @ ydd
            if zd is not None:
                zd = zd + self.alpha * D[j] @ (self.dphi(h) * hd)
                zdd = zdd + self.alpha * D[j] @ (self.ddphi(h) * hd ** 2 + self.dphi(h) * hdd)
            z = z + self.alpha * D[j] @ self.phi(h)
        s, y, yd, ydd = self._norm2(z, zd, zdd) if self.final else (np.ones_like(z[:, :1]), z, zd, zdd)
        cache.append((s, y, z))
        if Delta is None:
            return R @ y, cache
        return R @ y, R @ yd, R @ ydd

    def grad(self, W, cache, resid):
        """Gradient of (1/B) sum_i CE over the training columns wrt U[ell], given residuals (S, K, B)."""
        W0, U, D, R = W
        n = R.shape[2]
        s, y, z = cache[-1]
        gy = R.transpose(0, 2, 1) @ resid / self.B
        gz = gy / s - z * (z * gy).sum(1, keepdims=True) / (n * s ** 3) if self.final else gy
        for j in range(self.L - 1, self.ell - 1, -1):
            sj, yj, hj = cache[j]
            gh = self.dphi(hj) * (self.alpha * D[j].transpose(0, 2, 1) @ gz)
            if j == self.ell:
                return gh @ yj.transpose(0, 2, 1)
            zj = yj * sj
            gyj = U[j].transpose(0, 2, 1) @ gh
            gz = gz + gyj / sj - zj * (zj * gyj).sum(1, keepdims=True) / (n * sj ** 3)

    def jets(self, W):
        """Per seed: held-out logits f, T_n, W_n, W_n^0 (training residuals replaced by r0)."""
        B = self.B
        f, cache = self.forward(W, self.X)
        ftr = f[:, :, :B]
        p = np.exp(ftr - ftr.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        r = p.copy()
        r[:, self.y[:B], np.arange(B)] -= 1
        tcache = [(s[:, :, :B], y[:, :, :B], h[:, :, :B]) for s, y, h in cache]
        out = {"f": f[:, :, B]}
        Xh = self.X[:, B:]
        for tag, res in (("", r), ("0", np.broadcast_to(self.r0[:, :B], r.shape))):
            Delta = -self.eta * self.grad(W, tcache, res)
            _, T, Wn = self.forward(W, Xh, Delta)
            out["T" + tag], out["W" + tag] = T[:, :, 0], Wn[:, :, 0]
        return out


def stats(st, out, lim):
    K = st.K
    f, T, Wn, W0 = out["f"], out["T"], out["W"], out["W0"]
    p = np.exp(f - f.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    rr = p.copy()
    rr[:, st.y[st.B]] -= 1
    H = np.einsum("sa,ab->sab", p, np.eye(K)) - np.einsum("sa,sb->sab", p, p)
    b = np.einsum("sa,sab,sb->s", T, H, T) + (rr * Wn).sum(1)
    return dict(dT2=((T - lim["T"]) ** 2).sum(1), T=T, Wraw=Wn, T4=((T ** 2).sum(1)) ** 2, W2=(Wn ** 2).sum(1),
                dW=np.sqrt(((Wn - W0) ** 2).sum(1)), b=b, a=-(rr * T).sum(1), nc=(rr * Wn).sum(1))

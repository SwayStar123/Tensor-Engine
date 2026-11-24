"""Toys for the shared-lr weight functional. Batched over K lr-configs (paired data across configs)."""
import numpy as np

B1, B2, EPS = 0.9, 0.95, 1e-8


def sched(T):
    t = np.arange(T)
    w = max(1, int(round(0.02 * T)))
    cos = 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * np.clip((t - w) / max(1, T - w), 0, 1)))
    return np.where(t < w, (t + 1) / w, cos)


class Adam:
    def __init__(self, params):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def dirs(self, grads):
        self.t += 1
        out = []
        for i, g in enumerate(grads):
            self.m[i] = B1 * self.m[i] + (1 - B1) * g
            self.v[i] = B2 * self.v[i] + (1 - B2) * g * g
            mh = self.m[i] / (1 - B1 ** self.t)
            vh = self.v[i] / (1 - B2 ** self.t)
            out.append(mh / (np.sqrt(vh) + EPS))
        return out


def zipf(V, a=1.0):
    p = 1.0 / np.arange(1, V + 1) ** a
    return p / p.sum()


class LinToy:
    """(a) embedding table E (V x n) -> read W (m x n), quadratic loss. Groups: [E, W]."""
    G = 2
    names = ["E", "W"]

    def __init__(self, V=64, n=32, m=8, P=32, T=128, tau=1.0, w_std=None, zipf_a=1.0, task_seed=0):
        self.V, self.n, self.m, self.P, self.T, self.tau = V, n, m, P, T, tau
        self.p = zipf(V, zipf_a)
        rng = np.random.default_rng(1000 + task_seed)
        self.A = rng.standard_normal((V, m))
        self.w_std = 1.0 / n if w_std is None else w_std
        self.s = sched(T)

    def init(self, seed, K):
        rng = np.random.default_rng(seed)
        E = rng.standard_normal((self.V, self.n))
        W = rng.standard_normal((self.m, self.n)) * self.w_std
        return [np.repeat(E[None], K, 0), np.repeat(W[None], K, 0)], rng

    def poploss(self, params):
        E, W = params
        r = E @ np.swapaxes(W, 1, 2) - self.A
        return 0.5 * np.einsum("v,kvm->k", self.p, r * r) / self.m

    def grads(self, params, rng):
        E, W = params
        idx = rng.choice(self.V, size=self.P, p=self.p)
        y = self.A[idx] + self.tau * rng.standard_normal((self.P, self.m))
        X = E[:, idx, :]
        r = (X @ np.swapaxes(W, 1, 2) - y) / (self.P * self.m)
        gW = np.swapaxes(r, 1, 2) @ X
        gX = r @ W
        O = np.zeros((self.V, self.P))
        O[idx, np.arange(self.P)] = 1.0
        return [O @ gX, gW]


class MlpToy:
    """(b) E (V x n) -> relu(W1 x) -> softmax head W2 (C x n). Groups: [E, W1, W2]. Loss: population CE minus entropy."""
    G = 3
    names = ["E", "W1", "W2"]

    def __init__(self, V=64, n=32, C=16, P=32, T=128, sharp=2.0, zipf_a=1.0, task_seed=0, head_std=0.0):
        self.V, self.n, self.C, self.P, self.T = V, n, C, P, T
        self.p = zipf(V, zipf_a)
        rng = np.random.default_rng(2000 + task_seed)
        lg = sharp * rng.standard_normal((V, C))
        q = np.exp(lg - lg.max(1, keepdims=True))
        self.q = q / q.sum(1, keepdims=True)
        self.cum = np.cumsum(self.q, 1)
        self.ent = -(self.q * np.log(self.q)).sum(1)
        self.head_std = head_std
        self.s = sched(T)

    def init(self, seed, K):
        rng = np.random.default_rng(seed)
        E = rng.standard_normal((self.V, self.n))
        W1 = rng.standard_normal((self.n, self.n)) * np.sqrt(2.0 / self.n)
        W2 = rng.standard_normal((self.C, self.n)) * self.head_std
        return [np.repeat(a[None], K, 0) for a in (E, W1, W2)], rng

    def _fwd(self, E_rows, W1, W2):
        pre = E_rows @ np.swapaxes(W1, 1, 2)
        h = np.maximum(pre, 0)
        z = h @ np.swapaxes(W2, 1, 2) / np.sqrt(self.n)
        z = z - z.max(-1, keepdims=True)
        pi = np.exp(z)
        pi /= pi.sum(-1, keepdims=True)
        return pre, h, pi

    def poploss(self, params):
        E, W1, W2 = params
        _, _, pi = self._fwd(E, W1, W2)
        ce = -(self.q[None] * np.log(pi + 1e-300)).sum(-1)
        return np.einsum("v,kv->k", self.p, ce - self.ent[None])

    def grads(self, params, rng):
        E, W1, W2 = params
        idx = rng.choice(self.V, size=self.P, p=self.p)
        u = rng.random(self.P)
        y = (u[:, None] > self.cum[idx]).sum(1).clip(max=self.C - 1)
        X = E[:, idx, :]
        pre, h, pi = self._fwd(X, W1, W2)
        d = pi.copy()
        d[:, np.arange(self.P), y] -= 1.0
        d /= self.P * np.sqrt(self.n)
        gW2 = np.swapaxes(d, 1, 2) @ h
        dh = (d @ W2) * (pre > 0)
        gW1 = np.swapaxes(dh, 1, 2) @ X
        gX = dh @ W1
        O = np.zeros((self.V, self.P))
        O[idx, np.arange(self.P)] = 1.0
        return [O @ gX, gW1, gW2]


def run(toy, log2lr, seed):
    """log2lr: (K, G) per-group log2 learning rates. Returns final population loss (K,)."""
    K = log2lr.shape[0]
    params, rng = toy.init(seed, K)
    opt = Adam(params)
    lr = 2.0 ** log2lr
    for t in range(toy.T):
        d = opt.dirs(toy.grads(params, rng))
        for g in range(toy.G):
            params[g] -= (lr[:, g] * toy.s[t])[:, None, None] * d[g]
    L = toy.poploss(params)
    return np.where(np.isfinite(L), L, 1e6)

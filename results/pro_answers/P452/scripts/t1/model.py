"""Small finite-n model for T1: input layer U (n x d), hidden W (n x n), relu, RMSNorm, vocabulary readout.

B*T positions share the weights. Manual backprop (raw gradients). Optimizers: sign, adam, lion, sgd.
mu-P learning rates: lr_U = t*eta_U, lr_W = t*eta_W/n (sign/adam/lion) or t*eta_W (sgd, raw grad is O(1/n)),
readout lr t*eta_R (entries move O(t); z = W_R y / n).
"""
import numpy as np


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Net:
    def __init__(self, n, d, V, rng, readout="gauss", train=("U", "W", "R"), hidden=True):
        self.n, self.d, self.V = n, d, V
        self.p = {"U": rng.standard_normal((n, d))}
        self.hidden = hidden
        if hidden:
            self.p["W"] = rng.standard_normal((n, n)) / np.sqrt(n)
        self.p["R"] = rng.standard_normal((V, n)) if readout == "gauss" else np.zeros((V, n))
        self.train = [k for k in train if k in self.p]

    def forward(self, xi):
        """xi: (P, d) inputs (unit norm). Returns cache with y (P, n), z (P, V)."""
        h = xi @ self.p["U"].T                      # (P, n)
        a = np.maximum(h, 0.0)
        x = a @ self.p["W"].T if self.hidden else h  # (P, n)
        r = np.sqrt((x ** 2).mean(axis=1, keepdims=True))
        y = x / r
        z = y @ self.p["R"].T / self.n             # (P, V)
        return dict(xi=xi, h=h, a=a, x=x, r=r, y=y, z=z)

    def grads(self, c, labels):
        n = self.n
        P = c["z"].shape[0]
        chi = softmax(c["z"])
        chi[np.arange(P), labels] -= 1.0
        g = {}
        g["R"] = chi.T @ c["y"] / n                  # dL/dR
        dy = chi @ self.p["R"] / n                   # dL/dy (P, n)
        dx = (dy - c["y"] * (c["y"] * dy).mean(axis=1, keepdims=True)) / c["r"]
        if self.hidden:
            g["W"] = dx.T @ c["a"]
            da = dx @ self.p["W"]
            dh = da * (c["h"] > 0)
        else:
            dh = dx
        g["U"] = dh.T @ c["xi"]
        return chi, dy, g


def lr_of(key, t, eta, n, opt):
    """mu-P: sign-type U: t, W: t/n, R: t; SGD (raw grads): U: t*n, W: t, R: t*n."""
    if opt == "sgd":
        return t * eta[key] * (1.0 if key == "W" else n)
    return t * eta[key] * (1.0 / n if key == "W" else 1.0)


class Opt:
    def __init__(self, kind, b1=0.9, b2=0.99, eps=1e-30):
        self.kind, self.b1, self.b2, self.eps = kind, b1, b2, eps
        self.m, self.v, self.step = {}, {}, 0

    def direction(self, g):
        """Returns per-parameter update direction U (applied as p -= lr * U)."""
        self.step += 1
        out = {}
        for k, gk in g.items():
            if self.kind == "sign":
                out[k] = np.sign(gk)
            elif self.kind == "sgd":
                out[k] = gk
            elif self.kind == "adam":
                m = self.m.get(k, 0.0) * self.b1 + (1 - self.b1) * gk
                v = self.v.get(k, 0.0) * self.b2 + (1 - self.b2) * gk ** 2
                self.m[k], self.v[k] = m, v
                mh = m / (1 - self.b1 ** self.step)
                vh = v / (1 - self.b2 ** self.step)
                den = np.sqrt(vh) + self.eps * np.abs(gk).mean()
                out[k] = np.divide(mh, den, out=np.zeros_like(mh), where=den > 0)  # 0/0 := 0
            elif self.kind == "lion":
                m = self.m.get(k, np.zeros_like(gk))
                out[k] = np.sign(self.b1 * m + (1 - self.b1) * gk)
                self.m[k] = self.b2 * m + (1 - self.b2) * gk
        return out


def descent_coeff(net, g, eta, opt):
    """Finite-n first-order change of L per unit t along step 1: sum_p (lr_p/t) <g_p, U_p>, at theta_0."""
    tot = 0.0
    for k in net.train:
        lr = lr_of(k, 1.0, eta, net.n, opt)
        U = np.sign(g[k]) if opt in ("sign", "adam", "lion") else g[k]
        tot += lr * np.sum(g[k] * U)
    return tot


def train(net, xi, labels, t, k_steps, opt_kind, eta):
    """Run k_steps updates; returns list of caches at theta_0 .. theta_{k_steps}."""
    opt = Opt(opt_kind)
    caches = []
    for m in range(k_steps + 1):
        c = net.forward(xi)
        chi, dy, g = net.grads(c, labels)
        c["chi"], c["dy"], c["g"] = chi, dy, g
        caches.append(c)
        if m == k_steps:
            break
        U = opt.direction({k: g[k] for k in net.train})
        for k in net.train:
            net.p[k] = net.p[k] - lr_of(k, t, eta, net.n, opt_kind) * U[k]
    return caches

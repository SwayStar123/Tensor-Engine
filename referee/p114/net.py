"""Executed muP pre-norm networks for the P114 referee (torch, float64, S seeds batched).

x0 = W0 X (fixed inputs X, d0 = 6), blocks x <- x + alpha F(RMSNorm_eps(x)), final RMSNorm_eps, untied readout
R ~ N(0, 1/n^2). Blocks: 'mlp' (tanh), 'swiglu', 'attn' (causal softmax, scores q.k/d_h, heads = n/d_h), 'gdn' (gated delta
rule: q, k L2-normalised per head, beta = sigmoid(W_b z), decay a = sigmoid(W_a z), per-head RMS_{eps_h} over d_v, silu
output gate, W_o). Weights N(0, 1/fan_in). B training sequences and one held-out sequence of length T; labels y = index % K.
One step on a group: SGD (eta), sign (eta/fan_in) or damped Adam g/(|g| + eps_A) (eta/fan_in, eps_A = e0/n); the logit jets
T = df/dc and W = d^2f/dc^2 along it are exact (nested forward mode), for the realised and the zero-logit residual."""
import math
import torch
from torch.func import jvp

torch.set_default_dtype(torch.float64)
D0, DH = 6, 8


def rms(x, eps, dim=-1):
    return x / torch.sqrt((x * x).mean(dim, keepdim=True) + eps)


def silu(x):
    return x * torch.sigmoid(x)


class Net:
    def __init__(self, blocks, n, S, seed, K=3, B=4, T=3, eps=0.1, eps_h=0.01, alpha=1.0, dh=DH):
        self.blocks, self.n, self.S, self.K, self.B, self.T = blocks, n, S, K, B, T
        self.eps, self.eps_h, self.alpha, self.dh, self.nh = eps, eps_h, alpha, dh, n // dh
        g = torch.Generator().manual_seed(12345)                       # data: fixed across widths and seeds
        X = torch.randn(B + 1, T, D0, generator=g)
        self.X = X / X.pow(2).mean(-1, keepdim=True).sqrt()
        self.y = torch.arange((B + 1) * T).reshape(B + 1, T) % K
        gen = torch.Generator().manual_seed(seed)
        self.gen = gen
        nh = self.nh
        shapes = {"mlp": {"up": (n, n), "down": (n, n)}, "swiglu": {"gate": (n, n), "val": (n, n), "down": (n, n)},
                  "attn": {"q": (n, n), "k": (n, n), "v": (n, n), "o": (n, n)},
                  "gdn": {"q": (n, n), "k": (n, n), "v": (n, n), "b": (nh, n), "a": (nh, n), "g": (n, n), "o": (n, n)}}
        self.P = {"W0": torch.randn(S, n, D0, generator=gen) / math.sqrt(D0)}
        for i, kind in enumerate(blocks):
            for name, (o, f) in shapes[kind].items():
                self.P[f"{i}.{name}"] = torch.randn(S, o, f, generator=gen) / math.sqrt(f)
        self.R = torch.randn(S, K, n, generator=gen) / n
        r0 = torch.full((B + 1, T, K), 1 / K)
        r0.scatter_add_(-1, self.y[..., None], -torch.ones(B + 1, T, 1))
        self.r0 = r0

    # ---------------- forward ----------------
    def lin(self, W, z):                                               # W (S,o,f), z (S,...,f)
        return torch.einsum("sof,s...f->s...o", W, z)

    def block(self, i, kind, P, x):
        z = rms(x, self.eps)
        p = lambda nm: P[f"{i}.{nm}"]
        if kind == "mlp":
            return self.lin(p("down"), torch.tanh(self.lin(p("up"), z)))
        if kind == "swiglu":
            return self.lin(p("down"), silu(self.lin(p("gate"), z)) * self.lin(p("val"), z))
        S_, Bq, T = x.shape[:3]
        heads = lambda t: t.reshape(S_, Bq, T, self.nh, self.dh)
        q, k, v = heads(self.lin(p("q"), z)), heads(self.lin(p("k"), z)), heads(self.lin(p("v"), z))
        if kind == "attn":
            sc = torch.einsum("sbthd,sbuhd->sbhtu", q, k) / self.dh
            mask = torch.ones(T, T, dtype=torch.bool).tril()
            sc = sc.masked_fill(~mask, float("-inf"))
            P_ = torch.softmax(sc, -1)
            o = torch.einsum("sbhtu,sbuhd->sbthd", P_, v)
            return self.lin(p("o"), o.reshape(S_, Bq, T, self.n))
        # gdn
        q = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-12)
        k = k / torch.clamp(k.norm(dim=-1, keepdim=True), min=1e-12)
        beta = torch.sigmoid(self.lin(p("b"), z))                         # (S,B,T,nh)
        dec = torch.sigmoid(self.lin(p("a"), z))
        St = torch.zeros(S_, Bq, self.nh, self.dh, self.dh, dtype=x.dtype)
        outs = []
        for t in range(T):
            kt, vt, qt, bt, at = k[:, :, t], v[:, :, t], q[:, :, t], beta[:, :, t, :, None, None], dec[:, :, t, :, None, None]
            Sk = torch.einsum("sbhvk,sbhk->sbhv", St, kt)
            St = at * (St - bt * Sk[..., None] * kt[..., None, :]) + bt * vt[..., None] * kt[..., None, :]
            outs.append(torch.einsum("sbhvk,sbhk->sbhv", St, qt))
        o = rms(torch.stack(outs, 2), self.eps_h)                         # per-head RMS over d_v
        o = o.reshape(S_, Bq, T, self.n) * silu(self.lin(p("g"), z))
        return self.lin(p("o"), o)

    def features(self, P, X):
        x = torch.einsum("snd,btd->sbtn", P["W0"], X)
        for i, kind in enumerate(self.blocks):
            x = x + self.alpha * self.block(i, kind, P, x)
        return rms(x, self.eps)

    def logits(self, P, X):
        return torch.einsum("skn,sbtn->sbtk", self.R, self.features(P, X))

    # ---------------- one step and its jets ----------------
    def grads(self, group, resid):
        """sum_s w_s resid_s^T df_s/dtheta over training positions (w = 1/(B T)), for one group."""
        P = {k: v.clone().requires_grad_(k == group) for k, v in self.P.items()}
        f = self.logits(P, self.X[:self.B])
        return torch.autograd.grad((f * resid).sum() / (self.B * self.T), P[group])[0]

    def residual(self):
        with torch.no_grad():
            f = self.logits(self.P, self.X)
        p = torch.softmax(f, -1)
        r = p - torch.nn.functional.one_hot(self.y, self.K)[None]
        return f, p, r

    def step(self, g, opt, group, e0):
        fan = self.P[group].shape[-1]
        if opt == "sgd":
            return -g
        if opt == "sign":
            return -torch.sign(g) / fan
        if opt == "adam":
            return -g / (g.abs() + e0 / self.n) / fan
        raise ValueError(opt)

    def jets(self, group, delta, shift=0.0):
        Xh = self.X[self.B:]
        base = {k: v for k, v in self.P.items() if k != group}

        def F(c):
            return self.logits({**base, group: self.P[group] + c * delta}, Xh)
        c0, one = torch.full((), shift), torch.ones(())
        T = jvp(F, (c0,), (one,))[1]
        W = jvp(lambda c: jvp(F, (c,), (one,))[1], (c0,), (one,))[1]
        return T[:, 0], W[:, 0]                                           # (S, T, K)

    def measure(self, group, opt, e0=1.0):
        """Per seed: a, b = GGN + NC (realised); a0, GGN0 of the zero-logit-residual step; |T|^2, |T|^4, |W|^2, |W - W0|,
        |T - T0|^2; T and the held-out logits f."""
        f, p, r = self.residual()
        H = torch.diag_embed(p) - p[..., :, None] * p[..., None, :]
        Hh, rh, ph = H[:, self.B], r[:, self.B], p[:, self.B]
        g = self.grads(group, r[:, :self.B])
        g0 = self.grads(group, self.r0[None, :self.B].expand(self.S, -1, -1, -1))
        T, W = self.jets(group, self.step(g, opt, group, e0))
        T0, W0 = self.jets(group, self.step(g0, opt, group, e0))
        H0 = torch.eye(self.K) / self.K - 1 / self.K ** 2
        a = -(rh * T).sum(-1).mean(-1)
        ggn = torch.einsum("stk,stkl,stl->st", T, Hh, T).mean(-1)
        nc = (rh * W).sum(-1).mean(-1)
        ggn0 = torch.einsum("stk,kl,stl->st", T0, H0, T0).mean(-1)
        a0 = -(self.r0[self.B][None] * T0).sum(-1).mean(-1)
        flat = lambda t: t.reshape(self.S, -1)
        return dict(a=a, b=ggn + nc, ggn=ggn, nc=nc, a0=a0, ggn0=ggn0, T2=flat(T).pow(2).sum(-1),
                    T4=flat(T).pow(2).sum(-1) ** 2, W2=flat(W).pow(2).sum(-1), dW=flat(W - W0).norm(dim=-1),
                    dT0=flat(T - T0).pow(2).sum(-1),
                    T=flat(T), f=flat(f[:, self.B]))

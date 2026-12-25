import torch
from torch import nn
from common import run, F


class LSTMModel(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.rnn = nn.LSTM(F, w, batch_first=True)
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        return self.head(self.rnn(x)[0])


class GRUModel(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.rnn = nn.GRU(F, w, batch_first=True)
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        return self.head(self.rnn(x)[0])


class LoopRNN(nn.Module):
    """Elman recurrence as a python loop: W_h tied across the T steps."""
    def __init__(self, w):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.rec = nn.Linear(w, w, bias=False)
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        h = torch.tanh(self.inp(x[:, 0]))
        for t in range(1, x.shape[1]):
            h = torch.tanh(self.inp(x[:, t]) + self.rec(h))
        return self.head(h)


class LoopGRU(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.xz, self.xr, self.xn = (nn.Linear(F, w, bias=False) for _ in range(3))
        self.hz, self.hr, self.hn = (nn.Linear(w, w, bias=False) for _ in range(3))
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        h = torch.tanh(self.xn(x[:, 0]))
        for t in range(1, x.shape[1]):
            xt = x[:, t]
            z = torch.sigmoid(self.xz(xt) + self.hz(h))
            r = torch.sigmoid(self.xr(xt) + self.hr(h))
            n = torch.tanh(self.xn(xt) + r * self.hn(h))
            h = (1 - z) * n + z * h
        return self.head(h)


class LoopLSTM(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.xi, self.xf, self.xg, self.xo = (nn.Linear(F, w, bias=False) for _ in range(4))
        self.hi, self.hf, self.hg, self.ho = (nn.Linear(w, w, bias=False) for _ in range(4))
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        xt = x[:, 0]
        c = torch.sigmoid(self.xi(xt)) * torch.tanh(self.xg(xt))
        h = torch.sigmoid(self.xo(xt)) * torch.tanh(c)
        for t in range(1, x.shape[1]):
            xt = x[:, t]
            i = torch.sigmoid(self.xi(xt) + self.hi(h))
            f = torch.sigmoid(self.xf(xt) + self.hf(h))
            g = torch.tanh(self.xg(xt) + self.hg(h))
            o = torch.sigmoid(self.xo(xt) + self.ho(h))
            c = f * c + i * g
            h = o * torch.tanh(c)
        return self.head(h)


class SelectiveScan(nn.Module):
    """Mamba-style diagonal selective scan, closed form: h_t = sum_s exp(-(D_t - D_s)) b_s x_s via cumsum/cumprod."""
    def __init__(self, w):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.dt = nn.Linear(w, w, bias=False)
        self.bproj = nn.Linear(w, w, bias=False)
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        u = self.inp(x)
        a = torch.sigmoid(self.dt(u))                 # per-step decay in (0, 1)
        p = torch.cumprod(a, dim=1)
        h = p * torch.cumsum(self.bproj(u) * u / p, dim=1)
        return self.head(h)


class SelectiveLoop(nn.Module):
    """The same recurrence as a loop: h_t = a_t h_{t-1} + b_t u_t."""
    def __init__(self, w):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.dt = nn.Linear(w, w, bias=False)
        self.bproj = nn.Linear(w, w, bias=False)
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        u = self.inp(x)
        a = torch.sigmoid(self.dt(u))
        w = self.bproj(u) * u
        h = w[:, 0]
        outs = [h]
        for t in range(1, x.shape[1]):
            h = a[:, t] * h + w[:, t]
            outs.append(h)
        return self.head(torch.stack(outs, dim=1))


class RWKVMix(nn.Module):
    """RWKV-4 style time-mix (WKV as num/den recurrence), loop over time."""
    def __init__(self, w):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.key = nn.Linear(w, w, bias=False)
        self.value = nn.Linear(w, w, bias=False)
        self.recept = nn.Linear(w, w, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.decay = nn.Parameter(torch.zeros(w))
        self.mix = nn.Parameter(torch.full((w,), 0.5))
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        u = self.inp(x)
        prev = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-1]], dim=1)
        m = u * self.mix + prev * (1 - self.mix)
        k = torch.exp(torch.tanh(self.key(m)))
        v = self.value(m)
        r = torch.sigmoid(self.recept(m))
        w = torch.exp(-torch.exp(self.decay))
        num = k[:, 0] * v[:, 0]
        den = k[:, 0]
        outs = [num / den]
        for t in range(1, x.shape[1]):
            num = w * num + k[:, t] * v[:, t]
            den = w * den + k[:, t]
            outs.append(num / den)
        return self.head(u + self.out(r * torch.stack(outs, dim=1)))


class LinearAttention(nn.Module):
    """Causal linear attention as a state loop: S_t = S_{t-1} + k_t v_t^T, o_t = S_t^T q_t."""
    def __init__(self, w, delta=False):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.q, self.k, self.v = (nn.Linear(w, w, bias=False) for _ in range(3))
        self.head = nn.Linear(w, 2, bias=False)
        self.delta = delta

    def forward(self, x):
        u = self.inp(x)
        q, k, v = self.q(u), self.k(u), self.v(u)
        S = torch.zeros(x.shape[0], k.shape[-1], v.shape[-1])
        outs = []
        for t in range(x.shape[1]):
            kt = k[:, t]
            if self.delta:      # delta rule: write the prediction error
                kt = kt / kt.norm(dim=-1, keepdim=True)
                err = v[:, t] - torch.einsum("bkv,bk->bv", S, kt)
                S = S + torch.einsum("bk,bv->bkv", kt, err)
            else:
                S = S + torch.einsum("bk,bv->bkv", kt, v[:, t])
            outs.append(torch.einsum("bkv,bk->bv", S, q[:, t]))
        return self.head(torch.stack(outs, dim=1))


class LinearAttentionClosed(nn.Module):
    """The same causal linear attention in closed form: o = tril(q k^T) v."""
    def __init__(self, w):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.q, self.k, self.v = (nn.Linear(w, w, bias=False) for _ in range(3))
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        u = self.inp(x)
        scores = torch.tril(self.q(u) @ self.k(u).transpose(1, 2))
        return self.head(scores @ self.v(u))


if __name__ == "__main__":
    for name, build in [("nn.LSTM", LSTMModel), ("nn.GRU", GRUModel), ("loop Elman", LoopRNN), ("loop GRU", LoopGRU),
                        ("loop LSTM", LoopLSTM), ("selective scan (cumprod/cumsum)", SelectiveScan),
                        ("selective scan (loop)", SelectiveLoop), ("RWKV time-mix", RWKVMix),
                        ("linear attention (loop)", LinearAttention),
                        ("delta rule (loop)", lambda w: LinearAttention(w, delta=True)),
                        ("linear attention (closed)", LinearAttentionClosed)]:
        run(name, build)

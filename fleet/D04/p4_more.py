import torch
from torch import nn
import torch.nn.functional as Fn
from common import run, F, T


class TiedReadout(nn.Module):
    """Elman loop whose readout is the input matrix transposed (tied across the first and last step)."""
    def __init__(self, w):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.rec = nn.Linear(w, w, bias=False)

    def forward(self, x):
        h = torch.tanh(self.inp(x[:, 0]))
        for t in range(1, x.shape[1]):
            h = torch.tanh(self.inp(x[:, t]) + self.rec(h))
        return Fn.linear(h, self.inp.weight.t())


class UntiedReadout(TiedReadout):
    def __init__(self, w):
        super().__init__(w)
        self.out = nn.Linear(w, F, bias=False)

    def forward(self, x):
        h = torch.tanh(self.inp(x[:, 0]))
        for t in range(1, x.shape[1]):
            h = torch.tanh(self.inp(x[:, t]) + self.rec(h))
        return self.out(h)


class LinAttn(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.q, self.k, self.v = (nn.Linear(w, w, bias=False) for _ in range(3))
        self.head = nn.Linear(w, 2, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(T, T)))


class LinAttnClosed(LinAttn):   # o_t = sum_{s<=t} (q_t . k_s) v_s
    def forward(self, x):
        u = self.inp(x)
        scores = (self.q(u) @ self.k(u).transpose(1, 2)) * self.mask
        return self.head(scores @ self.v(u))


class LinAttnLoop(LinAttn):     # S_t = S_{t-1} + k_t v_t^T, o_t = S_t^T q_t
    def forward(self, x):
        u = self.inp(x)
        q, k, v = self.q(u), self.k(u), self.v(u)
        S = k[:, 0].unsqueeze(2) @ v[:, 0].unsqueeze(1)
        outs = [(q[:, 0].unsqueeze(1) @ S).squeeze(1)]
        for t in range(1, x.shape[1]):
            S = S + k[:, t].unsqueeze(2) @ v[:, t].unsqueeze(1)
            outs.append((q[:, t].unsqueeze(1) @ S).squeeze(1))
        return self.head(torch.stack(outs, dim=1))


class LinAttnLoopSum(LinAttn):  # the same read, unrolled as explicit dot products: o_t = sum_{s<=t} (q_t.k_s) v_s
    def forward(self, x):
        u = self.inp(x)
        q, k, v = self.q(u), self.k(u), self.v(u)
        outs = []
        for t in range(x.shape[1]):
            o = (q[:, t] * k[:, 0]).sum(-1, keepdim=True) * v[:, 0]
            for s in range(1, t + 1):
                o = o + (q[:, t] * k[:, s]).sum(-1, keepdim=True) * v[:, s]
            outs.append(o)
        return self.head(torch.stack(outs, dim=1))


class DeltaLoop(LinAttn):       # S_t = S_{t-1} + k_t (v_t - S_{t-1}^T k_t)^T, o_t = S_t^T q_t
    def forward(self, x):
        u = self.inp(x)
        q, k, v = self.q(u), self.k(u), self.v(u)
        S = k[:, 0].unsqueeze(2) @ v[:, 0].unsqueeze(1)
        outs = [(q[:, 0].unsqueeze(1) @ S).squeeze(1)]
        for t in range(1, x.shape[1]):
            err = v[:, t] - (k[:, t].unsqueeze(1) @ S).squeeze(1)
            S = S + k[:, t].unsqueeze(2) @ err.unsqueeze(1)
            outs.append((q[:, t].unsqueeze(1) @ S).squeeze(1))
        return self.head(torch.stack(outs, dim=1))


class RWKV(nn.Module):
    """RWKV-5 style time-mix with a diagonal state (no division): s_t = w s_{t-1} + k_t v_t, o_t = r_t s_t."""
    def __init__(self, w):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.key, self.value, self.recept, self.out = (nn.Linear(w, w, bias=False) for _ in range(4))
        self.decay = nn.Parameter(torch.zeros(w))
        self.mix = nn.Parameter(torch.full((w,), 0.5))
        self.head = nn.Linear(w, 2, bias=False)

    def forward(self, x):
        u = self.inp(x)
        w = torch.exp(-torch.exp(self.decay))
        r = torch.sigmoid(self.recept(u[:, 0]))
        s = self.key(u[:, 0]) * self.value(u[:, 0])
        outs = [r * s]
        for t in range(1, x.shape[1]):
            m = u[:, t] * self.mix + u[:, t - 1] * (1 - self.mix)
            s = w * s + self.key(m) * self.value(m)
            outs.append(torch.sigmoid(self.recept(m)) * s)
        return self.head(u + self.out(torch.stack(outs, dim=1)))


if __name__ == "__main__":
    for name, build in [("tied transpose readout", TiedReadout), ("untied readout", UntiedReadout),
                        ("linear attention closed (mask)", LinAttnClosed), ("linear attention loop (matrix state)", LinAttnLoop),
                        ("linear attention loop (dot products)", LinAttnLoopSum), ("delta rule loop", DeltaLoop),
                        ("RWKV diag", RWKV)]:
        run(name, build)

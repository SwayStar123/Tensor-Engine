"""Three small next-token models isolating a causal sequence mixer. Each embeds 256 token ids into width n (`tok`),
applies hidden layers, the mixer under study, a hidden width-n layer, and an untied output layer `out` to 256 logits.
ProbeScan: a prefix sum over the 16 positions (position t holds the sum of positions 0 .. t). ProbeShortConv: a causal
depthwise convolution over positions with 4 learned taps per channel. ProbeDelta: a DeltaNet layer: queries and keys
per head (n/32 heads of 32 channels) L2-normalised, a sigmoid write strength per head, the delta-rule recurrence
S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T with readout o_t = S_t^T q_t, then an output projection."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
HEAD = 32                 # channels per head (fixed): heads grow with the width
KERNEL = 4                # convolution taps (fixed)


def short_conv(x, weight):
    """Causal depthwise convolution: y_t[c] = sum_{j<K} weight[c, j] x_{t-j}[c], zero padding before the first
    position. x (B, T, *C), weight (*C, K) (tap j multiplies the input j positions back). Returns (B, T, *C)."""
    B, T = x.shape[:2]
    channels, K = tuple(weight.shape[:-1]), weight.shape[-1]
    C = math.prod(channels)
    xf = x.reshape(B, T, C).transpose(1, 2)                                     # (B, C, T)
    y = F.conv1d(F.pad(xf, (K - 1, 0)), weight.reshape(C, 1, K).flip(-1), groups=C)
    return y.transpose(1, 2).reshape(B, T, *channels)


def delta_rule(q, k, v, beta):
    """The delta-rule scan, per head: S <- S - beta_t k_t (k_t^T S) + beta_t k_t v_t^T, output o_t = S^T q_t. q, k
    (B, T, H, dk), v (B, T, H, dv), beta (B, T, H). Computed in at least float32."""
    B, T, H, dk, dv = q.shape[0], q.shape[1], q.shape[2], q.shape[-1], v.shape[-1]
    dtype = torch.float32
    for x in (q, k, v, beta):
        dtype = torch.promote_types(dtype, x.dtype)
    qf, kf, vf = q.to(dtype), k.to(dtype), v.to(dtype)
    bf = beta.reshape(B, T, H, 1, 1).to(dtype)
    state = torch.zeros(B, H, dk, dv, dtype=dtype, device=q.device)
    outs = []
    for t in range(T):
        write = bf[:, t] * kf[:, t].unsqueeze(-1)
        state = state - write * torch.einsum("bhk,bhkv->bhv", kf[:, t], state).unsqueeze(-2)
        state = state + write * vf[:, t].unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], state))
    return torch.stack(outs, 1).to(v.dtype)


class ProbeScan(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        c = torch.cumsum(h, dim=1)                          # [t2]
        return self.out(self.b(c))


class ProbeShortConv(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.taps = nn.Parameter(torch.randn(width, KERNEL) / KERNEL ** 0.5)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        c = short_conv(h, self.taps)                        # [t2]
        return self.out(self.b(c))


class ProbeDelta(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.heads = width // HEAD
        self.tok = nn.Embedding(VOCAB, width)
        self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.beta = nn.Linear(width, self.heads, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx)
        shape = (B, T, self.heads, HEAD)
        q = F.normalize(self.q(x).view(shape), dim=-1)      # [t1]
        k = F.normalize(self.k(x).view(shape), dim=-1)      # [t2]
        v = self.v(x).view(shape)                           # [t3]
        beta = torch.sigmoid(self.beta(x))                  # [t4]
        o = delta_rule(q, k, v, beta=beta)                  # [t5]
        return self.out(self.o(o.reshape(B, T, -1)))

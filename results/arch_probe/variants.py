"""Minimal-variant bisection of each rejection: which single op in the model is the blocker."""
import sys
sys.path.insert(0, "results/arch_probe")
import torch, torch.nn as nn, torch.nn.functional as F
import models as M
from tryit import try_
tok = lambda _m: (torch.randint(0, M.V, (2, M.T)),)
seqf = lambda _m: (torch.randn(2, M.T, 6),)
L = {"tokens": "BT"}

class Wrap(nn.Module):
    def __init__(s, f, *ms):
        super().__init__(); s.ms = nn.ModuleList(ms); s.f = f
    def forward(s, tokens): return s.f(s.ms, tokens)

def lm(w, fn, *extra):   # embedding -> fn -> head
    return Wrap(lambda ms, t: ms[2](fn(ms, ms[0](t))), nn.Embedding(M.V, w), nn.Identity(), nn.Linear(w, M.V, bias=False), *extra)

print("== elementwise / tensor ops on a plain LM (is the op itself supported?)")
for name, fn in {
    "torch.exp": lambda ms, h: torch.exp(h),
    "x.exp()": lambda ms, h: h.exp(),
    "torch.cumsum": lambda ms, h: torch.cumsum(h, dim=1),
    "torch.cumprod": lambda ms, h: torch.cumprod(torch.sigmoid(h), dim=1),
    "F.softplus": lambda ms, h: F.softplus(h),
    "torch.sigmoid": lambda ms, h: torch.sigmoid(h),
    "torch.tanh": lambda ms, h: torch.tanh(h),
    "F.silu": lambda ms, h: F.silu(h),
    "torch.log": lambda ms, h: torch.log(torch.sigmoid(h)),
    "torch.roll(h,1,dim=1)": lambda ms, h: torch.roll(h, 1, 1),
    "torch.stack of T slices": lambda ms, h: torch.stack([h[:, i] for i in range(M.T)], dim=1),
    "x.chunk(2)": lambda ms, h: torch.cat([h.chunk(2, -1)[0] * h.chunk(2, -1)[1]] * 2, -1),
    "x*x (square)": lambda ms, h: h * h,
    "h.sum(-1,keepdim)": lambda ms, h: h - h.sum(-1, keepdim=True),
    "h.transpose(1,2).transpose(1,2)": lambda ms, h: h.transpose(1, 2).transpose(1, 2),
    "x.shape unpack (b,t,_)": lambda ms, h: h.view(h.shape[0], h.shape[1], -1),
    "x[:, :t] runtime t": lambda ms, h: h[:, :h.shape[1]],
    "torch.zeros(b,..)+h": lambda ms, h: h + torch.zeros(h.shape[0], M.T, h.shape[-1]),
    "randn_like noise": lambda ms, h: h + torch.randn_like(h),
    "F.normalize": lambda ms, h: F.normalize(h, dim=-1),
    "torch.sqrt": lambda ms, h: torch.sqrt(h * h + 1),
    "torch.abs": lambda ms, h: h.abs(),
    "x.pow(2)": lambda ms, h: h.pow(2),
}.items():
    try_(name, lambda w, fn=fn: lm(w, fn), tok, L)

print("== 1 Mamba bisect")
sg = torch.sigmoid
try_("loop, conv trim [:t], exp", M.mamba("loop"), tok, L)
try_("loop, conv trim [:T], exp", M.mamba("loop", conv="T"), tok, L)
try_("loop, conv padleft, exp", M.mamba("loop", conv="padleft"), tok, L)
try_("loop, no conv, exp", M.mamba("loop", conv="none"), tok, L)
try_("loop, no conv, sigmoid for exp", M.mamba("loop", conv="none", expfn=sg), tok, L)
try_("loop, conv [:T], sigmoid for exp", M.mamba("loop", conv="T", expfn=sg), tok, L)
try_("loop, conv padleft, sigmoid for exp", M.mamba("loop", conv="padleft", expfn=sg), tok, L)
try_("cumprod, no conv, sigmoid for exp", M.mamba("cumprod", conv="none", expfn=sg), tok, L)
try_("logcumsum, no conv, sigmoid for exp", M.mamba("logcumsum", conv="none", expfn=sg), tok, L)
print("== 1 Mamba bisect 2 (A_log constant init)")
for mode in ("loop", "cumprod", "logcumsum"):
    try_(f"{mode}, no conv, const A_log, exp", M.mamba(mode, conv="none", const_A=True), tok, L)
    try_(f"{mode}, no conv, const A_log, sigmoid-for-exp", M.mamba(mode, conv="none", const_A=True, expfn=sg), tok, L)
try_("loop, conv[:T], const A_log, sigmoid-for-exp", M.mamba("loop", conv="T", const_A=True, expfn=sg), tok, L)
try_("loop, conv padleft, const A_log, sigmoid-for-exp", M.mamba("loop", conv="padleft", const_A=True, expfn=sg), tok, L)

print("== 1/2 minimal diagonal scan h_t = a_t*h_(t-1) + b_t (3-D tensors only)")
class Scan(nn.Module):
    def __init__(s, w, mode):
        super().__init__(); s.mode = mode
        s.emb = nn.Embedding(M.V, w); s.a = nn.Linear(w, w); s.b = nn.Linear(w, w); s.head = nn.Linear(w, M.V, bias=False)
    def forward(s, tokens):
        x = s.emb(tokens); a = torch.sigmoid(s.a(x)); b = s.b(x)
        if s.mode in ("loop_index", "loop_unbind_stack", "loop_index_cat"):
            h = torch.zeros_like(b[:, 0]); outs = []
            ai, bi = (a.unbind(1), b.unbind(1)) if s.mode == "loop_unbind_stack" else (None, None)
            for i in range(M.T):
                h = (ai[i] * h + bi[i]) if ai else a[:, i] * h + b[:, i]
                outs.append(h)
            y = torch.stack(outs, 1) if s.mode != "loop_index_cat" else torch.cat([o.unsqueeze(1) for o in outs], 1)
        elif s.mode == "loop_first_step_peeled":
            h = b[:, 0]; outs = [h]
            for i in range(1, M.T):
                h = a[:, i] * h + b[:, i]; outs.append(h)
            y = torch.stack(outs, 1)
        elif s.mode == "cumsum":
            y = torch.cumsum(b * a, 1)
        elif s.mode == "cumprod":
            y = torch.cumprod(a, 1) * b
        elif s.mode == "matmul_decay_matrix":      # parallel form with a fixed (T,T) lower-triangular buffer
            D = torch.tril(torch.ones(M.T, M.T)) * 0.5
            y = D @ (a * b)
        elif s.mode == "causal_conv_as_linear_over_T":
            y = torch.einsum("ts,bsd->btd", torch.tril(torch.ones(M.T, M.T)), a * b)
        return s.head(y)
for mode in ("loop_index", "loop_unbind_stack", "loop_index_cat", "loop_first_step_peeled", "cumsum", "cumprod",
             "matmul_decay_matrix", "causal_conv_as_linear_over_T"):
    try_(mode, lambda w, mode=mode: Scan(w, mode), tok, L)

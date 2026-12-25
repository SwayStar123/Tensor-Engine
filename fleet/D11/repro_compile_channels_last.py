import torch
from torch import nn
import torch.nn.functional as F
from common import *
import tensor_engine as te

# F: attention with a finfo(dtype).min mask, f32 trace, bf16 autocast run
class Attn(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Linear(8, width, bias=False)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        h = self.emb(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        logits = q @ k.transpose(-1, -2) / q.shape[-1]
        T = x.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        logits = logits.masked_fill(~causal, torch.finfo(logits.dtype).min)
        return self.head(logits.softmax(-1) @ v)
XS = torch.randn(4, 6, 8)
exs = lambda m: (XS.to(next(m.parameters()).dtype),)
kws = dict(widths=(4, 8), layouts={"x": "BTF"}, objective=MSE)
ta = attempt("F1 trace masked attention f32", lambda: trace(Attn, exs, **kws))
if ta:
    print("kinds", [o.kind for o in ta.graph.ops])
    def f2():
        d = derive_for(ta.graph, ADAM); r = parameterize(d, ADAM)
        model = Attn(64); sc = {"width": 64}
        ta.apply_multipliers(model, r, sc, factors=d.factors, branches=factor_branches(d)); ta.init_(model, r, sc)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(XS)
            h = model.emb(XS); lg = model.q(h) @ model.k(h).transpose(-1, -2)
        return f"logits dtype under autocast {lg.dtype}; mask fill {torch.finfo(lg.dtype).min:.3g} (traced {torch.finfo(torch.float32).min:.3g}); out finite {bool(out.isfinite().all())}"
    attempt("F2 f32 trace, bf16 autocast run", f2)
with torch.autocast("cpu", dtype=torch.bfloat16):
    attempt("F3 trace masked attention under bf16 autocast", lambda: trace(Attn, exs, **kws))

# G: channels_last conv
class Conv(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c1 = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.c2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        return self.head(torch.relu(self.c2(torch.relu(self.c1(x)))).mean((2, 3)))
XI = torch.randn(8, 3, 6, 6)
kwi = dict(widths=(4, 8), layouts={"x": "BCHW"}, objective=MSE)
tc = attempt("G1 trace conv contiguous", lambda: trace(Conv, lambda m: (XI,), **kwi))
attempt("G2 contiguous trace, channels_last target at setup", lambda: type(setup(lambda w: Conv(w).to(memory_format=torch.channels_last), tc)[0]).__name__)
tcl = attempt("G3 trace channels_last builds+input", lambda: trace(lambda w: Conv(w).to(memory_format=torch.channels_last), lambda m: (XI.to(memory_format=torch.channels_last),), **kwi))
def g4():
    model, opt, _, _ = setup(Conv, tc)
    model.to(memory_format=torch.channels_last)
    opt.zero_grad(); model(XI.to(memory_format=torch.channels_last)).square().mean().backward(); opt.step()
    return "channels_last step taken after setup"
attempt("G4 setup then channels_last", g4)
if tcl:
    tab = lambda t: te.format_table(parameterize(derive_for(t.graph, ADAM), ADAM)).split("\n+")[0]
    print("G5 tables equal:", tab(tc) == tab(tcl))

# H: torch.compile
class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.drop = nn.Dropout(0.5)
        self.fc2 = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        return self.fc2(self.drop(torch.tanh(self.fc1(x))))
kw = dict(widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
tm = trace(MLP, lambda m: (X,), **kw)
attempt("H1 trace compiled builds", lambda: trace(lambda w: torch.compile(MLP(w)), lambda m: (X,), **kw))
attempt("H2 plain trace, compiled target at setup", lambda: type(setup(lambda w: torch.compile(MLP(w)), tm)[0]).__name__)
def h3():
    model, opt, _, _ = setup(MLP, tm)
    fast = torch.compile(model)
    opt.zero_grad(); fast(X).square().mean().backward(); opt.step()
    return "compiled step taken after setup"
attempt("H3 setup then torch.compile, step", h3)
def h4():
    model, opt, _, _ = setup(MLP, tm)
    fast = torch.compile(model)
    a = fast(X)                       # compiled in train mode
    model.eval()
    b, c = fast(X), fast(X)
    return f"after eval(): compiled forward deterministic={torch.equal(b, c)} (guard recompiles on the training flag)"
attempt("H4 compile then eval()", h4)

import math, torch, torch.nn.functional as Fn
from torch import nn
from harness import compare

def sc(s, w):
    s.t = nn.Parameter(torch.ones(()))
    s.t1 = nn.Parameter(torch.ones(1))
    s.lt = nn.Parameter(torch.zeros(()))
    s.gv = nn.Parameter(torch.ones(w))
    s.gate = nn.Parameter(torch.zeros(()))
compare("learned scalar", {
 "h*t": lambda s, h: h * s.t,
 "t*h": lambda s, h: s.t * h,
 "h*t1": lambda s, h: h * s.t1,
 "mul": lambda s, h: torch.mul(h, s.t),
 "expand": lambda s, h: h * s.t.expand_as(h),
 "h/(1/t)": lambda s, h: h / (1 / s.t),
 "view": lambda s, h: h * s.t.view(1, 1),
 "addcmul": lambda s, h: torch.addcmul(torch.zeros_like(h), h, s.t),
}, sc)
compare("learned temperature (division)", {
 "h/t": lambda s, h: h / s.t,
 "h*(1/t)": lambda s, h: h * (1 / s.t),
 "h*t.reciprocal": lambda s, h: h * s.t.reciprocal(),
 "h*t**-1": lambda s, h: h * s.t ** -1,
 "div": lambda s, h: torch.div(h, s.t),
}, sc)
compare("log temperature (CLIP)", {
 "h*exp(lt)": lambda s, h: h * s.lt.exp(),
 "exp(lt)*h": lambda s, h: torch.exp(s.lt) * h,
 "h/exp(-lt)": lambda s, h: h / torch.exp(-s.lt),
 "clamped": lambda s, h: h * s.lt.exp().clamp(max=100),
 "softplus": lambda s, h: h * Fn.softplus(s.lt),
}, sc)
compare("learned sigmoid gate (scalar)", {
 "sig(g)*h": lambda s, h: torch.sigmoid(s.gate) * h,
 "h*sig(g)": lambda s, h: h * s.gate.sigmoid(),
 "h/(1+exp(-g))": lambda s, h: h / (1 + torch.exp(-s.gate)),
 "tanh gate (Flamingo)": lambda s, h: h * torch.tanh(s.gate),
 "lerp": lambda s, h: torch.lerp(torch.zeros_like(h), h, torch.sigmoid(s.gate)),
 "mix": lambda s, h: torch.sigmoid(s.gate) * h + (1 - torch.sigmoid(s.gate)) * torch.tanh(h),
 "mix-lerp": lambda s, h: torch.lerp(torch.tanh(h), h, torch.sigmoid(s.gate)),
 "mix-rearr": lambda s, h: torch.tanh(h) + torch.sigmoid(s.gate) * (h - torch.tanh(h)),
}, sc)
compare("gain vector", {
 "h*g": lambda s, h: h * s.gv,
 "g*h": lambda s, h: s.gv * h,
 "diag": lambda s, h: h @ torch.diag(s.gv),
 "einsum": lambda s, h: torch.einsum("bn,n->bn", h, s.gv),
 "h*sig(gv)": lambda s, h: h * torch.sigmoid(s.gv),
}, sc)

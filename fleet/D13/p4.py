import math, torch, torch.nn.functional as Fn
from torch import nn
from harness import compare

def glu_extra(s, w):
    s.g = nn.Linear(w, 2 * w, bias=False)
    s.v = nn.Linear(w, w, bias=False)
    s.a = nn.Linear(w, w, bias=False)
    s.b = nn.Linear(w, w, bias=False)

for nm, act in (("sigmoid", torch.sigmoid), ("silu", Fn.silu), ("gelu", Fn.gelu)):
    compare(f"GLU[{nm}] chunk vs two linears", {
     "chunk": lambda s, h, act=act: (lambda a, b: a * act(b))(*s.g(h).chunk(2, -1)),
     "chunk-swapped-mul": lambda s, h, act=act: (lambda a, b: act(b) * a)(*s.g(h).chunk(2, -1)),
     "split": lambda s, h, act=act: (lambda a, b: a * act(b))(*s.g(h).split(h.shape[-1], -1)),
     "slice": lambda s, h, act=act: (lambda z: z[..., :h.shape[-1]] * act(z[..., h.shape[-1]:]))(s.g(h)),
     "narrow": lambda s, h, act=act: (lambda z: z.narrow(-1, 0, h.shape[-1]) * act(z.narrow(-1, h.shape[-1], h.shape[-1])))(s.g(h)),
     "unflatten": lambda s, h, act=act: (lambda z: z[..., 0] * act(z[..., 1]))(s.g(h).unflatten(-1, (-1, 2))),
     "F.glu": (lambda s, h: Fn.glu(s.g(h), -1)) if nm == "sigmoid" else (lambda s, h, act=act: (lambda a, b: a * act(b))(*torch.chunk(s.g(h), 2, dim=-1))),
    }, glu_extra)
    compare(f"GLU[{nm}] two linears", {
     "a*act(b)": lambda s, h, act=act: s.a(h) * act(s.b(h)),
     "act(b)*a": lambda s, h, act=act: act(s.b(h)) * s.a(h),
     "torch.mul": lambda s, h, act=act: torch.mul(s.a(h), act(s.b(h))),
     "F.linear": lambda s, h, act=act: Fn.linear(h, s.a.weight) * act(h @ s.b.weight.T),
     "v-proj": lambda s, h, act=act: s.v(s.a(h) * act(s.b(h))),
    }, glu_extra)

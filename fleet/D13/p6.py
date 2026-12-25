import math, torch, torch.nn.functional as Fn
from torch import nn
from harness import compare
compare("sign / STE", {
 "sign": lambda s, h: torch.sign(h),
 "sgn": lambda s, h: torch.sgn(h),
 "h/abs": lambda s, h: h / h.abs(),
 "where": lambda s, h: torch.where(h > 0, 1.0, -1.0),
 "2*(h>0)-1": lambda s, h: 2 * (h > 0).float() - 1,
 "STE detach": lambda s, h: h + (torch.sign(h) - h).detach(),
 "STE detach2": lambda s, h: (torch.sign(h) - h).detach() + h,
 "STE h-h.detach": lambda s, h: torch.sign(h).detach() + h - h.detach(),
 "STE no_grad": lambda s, h: h + _ng(lambda: torch.sign(h) - h),
 "STE tanh": lambda s, h: torch.tanh(h) + (torch.sign(h) - torch.tanh(h)).detach(),
})
def _ng(f):
    with torch.no_grad():
        return f()
compare("round / STE", {
 "round": lambda s, h: torch.round(h),
 "floor": lambda s, h: torch.floor(h),
 "STE detach": lambda s, h: h + (torch.round(h) - h).detach(),
 "STE h-h.detach": lambda s, h: torch.round(h).detach() + h - h.detach(),
 "STE sub": lambda s, h: h - (h - torch.round(h)).detach(),
 "STE floor(h+.5)": lambda s, h: h + (torch.floor(h + 0.5) - h).detach(),
 "STE no_grad": lambda s, h: h + _ng(lambda: torch.round(h) - h),
 "FSQ": lambda s, h: (lambda z: z + (torch.round(z) - z).detach())(torch.tanh(h) * 3),
 "LSQ scale": lambda s, h: (lambda z: (z + (torch.round(z) - z).detach()) / 4)(h * 4),
 "clamp STE": lambda s, h: h + (h.clamp(-1, 1) - h).detach(),
 "identity STE": lambda s, h: h + (h - h).detach(),
 "detach all": lambda s, h: h.detach(),
})
compare("where gates", {
 "where(h>0,h,0.1h)": lambda s, h: torch.where(h > 0, h, 0.1 * h),
 "leaky": lambda s, h: Fn.leaky_relu(h, 0.1),
 "max(h,.1h)": lambda s, h: torch.maximum(h, 0.1 * h),
 "relu-form": lambda s, h: torch.relu(h) - 0.1 * torch.relu(-h),
 "where const cond": lambda s, h: torch.where(torch.ones_like(h, dtype=torch.bool), h, torch.zeros_like(h)),
 "where data cond": lambda s, h: torch.where(h.detach() > 0, h, torch.zeros_like(h)),
 "where tanh/h": lambda s, h: torch.where(h > 0, torch.tanh(h), h),
 "masked_fill": lambda s, h: h.masked_fill(h < 0, 0.0),
 "heaviside": lambda s, h: h * torch.heaviside(h, torch.zeros(())),
})

import math, torch, torch.nn.functional as Fn
from torch import nn
from harness import compare
compare("pow fractional/negative", {
 "square": lambda s, h: h * h,
 "pow2": lambda s, h: h ** 2,
 "pow2.0": lambda s, h: torch.pow(h, 2.0),
 "square()": lambda s, h: h.square(),
 "exp2log|h|": lambda s, h: torch.exp(2 * torch.log(h.abs())),
})
compare("sqrt of floored", {
 "sqrt": lambda s, h: torch.sqrt(h * h + 1),
 "pow.5": lambda s, h: (h * h + 1) ** 0.5,
 "pow(1/2)": lambda s, h: torch.pow(h * h + 1, 1 / 2),
 "exp-half-log": lambda s, h: torch.exp(0.5 * torch.log(h * h + 1)),
 "1/rsqrt": lambda s, h: 1 / torch.rsqrt(h * h + 1),
 "rsqrt-mul": lambda s, h: (h * h + 1) * torch.rsqrt(h * h + 1),
})
compare("rsqrt", {
 "rsqrt": lambda s, h: h * torch.rsqrt(h * h + 1),
 "pow-.5": lambda s, h: h * (h * h + 1) ** -0.5,
 "div-sqrt": lambda s, h: h / torch.sqrt(h * h + 1),
 "div-pow": lambda s, h: h / (h * h + 1) ** 0.5,
 "reciprocal": lambda s, h: h * torch.sqrt(h * h + 1).reciprocal(),
 "exp-log": lambda s, h: h * torch.exp(-0.5 * torch.log(h * h + 1)),
 "exp-log1p": lambda s, h: h * torch.exp(-0.5 * torch.log1p(h * h)),
})
compare("pow -1 / reciprocal", {
 "div": lambda s, h: h / (h * h + 1),
 "pow-1": lambda s, h: h * (h * h + 1) ** -1,
 "reciprocal": lambda s, h: h * (h * h + 1).reciprocal(),
 "pow-1.0": lambda s, h: h * torch.pow(h * h + 1, -1.0),
 "exp-neg-log": lambda s, h: h * torch.exp(-torch.log(h * h + 1)),
})
compare("pow 1.5 / cube / frac of unfloored", {
 "cube": lambda s, h: h * h * h,
 "pow3": lambda s, h: h ** 3,
 "abs^1.5": lambda s, h: h.abs() ** 1.5,
 "abs*sqrtabs": lambda s, h: h.abs() * h.abs().sqrt(),
 "pow1.5": lambda s, h: h ** 1.5,
 "pow0.5": lambda s, h: h ** 0.5,
 "pow-1 raw": lambda s, h: h ** -1,
 "pow1/3 abs": lambda s, h: h.abs() ** (1 / 3),
 "pow0": lambda s, h: h ** 0,
 "pow1": lambda s, h: h ** 1,
})
compare("exp/log", {
 "exp(-h^2)": lambda s, h: torch.exp(-h * h),
 "exp(neg(sq))": lambda s, h: torch.exp(torch.neg(h.square())),
 "1/exp(h^2)": lambda s, h: 1 / torch.exp(h * h),
 "exp().reciprocal": lambda s, h: torch.exp(h * h).reciprocal(),
 "pow(e,-h2)": lambda s, h: math.e ** (-h * h),
 "exp2": lambda s, h: torch.exp2(-h * h / math.log(2)),
 "expm1+1": lambda s, h: torch.expm1(-h * h) + 1,
 "exp raw": lambda s, h: torch.exp(h),
 "expm1 raw": lambda s, h: torch.expm1(h),
 "log raw": lambda s, h: torch.log(h),
 "softplus": lambda s, h: Fn.softplus(h),
 "log1p-exp": lambda s, h: torch.log1p(torch.exp(h)),
 "log(1+exp)": lambda s, h: torch.log(1 + torch.exp(h)),
 "logaddexp": lambda s, h: torch.logaddexp(h, torch.zeros_like(h)),
})

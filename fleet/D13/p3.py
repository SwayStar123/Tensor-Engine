import math, torch, torch.nn.functional as Fn
from torch import nn
from harness import compare
compare("softcap", {
 "15tanh(h/15)": lambda s, h: 15 * torch.tanh(h / 15),
 "tanh(h*1/15)*15": lambda s, h: torch.tanh(h * (1 / 15)) * 15,
 "div-mul": lambda s, h: torch.tanh(h.div(15)).mul(15),
 "sigmoid-form": lambda s, h: 15 * (2 * torch.sigmoid(2 * h / 15) - 1),
 "exp-form": lambda s, h: 15 * (torch.exp(h / 15) - torch.exp(-h / 15)) / (torch.exp(h / 15) + torch.exp(-h / 15)),
 "30sig(h/7.5)-15 (nanogpt)": lambda s, h: 30 * torch.sigmoid(h / 7.5) - 15,
 "Fn.tanh/hardtanh": lambda s, h: 15 * Fn.tanh(h / 15),
})
compare("sigmoid", {
 "sigmoid": lambda s, h: torch.sigmoid(h),
 "method": lambda s, h: h.sigmoid(),
 "1/(1+exp(-h))": lambda s, h: 1 / (1 + torch.exp(-h)),
 "exp/(1+exp)": lambda s, h: torch.exp(h) / (1 + torch.exp(h)),
 "tanh-form": lambda s, h: (torch.tanh(h / 2) + 1) / 2,
 "exp(logsigmoid)": lambda s, h: torch.exp(Fn.logsigmoid(h)),
 "exp(-softplus(-h))": lambda s, h: torch.exp(-Fn.softplus(-h)),
 "softmax2": lambda s, h: torch.softmax(torch.stack([h, torch.zeros_like(h)], -1), -1)[..., 0],
 "1-sig(-h)": lambda s, h: 1 - torch.sigmoid(-h),
})
compare("silu / sigmoid self-gate", {
 "silu": lambda s, h: Fn.silu(h),
 "h*sigmoid": lambda s, h: h * torch.sigmoid(h),
 "sigmoid*h": lambda s, h: torch.sigmoid(h) * h,
 "h/(1+exp(-h))": lambda s, h: h / (1 + torch.exp(-h)),
 "h*sig(1.0*h)": lambda s, h: h * torch.sigmoid(1.0 * h),
 "h-h*sig(-h)": lambda s, h: h - h * torch.sigmoid(-h),
})
compare("gelu", {
 "gelu": lambda s, h: Fn.gelu(h),
 "erf": lambda s, h: 0.5 * h * (1 + torch.erf(h / math.sqrt(2))),
 "erf2": lambda s, h: h * 0.5 * (1.0 + torch.erf(h * (2 ** -0.5))),
 "erfc": lambda s, h: 0.5 * h * torch.erfc(-h / math.sqrt(2)),
 "ndtr": lambda s, h: h * torch.special.ndtr(h),
 "tanh-approx": lambda s, h: Fn.gelu(h, approximate="tanh"),
 "tanh-hand": lambda s, h: 0.5 * h * (1 + torch.tanh(math.sqrt(2 / math.pi) * (h + 0.044715 * h ** 3))),
 "sig1.702": lambda s, h: h * torch.sigmoid(1.702 * h),
})

import torch, torch.nn.functional as Fn
from harness import compare
compare("identity baseline", {"tanh": lambda s, h: torch.tanh(h)})
compare("clamp", {
 "clamp": lambda s, h: torch.clamp(h, -1, 1),
 "method": lambda s, h: h.clamp(min=-1, max=1),
 "hardtanh": lambda s, h: Fn.hardtanh(h),
 "minmax": lambda s, h: torch.minimum(torch.maximum(h, torch.tensor(-1.0)), torch.tensor(1.0)),
 "clamp_min_max": lambda s, h: h.clamp_min(-1).clamp_max(1),
 "where": lambda s, h: torch.where(h > 1, torch.ones_like(h), torch.where(h < -1, -torch.ones_like(h), h)),
 "relu-form": lambda s, h: torch.relu(h + 1) - torch.relu(h - 1) - 1,
})
compare("relu", {
 "relu": lambda s, h: torch.relu(h),
 "clamp_min0": lambda s, h: h.clamp(min=0),
 "where": lambda s, h: torch.where(h > 0, h, torch.zeros_like(h)),
 "where-scalar": lambda s, h: torch.where(h > 0, h, 0.0),
 "maximum": lambda s, h: torch.maximum(h, torch.zeros_like(h)),
 "mask-mul": lambda s, h: h * (h > 0),
 "mask-float": lambda s, h: h * (h > 0).float(),
 "abs-form": lambda s, h: (h + h.abs()) / 2,
 "threshold": lambda s, h: Fn.threshold(h, 0.0, 0.0),
})
compare("abs", {
 "abs": lambda s, h: h.abs(),
 "torch.abs": lambda s, h: torch.abs(h),
 "sign-mul": lambda s, h: h * torch.sign(h),
 "sqrt-sq": lambda s, h: torch.sqrt(h * h),
 "pow": lambda s, h: (h ** 2) ** 0.5,
 "relu2": lambda s, h: torch.relu(h) + torch.relu(-h),
 "where": lambda s, h: torch.where(h >= 0, h, -h),
})

"""C2b: the step bound's equality case on executed torch.optim.Adamax. PREREG named g_t = beta2^-t (growing), which
is not the equality case (it gives |step|/lr -> 1); the equality case is g_t = beta2^t, each past gradient sitting on
the decayed max. Both are run."""
import json

import torch

LR, B1, B2 = 1e-3, 0.9, 0.999


def worst(sign):
    p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    opt = torch.optim.Adamax([p], lr=LR, betas=(B1, B2))
    out = 0.0
    for t in range(5000):     # g stays far above eps = 1e-8
        p.grad = torch.full((1,), B2 ** (sign * t), dtype=torch.float64)
        before = p.item()
        opt.step()
        out = max(out, abs(p.item() - before) / LR)
    return out


print(json.dumps({"prereg_growing_max_step_over_lr": worst(-1), "decaying_max_step_over_lr": worst(1),
                  "bound": (1 - B1) / (1 - B1 / B2)}))

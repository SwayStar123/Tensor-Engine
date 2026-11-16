import torch
from tensor_engine import torch_ops
for dt in (torch.float32, torch.float64, torch.bfloat16):
    nz = tot = 0
    for seed in range(200):
        g = torch.Generator().manual_seed(seed)
        s = torch.randn(64, 8, generator=g).softmax(-1).to(dt).requires_grad_()
        v = torch.randn(64, 8, 16, generator=g).to(dt)
        out = torch_ops.route(s, v, k=1)
        (gs,) = torch.autograd.grad(out, s, torch.randn(out.shape, generator=g).to(dt))
        nz += int((gs != 0).sum()); tot += 64
    print(dt, "nonzero score-gradient entries", nz, "of", tot, "selected rows")

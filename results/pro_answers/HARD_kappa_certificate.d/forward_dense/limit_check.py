"""Check of Theorem L (forward_dense.md §4) on a coincidence pattern: the finite-width chain's mean normalised Gram
(over inits) against `limit.limit_gram`, on the held-out x step block the estimands read and on the step block."""
import torch

import chain as C
import limit as L

torch.set_num_threads(1)
ids = torch.arange(C.T)
ids[C.P + 15] = 0            # the held-out row's position 15 repeats the step row's position 0
kt_limit = L.normalised(L.limit_gram(ids, 400, torch.Generator().manual_seed(3)))
targets = C.data(0)[1]
for w, replicas in ((4, 300), (16, 80)):
    acc, a = torch.zeros(C.T, C.T, dtype=torch.float64), []
    for r in range(replicas):
        z = C.rms_norm(C.forward(w, ids, torch.Generator().manual_seed(50 + r)))
        kt = z.T @ z / z.shape[0]
        acc += kt / replicas
        a.append(C.out_kernel(kt, targets, z.shape[0])[0])
    a = torch.tensor(a)
    diff = acc - kt_limit
    print(f"w = {w}: max |mean K~ - K~_inf| on the held x step block {diff[C.P:, :C.P].abs().max():.4f} "
          f"(limit's largest entry {kt_limit[C.P:, :C.P].abs().max():.4f}; entry sd / sqrt(replicas) ~ "
          f"{(1.4 / (C.BASE * w) / replicas) ** 0.5:.4f}), on the step block {diff[:C.P, :C.P].abs().max():.4f}; "
          f"E[a_out | K~] {a.mean():.3e} +- {a.std() / replicas ** 0.5:.1e} vs limit "
          f"{C.out_kernel(kt_limit, targets)[0]:.3e}")

"""E[a], E[b] of the two forward-only roles against the virtual width w on id-disjoint rows (numerical check of
forward_dense.md §5: the no-coincidence part vanishes like 1/w). Usage: width_scan.py w replicas seed0 out.pt"""
import sys

import torch

import chain as C

torch.set_num_threads(1)
w, replicas, seed0, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows = []
for r in range(seed0, seed0 + replicas):
    ids, targets = C.data(r)
    pair = []
    for flip in (False, True):
        x = C.forward(w, ids, torch.Generator().manual_seed(10 ** 6 + r), flip=flip)
        z = C.rms_norm(x)
        kt = z.T @ z / x.shape[0]
        a_out, b_out = C.out_particles(z, targets)
        a_kern, _ = C.out_kernel(kt, targets, x.shape[0])
        a_norm, b0_norm, _ = C.norm_particles(z, targets)
        cross = kt[C.P:, :C.P]
        pair.append([a_out, b_out, a_kern, a_norm, b0_norm, cross.mean().item(), cross.pow(2).mean().item(),
                     len(torch.unique(targets))])
    rows.append(pair)
torch.save(torch.tensor(rows, dtype=torch.float64), out)

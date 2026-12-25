"""F200-V07 E2b: step-space covariance of three branches' sign steps against (2/pi) arcsin(P) (plain torch, float64).

y = sum_g W_g x_g read by one mean cross-entropy; x_g Gaussian with cross-branch correlation P per coordinate.
"""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

P = np.array([[1.0, 0.3, 0.6], [0.3, 1.0, 0.8], [0.6, 0.8, 1.0]])
N, V_OUT, SEEDS = 64, 8, 48


def run(batch, seed):
    g = torch.Generator().manual_seed(seed)
    chol = torch.tensor(np.linalg.cholesky(P))
    x = torch.einsum("gh,bhn->bgn", chol, torch.randn(batch, 3, N, generator=g, dtype=torch.float64))
    W = (torch.randn(3, V_OUT, N, generator=g, dtype=torch.float64) / math.sqrt(3 * N)).requires_grad_()
    y = torch.einsum("gvn,bgn->bv", W, x)
    F.cross_entropy(y, torch.randint(0, V_OUT, (batch,), generator=g)).backward()
    G = W.grad.flatten(1)
    s = torch.sign(G)
    rho = (G @ G.T) / torch.sqrt(torch.outer((G * G).sum(1), (G * G).sum(1)))
    return (s @ s.T / s.shape[1]).numpy(), rho.numpy()


out = {}
arc = 2 / math.pi * np.arcsin(P)
for batch in (1, 64):
    C, rho = map(np.array, zip(*(run(batch, s) for s in range(SEEDS))))
    out[batch] = dict(C_sign=C.mean(0).round(4).tolist(), C_se=(C.std(0) / math.sqrt(SEEDS)).round(4).tolist(),
                      rho_grad=rho.mean(0).round(4).tolist(), arcsine_P=arc.round(4).tolist(),
                      diff=(C.mean(0) - arc).round(4).tolist())
    print(batch, json.dumps(out[batch]))

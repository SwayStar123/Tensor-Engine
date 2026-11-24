"""Focus 4: are the groups' first-step logit rows additive in energy? Shipped dense Engine arm at init, float64, real text.
f_g = the logits' directional derivative along -lr_g sign(G_g) (group g's first Adam step; central difference), on the
training batch. Exact (answer T4.0): |sum_g f_g|^2 = sum_g |f_g|^2 + cross terms, in any metric.
Reported in the Frobenius metric and in the softmax Fisher metric at the model's own probabilities:
cross share = 1 - sum_g |f_g|^2 / |sum_g f_g|^2. Control: independent random signs in place of sign(G_g).
Also executed / first-order energy of the joint step at base lr 2^log2_lr and 2^(log2_lr - 2).
Usage: joint_rows.py width seed [law]"""
import json
import sys

import numpy as np
import torch

import common

width, seed = int(sys.argv[1]), int(sys.argv[2])
law = sys.argv[3] if len(sys.argv) > 3 else "real"
BATCH, SEQ, LOG2_LR, EPS = 8, 128, -8, 1e-3
torch.set_default_dtype(torch.float64)
model, groups, info, cfg = common.build(width, LOG2_LR, seed, BATCH, 512, SEQ)
model.double()
x, y = common.windows(np.random.default_rng(1000 + seed), BATCH, SEQ, law)
common.batch_gradient(model, x, y, BATCH)
generator = torch.Generator().manual_seed(seed)
steps = {"sign": [[-g["lr"] * torch.sign(p.grad) for p in g["params"]] for g in groups]}
steps["random"] = [[g["lr"] * (2.0 * torch.randint(0, 2, p.shape, generator=generator) - 1) for p in g["params"]] for g in groups]


@torch.no_grad()
def shifted(seq, moves, scale):
    """Logits of sequence `seq` with every (group, step list) in `moves` applied at `scale`."""
    for g, step in moves:
        for p, d in zip(g["params"], step):
            p.add_(scale * d)
    z = model(x[seq:seq + 1])[0]
    for g, step in moves:
        for p, d in zip(g["params"], step):
            p.sub_(scale * d)
    return z


out = {"width": width, "seed": seed, "law": law, "groups": len(groups)}
for kind, step in steps.items():
    k = len(groups)
    gram = {"frobenius": torch.zeros(k, k), "fisher": torch.zeros(k, k)}
    executed = {0: 0.0, -2: 0.0}
    first = 0.0
    for seq in range(BATCH):
        z0 = shifted(seq, [], 0.0)
        pi = torch.softmax(z0, -1)
        rows = torch.stack([((shifted(seq, [(g, s)], EPS) - shifted(seq, [(g, s)], -EPS)) / (2 * EPS)).flatten().float()
                            for g, s in zip(groups, step)])        # differenced in float64, stored in float32 (memory)
        gram["frobenius"] += (rows @ rows.T).double()
        weighted = rows * pi.flatten().float()
        mean = weighted.reshape(k, SEQ, -1).sum(-1)
        gram["fisher"] += (weighted @ rows.T - mean @ mean.T).double()
        if kind == "sign":
            total = rows.sum(0, dtype=torch.float64)
            first += float(total @ total)
            for shift in executed:
                dz = (shifted(seq, list(zip(groups, step)), 2.0**shift) - z0).flatten()
                executed[shift] += float(dz @ dz) / 4.0**shift
        del rows, weighted
    for metric, m in gram.items():
        total, diag = float(m.sum()), float(torch.diagonal(m).sum())
        norm = torch.sqrt(torch.diagonal(m))
        cos = (m / norm[:, None] / norm[None]).fill_diagonal_(0).sum() / (k * k - k)
        out[f"{kind}_{metric}"] = {"cross_share": 1 - diag / total, "total_over_quadrature": total / diag,
                                   "mean_pair_cosine": float(cos)}
    if kind == "sign":
        out["executed_over_first_order"] = {f"2^{LOG2_LR + s}": v / first for s, v in executed.items()}
        order = torch.argsort(torch.diagonal(gram["frobenius"]), descending=True)[:5]
        out["largest_rows"] = [(groups[i]["name"], float(gram["frobenius"][i, i] / torch.diagonal(gram["frobenius"]).sum())) for i in order]
print(json.dumps(out))

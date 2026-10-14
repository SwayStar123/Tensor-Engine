"""alpha = 1/2 attention coherence: the init attention maps on the actual Adam-moved inputs (todo P0.7.4, T1).

For attention write j (L of them) with branch factor s, Q_j = s [f_j(h1_j; theta0_j) - f_j(h0_j; theta0_j)] (the init
map on the moved input, `depth_coherence.decompose`'s prop0) and D_j = |h1_j - h0_j| (stream change at its input, all
positions and samples). Reported, float64 on the shipped `GraphModel` / `EngineOptimizer` path at imposed alpha = 1/2:

* ``K``: max over partial depths J of L |sum_{j<J} Q_j|^2 / sum_{j<J} D_j^2, the bound the depth recursion needs, and
  ``K_L`` its value at J = L;
* ``lam``: L lambda_max(B), B_ij = <Q_i, Q_j> / (D_i D_j), the stronger certificate (every weighting of the blocks);
* ``diag``: L max_j B_jj, the per-block Lipschitz part;
* ``control``: K with every block's init map replaced by block 0's (coherent by construction: must grow like L).

    python -m experiments.attention_coherence --widths 64 128 --depths 4 8 16 32 64 --steps 1 3
"""
from __future__ import annotations

import argparse
import json

import torch

from experiments.depth_coherence import BASES, build, make_batch, read, stepper, units

ATTN = "res_attn"


def changes(model, batch, us):
    """Per attention write: Q_j, the control (block 0's init map on the same inputs) and D_j (rows, flattened)."""
    old = read(model, batch, lambda name, layer: layer)
    new = read(model, batch, lambda name, layer: None)

    def stream_in(rec, k):
        return rec[us[0].residual.inputs[0].name][0] if k == 0 else rec[us[k - 1].residual.output.name][us[k - 1].layer]

    Q, C, D = [], [], []
    for k, u in enumerate(us):
        if u.residual.output.name != ATTN:
            continue
        name, i, s = u.residual.inputs[1].name, u.layer, model.factor(u.residual)

        def own(src, rest):
            return lambda n, layer: src if (n in u.params and layer == i) else rest(layer)
        Q.append(s * (read(model, batch, own(i, lambda layer: None))[name][i] - old[name][i]).flatten())
        C.append(s * (read(model, batch, own(0, lambda layer: None))[name][i]
                      - read(model, batch, own(0, lambda layer: layer))[name][i]).flatten())
        D.append((stream_in(new, k) - stream_in(old, k)).flatten().norm())
    return torch.stack(Q), torch.stack(C), torch.stack(D)


def measure(width: int, depth: int, seed: int, steps: int, lr: float) -> dict:
    """The statistics of the module docstring after ``steps`` Adam steps on one batch."""
    model, optimizer = build("transformer", "B", "adam", depth, seed, width=width / BASES["transformer"]["d_model"])
    batch = make_batch("transformer", 8, 1000 + seed)
    step = stepper(model, optimizer, lr)
    for _ in range(steps):
        step(batch)
    Q, C, D = changes(model, batch, units(model))
    L = len(D)

    def ratio(V):
        return L * V.cumsum(0).norm(dim=1).square() / D.square().cumsum(0)
    B = Q @ Q.T / torch.outer(D, D)
    return {"width": width, "L": L, "seed": seed, "steps": steps, "lr": lr, "K": ratio(Q).max().item(),
            "K_L": ratio(Q)[-1].item(), "lam": L * torch.linalg.eigvalsh(B)[-1].item(),
            "diag": L * B.diagonal().max().item(), "control": ratio(C).max().item(),
            "D_rms": (D.square().mean() / Q.shape[1]).sqrt().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--widths", type=int, nargs="+", default=[64])
    p.add_argument("--depths", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    p.add_argument("--steps", type=int, nargs="+", default=[1])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--lr", type=float, default=0.03)
    args = p.parse_args()
    for width in args.widths:
        for steps in args.steps:
            for depth in args.depths:
                for seed in args.seeds:
                    print(json.dumps(measure(width, depth, seed, steps, args.lr)), flush=True)


if __name__ == "__main__":
    main()

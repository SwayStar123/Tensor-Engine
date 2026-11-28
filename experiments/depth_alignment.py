"""How coherently do residual blocks' updates add up over depth? (validation probe)

Trains the engine-parameterised deep transformer for a few Adam steps and measures,
over the L blocks' contributions to the residual stream (branch-scale x change of each
branch output):

* mean pairwise cosine between different blocks' contributions;
* |sum| / sqrt(sum |each|^2): 1 for an incoherent (random) sum, sqrt(#blocks) if coherent.

Knobs: positions per batch (--batch, --seq) and how correlated positions are, via the
number of distinct tokens (--distinct; fewer distinct tokens = more repeats).

    python -m experiments.depth_alignment --distinct 4
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.model_zoo.models import deep_transformer

BASE = {"vocab": 256, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 256}
BASE_DEPTH = {"stream": 2}


def probe(width: float, depth: float, batch: int, seq: int, distinct: int, steps: int = 5, lr: float = 3e-3):
    graph = deep_transformer()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).cuda()
    gen = torch.Generator(device="cuda").manual_seed(1234)
    tokens = torch.randint(0, distinct, (batch, seq), device="cuda", generator=gen)
    targets = (tokens * 7 + 3) % BASE["vocab"]
    opt = torch.optim.Adam(param_groups(model, lr, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.99)))
    with torch.no_grad():
        _, before = model(tokens, record=True)
    for _ in range(steps):
        logits, _ = model(tokens)
        opt.zero_grad()
        loss_fn(logits, targets).backward()
        opt.step()
    with torch.no_grad():
        _, after = model(tokens, record=True)
    s = d.factors["res_mlp"].value({"depth": depth})
    D = torch.stack([s * (a - b).flatten() for k in ("W_down", "W_o") for a, b in zip(after[k], before[k])])
    unit = D / D.norm(dim=1, keepdim=True)
    L = len(D)
    cos = ((unit @ unit.T).sum() - L) / (L * (L - 1))
    coherence = D.sum(0).norm() / D.norm(dim=1).pow(2).sum().sqrt()
    return L, cos.item(), coherence.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--distinct", type=int, default=256)
    args = ap.parse_args()
    for depth in (1, 4, 16):
        L, cos, coherence = probe(args.width, depth, args.batch, args.seq, args.distinct)
        print(f"distinct={args.distinct:3d} positions={args.batch * args.seq:4d} blocks={L:3d}  "
              f"mean cos={cos:.3f}  coherence={coherence:.2f} (incoherent 1, coherent {L ** .5:.1f})")


if __name__ == "__main__":
    main()

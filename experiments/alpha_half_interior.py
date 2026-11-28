"""alpha = 1/2: do interior block weights need the L^-1/2 learning-rate correction? (validation)

Complete(d)P / Depth-muP at alpha = 1/2 scale every block parameter's LR by L^-1/2. The
engine's stated whole-channel depth-coherence policy determines which learning rates
receive the correction. This experiment measures that shipped parameterisation.

This trains the parameterisation for a few Adam steps at several depths and reports
the residual stream's change at the last layer (stability: should stay flat) and the
blocks' interior feature change (feature learning: flat = non-lazy, decaying = lazy).

    python -m experiments.alpha_half_interior
"""
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, Assumptions, Mono, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.model_zoo.models import deep_transformer
from experiments.depth_alignment import BASE, BASE_DEPTH

graph = deep_transformer(branch_scale=Mono.of(depth="-1/2"))


def run(d, rules, depth, distinct, steps=10, lr=3e-3, seeds=2):
    out = {"stream": 0.0, "act": 0.0, "q_norm": 0.0}
    for seed in range(seeds):
        torch.manual_seed(seed)
        m = GraphModel(graph, d, rules, Shape(BASE, {"width": 4.0, "depth": depth}, BASE_DEPTH)).cuda()
        gen = torch.Generator(device="cuda").manual_seed(1234)
        tok = torch.randint(0, distinct, (8, 32), device="cuda", generator=gen)
        tgt = (tok * 7 + 3) % 256
        opt = torch.optim.Adam(param_groups(m, lr, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.99)))
        with torch.no_grad():
            _, before = m(tok, record=True)
        for _ in range(steps):
            logits, _ = m(tok)
            opt.zero_grad()
            loss_fn(logits, tgt).backward()
            opt.step()
        with torch.no_grad():
            _, after = m(tok, record=True)
        rms = lambda a, b: (a - b).pow(2).mean().sqrt().item()  # noqa: E731
        out["stream"] += rms(after["res_mlp"][-1], before["res_mlp"][-1]) / seeds
        for k in ("act", "q_norm"):
            out[k] += sum(rms(a, b) for a, b in zip(after[k], before[k])) / len(before[k]) / seeds
    return out


def main():
    d = derive_for(graph, ADAM, Assumptions(), init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    for distinct in (256, 4):
        print(f"\n=== tokens drawn from {distinct} distinct values")
        print("engine depth-coherence policy")
        rows = {depth: run(d, rules, depth, distinct) for depth in (1, 4, 16)}
        for depth, r in rows.items():
            print(f"  L={int(2 * depth):3d}  stream change {r['stream']:.3f}  interior act {r['act']:.3f}  q_norm {r['q_norm']:.3f}")
        slope = {k: math.log(rows[16][k] / rows[1][k]) / math.log(16) for k in rows[1]}
        print("  slope " + "  ".join(f"{k} {v:+.2f}" for k, v in slope.items()))


if __name__ == "__main__":
    main()

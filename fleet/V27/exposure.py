"""F200-V27: per-expert token counts of the release DeepSeek model under the release trainer's routing and loss
(PREREG.md). Usage: python fleet/V27/exposure.py OUT.json [--uniform]"""
from __future__ import annotations

import json
import math
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import experiments.models.deepseek as deepseek
from experiments.models.deepseek import MoE
from experiments.release.arms import construct
from experiments.release.train import _schedule, training_loss
from tensor_engine.activations import sqrt_softplus

STEPS, B, T, LR = 200, 8, 128, 2.0 ** -8
WIDTH, DEPTH, EXPERTS, K = 64, 1, 4, 2


def corpus():
    root = Path(sysconfig.get_paths()["stdlib"])
    data = b"".join(p.read_bytes() for p in sorted(root.glob("*.py")))
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).long()


def uniform_route(x, scores, k, w_gate, w_up, w_down, scale=1.0, bias=None, _real=deepseek.sparse_swiglu_route):
    """The trainer's executor with each token's k experts drawn uniformly without replacement (the control)."""
    forced = torch.rand(scores.shape, generator=uniform_route.gen).argsort(-1)
    onehot = torch.zeros_like(scores).scatter(-1, forced[..., :k], 1.0)
    return _real(x, scores, k, w_gate, w_up, w_down, scale, bias=(onehot * 1e6).detach())


def run(seed, uniform):
    torch.manual_seed(seed)
    cfg = SimpleNamespace(arch="deepseek", seed=seed, width=WIDTH, depth=DEPTH, experts=EXPERTS, vocab=256, dims={})
    model = construct(cfg, fast=True, indexer_loss=True)
    moes = [m for m in model.modules() if isinstance(m, MoE)]
    assert all(m.k == K and m.sparse_moe for m in moes)
    counts, inputs = [], {}
    for i, m in enumerate(moes):
        m.register_forward_pre_hook(lambda mod, args, i=i: inputs.__setitem__(i, args[0].detach()))
    if uniform:
        uniform_route.gen = torch.Generator().manual_seed(1000 + seed)
        deepseek.sparse_swiglu_route = uniform_route
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    data = corpus()
    gen = torch.Generator().manual_seed(seed)
    log = []
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = LR * _schedule(step, STEPS, 0.02, 0.1)
        starts = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
        window = torch.stack([data[s:s + T + 1] for s in starts])
        opt.zero_grad(set_to_none=True)
        if uniform:
            state = uniform_route.gen.get_state()
        logits = model(window[:, :-1])
        loss, indexer_terms = training_loss(model, logits, window[:, 1:])
        (loss + sum(indexer_terms, logits.new_zeros(()))).backward()
        with torch.no_grad():
            if uniform:     # replay the same draws to count what was executed
                uniform_route.gen.set_state(state)
            per_layer = []
            for i, m in enumerate(moes):
                scores = sqrt_softplus(m.router(inputs[i]))
                if uniform:
                    sel = torch.rand(scores.shape, generator=uniform_route.gen).argsort(-1)[..., :K]
                else:
                    sel = (scores + m.balance).topk(K, dim=-1).indices
                per_layer.append(torch.bincount(sel.flatten(), minlength=EXPERTS).tolist())
        opt.step()
        if step % 20 == 0:
            print(seed, step, per_layer, round(float(loss), 3), flush=True)
        log.append({"step": step, "counts": per_layer, "loss": float(loss.detach()),
                    "indexer": float(sum(indexer_terms, torch.zeros(()))),
                    "balance_abs_max": max(float(m.balance.abs().max()) for m in moes),
                    "balance_requires_grad": any(m.balance.requires_grad for m in moes)})
    if uniform:
        deepseek.sparse_swiglu_route = uniform_route.__defaults__[-1]
    return log


def main(out, uniform):
    torch.set_num_threads(2)
    result = {"config": {"steps": STEPS, "B": B, "T": T, "lr": LR, "width": WIDTH, "depth": DEPTH,
                         "experts": EXPERTS, "k": K, "expected_per_expert": B * T * K / EXPERTS,
                         "uniform": uniform}, "seeds": {}}
    for seed in (0, 1, 2):
        result["seeds"][seed] = run(seed, uniform)
        last = result["seeds"][seed][-1]
        print(seed, last["counts"], round(last["loss"], 3), flush=True)
    Path(out).write_text(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1], "--uniform" in sys.argv)

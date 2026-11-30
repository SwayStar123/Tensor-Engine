"""Does the logit change per unit base lr stay width-independent? A probe of each optimizer's rules.

With correct rules, the optimizer's step at base lr 1 moves the network's function by the same amount at
every width, so the best base lr transfers. This measures that directly, without an lr sweep: train
briefly (same base lr at every width), then take the update the optimizer would apply next (a dry run
on a fresh batch; state restored) per unit base lr, Delta, and the logit change it causes,

    gain = RMS(logits(W - h Delta) - logits(W)) / h        (h small: the linear response),

for all parameters together and for hidden matrices (both fans grow) and the rest separately. The
log2-gain slope per octave of width predicts the drift of the best base lr (-slope octaves per
octave of width): a structural probe of the update (one step), not a fit to a sweep.

    python -m experiments.update_gain --optimizers adam,muon,soap,soap@adam
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.calculus_transfer import OPTIMIZERS, chain_groups
from experiments.geometry_presets import BASE, BASE_DEPTH, batch, data
from tensor_engine import derive_for, parameterize
from tensor_engine.param_geometry import both_fans_grow, param_geometry
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.model_zoo.models import deep_transformer

TUNED_128 = {"adam": -6.7, "muon": -5.5, "shampoo": -6.3, "soap": -8.0, "lion": -9.7, "soap@adam": -7.2}


def build(kind: str, width: float, lr: float, seed: int, base_eps: float = 1e-8):
    opt_kind, _, rules_from = kind.partition("@")
    descriptor = OPTIMIZERS[rules_from or opt_kind]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, descriptor, init_independent_of=("depth",))
    rules = parameterize(d, descriptor)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": 1.0}, BASE_DEPTH)).cuda()
    groups = chain_groups(param_groups(model, lr, base_eps, descriptor, base_betas=(0.9, 0.99)), graph, opt_kind,
                          base_eps)
    geometry = param_geometry(graph)
    hidden = {g["name"] for g in groups if both_fans_grow(None, geometry[g["name"].rsplit("__", 1)[0]])}
    return model, EngineOptimizer(groups), hidden


def probe(model, opt, hidden, tokens, targets, base_lr, h=1e-3):
    """Logit gain per unit base lr of the next step, for all params / hidden / the rest."""
    params = [p for g in opt.param_groups for p in g["params"]]
    names = {id(p): g["name"] for g in opt.param_groups for p in g["params"]}
    saved_state, saved_params = copy.deepcopy(opt.state), [p.detach().clone() for p in params]
    opt.zero_grad()
    loss_fn(model(tokens)[0], targets).backward()
    opt.step()
    with torch.no_grad():
        delta = [(p0 - p.detach()) / base_lr for p, p0 in zip(params, saved_params)]   # step per unit base lr
        for p, p0 in zip(params, saved_params):
            p.copy_(p0)
    opt.state.clear()
    opt.state.update(saved_state)
    opt.zero_grad()
    out = {}
    with torch.no_grad():
        ref = model(tokens)[0][0]
        for part, keep in (("all", lambda n: True), ("hidden", lambda n: n in hidden),
                           ("edge", lambda n: n not in hidden)):
            chosen = [(p, d) for p, d in zip(params, delta) if keep(names[id(p)])]
            size = math.sqrt(sum(float((d ** 2).sum()) for _, d in chosen))
            weight = math.sqrt(sum(float((p ** 2).sum()) for p, _ in chosen))
            step = h * weight / max(size, 1e-30)       # a relative perturbation of h
            originals = [p.detach().clone() for p, _ in chosen]
            for p, d in chosen:
                p.sub_(d, alpha=step)
            moved = model(tokens)[0][0]
            for (p, _), p0 in zip(chosen, originals):
                p.copy_(p0)
            out[part] = float((moved - ref).pow(2).mean().sqrt()) / step
    return out


def run(kind: str, width: float, steps: int, seed: int, split):
    base_lr = 2 ** TUNED_128[kind]
    model, opt, hidden = build(kind, width, base_lr, seed)
    rng = np.random.default_rng(seed)
    warmup = max(1, steps // 20)
    base = [g["lr"] for g in opt.param_groups]
    for step in range(steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warmup)
        tokens, targets = batch(split, rng, False)
        loss = loss_fn(model(tokens)[0], targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
    probe_rng = np.random.default_rng(999)
    gains = [probe(model, opt, hidden, *batch(split, probe_rng, True), base_lr) for _ in range(4)]
    return {k: float(np.mean([g[k] for g in gains])) for k in gains[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizers", default="adam,muon,soap,soap@adam")
    ap.add_argument("--widths", default="2,4,8")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    split = data()
    widths = [float(x) for x in args.widths.split(",")]
    print(f"logit change per unit base lr, after {args.steps} steps at the width-128 best base lr")
    print("optimizer   part    " + "  ".join(f"log2 g @{int(BASE['d_model'] * w):<4d}" for w in widths)
          + "   slope/octave   predicted drift 128->512 (octaves)")
    for kind in args.optimizers.split(","):
        results = [run(kind, w, args.steps, args.seed, split) for w in widths]
        for part in ("all", "hidden", "edge"):
            logs = [math.log2(r[part]) for r in results]
            slope = np.polyfit(np.log2(widths), logs, 1)[0]
            print(f"{kind:10s}  {part:6s}  " + "  ".join(f"{v:12.2f}" for v in logs)
                  + f"   {slope:+.2f}          {-2 * slope:+.2f}", flush=True)


if __name__ == "__main__":
    main()

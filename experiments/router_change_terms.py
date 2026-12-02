"""The DeepSeek-V4.1 replica's router logits s = W x over one engine-parameterised Adam step, split into the router's
own step (dW x), its input's change through the init weight (W dx) and the total (findings 2026-12-01).

Top-k selections are held over the step as conformance holds them (`validate.HeldSelection`; ``--free`` re-selects in
the after-step pass: a different quantity, which adds the flip term). Each open lr envelope runs on its coherent
branch at every ratio, as conformance's sweep past the meetings does. Per router: the seeds' mean slope of each term
with its standard error (its base value in brackets), kappa = rms(W dx) rms(x) / (rms(s) rms(dx)) (1: dx random
against W's rows) and the uses' executed P_eff (P300 (8)) at each ratio. ``--plant q`` steps every router at
ratio^q times its derived lr (the planted fault: the own term moves by q, the total by less).

    PYTHONPATH=. python experiments/router_change_terms.py --seeds 3
    PYTHONPATH=. python experiments/router_change_terms.py --seeds 2 --plant 0.5
"""
from __future__ import annotations

import argparse
import contextlib
import math
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from experiments.models.frontier import REPLICAS
from tensor_engine import ADAM
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.exponents import Envelope
from tensor_engine.init_law import InitLaw
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import BASE_EPS, HeldSelection, _initialised
from tests.coverage_replica import _example, derived

ROUTERS = tuple(f"{stack}.{block}.moe.body.router" for stack in ("enc", "dec") for block in (0, 1))
TERMS = ("own", "input", "total", "dx")


def _rms(t) -> float:
    return t.double().square().mean().sqrt().item()


def _coherent(rules):
    """Each open lr envelope on its coherent branch (the smallest width exponent)."""
    return {name: replace(r, lr=min(r.lr.terms, key=lambda m: m.get("width"))) if isinstance(r.lr, Envelope) else r
            for name, r in rules.items()}


def _p_eff(x, a) -> float:
    """The executed uses' effective positions: inputs ``x`` and logit gradients ``a`` over the positions."""
    x, a = x.reshape(-1, x.shape[-1]).double(), a.reshape(-1, a.shape[-1]).double()
    c = x @ x.T / x.shape[1]
    share = torch.einsum("pe,pq,qr,re->e", a, c, c, a) / torch.einsum("pe,pq,qe->e", a, c, a)
    return (len(c) * torch.diagonal(c).mean() / share.mean()).item()


def measure(seeds: int, ratios, plant: float, seq: int | None, free: bool) -> dict:
    traced, d, rules = derived()
    rules = _coherent({name: replace(r, past_crossover=()) for name, r in rules.items()})
    d = replace(d, crossovers={k: tuple(c for c in cs if c.claim != FLOORED_DIVISOR) for k, cs in d.crossovers.items()})
    replica = REPLICAS["deepseek_v41"]
    base = {name: traced.bases[name] for name in traced.build_axes}
    fixed = {name: v for name, v in traced.bases.items() if name not in traced.build_axes}
    found = {}
    for ratio in ratios:
        values = {**base, "width": round(base["width"] * ratio), "depth": 2}
        for seed in range(seeds):
            torch.manual_seed(seed)
            model, (idx,) = _initialised(replica.build(**values), _example, traced, d, rules, {**fixed, **values},
                                         "cpu", InitLaw.GAUSSIAN)
            groups = traced.param_groups(model, rules, {**fixed, **values}, 1e-3, BASE_EPS / replica.seq,
                                         optimizer=ADAM, base_betas=DEFAULT_BETAS, reference=traced.bases)
            for group in groups:
                if group["name"].startswith(ROUTERS):
                    group["lr"] *= ratio ** plant
            modules, seen, outs = dict(model.named_modules()), {}, {}
            hooks = [modules[k].register_forward_pre_hook(lambda _, a, k=k: seen.__setitem__(k, a[0].detach()))
                     for k in ROUTERS]
            hooks += [modules[k].register_forward_hook(lambda _, a, out, k=k: outs.__setitem__(k, out))
                      for k in ROUTERS]
            if seq is not None:
                idx = torch.randint(0, 256, (idx.shape[0], seq), generator=torch.Generator().manual_seed(3000 + seed))
            targets = torch.randint(0, 256, idx.shape, generator=torch.Generator().manual_seed(1000 + seed))
            model.train()
            with contextlib.nullcontext() if free else HeldSelection() as held:
                logits = model(idx)
                before, start = dict(seen), {k: modules[k].weight.detach().clone() for k in ROUTERS}
                for out in outs.values():
                    out.retain_grad()
                F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).backward()
                grads = {k: out.grad for k, out in outs.items()}
                EngineOptimizer(groups).step()
                with torch.no_grad():
                    if held is not None:
                        held.rewind()
                    model(idx)
            for k, w0 in start.items():
                w1, x0, x1 = modules[k].weight.detach(), before[k], seen[k]
                s0, moved = F.linear(x0, w0), F.linear(x1 - x0, w0)
                found.setdefault(k, {}).setdefault(ratio, []).append({
                    "own": _rms(F.linear(x0, w1 - w0)), "input": _rms(moved), "total": _rms(F.linear(x1, w1) - s0),
                    "dx": _rms(x1 - x0), "kappa": _rms(moved) * _rms(x0) / (_rms(s0) * _rms(x1 - x0)),
                    "P_eff": _p_eff(x0, grads[k])})
            for hook in hooks:
                hook.remove()
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4])
    parser.add_argument("--plant", type=float, default=0.0, help="every router's lr times ratio^plant")
    parser.add_argument("--seq", type=int, help="positions per sequence (default: the replica's)")
    parser.add_argument("--free", action="store_true", help="re-select in the after-step pass")
    args = parser.parse_args()
    found = measure(args.seeds, args.ratios, args.plant, args.seq, args.free)
    x = np.log(args.ratios)
    for k, by in found.items():
        line = []
        for term in TERMS:
            v = np.array([[row[term] for row in by[r]] for r in args.ratios])
            slopes = [np.polyfit(x, np.log(v[:, i]), 1)[0] for i in range(v.shape[1])]
            se = np.std(slopes, ddof=1) / math.sqrt(len(slopes)) if len(slopes) > 1 else math.nan
            line.append(f"{term} {np.mean(slopes):+.3f} ± {se:.3f} ({v[0].mean():.3g})")
        line += [f"{q} " + " / ".join(f"{np.mean([row[q] for row in by[r]]):.3g}" for r in args.ratios)
                 for q in ("kappa", "P_eff")]
        print(k, " | ".join(line))


if __name__ == "__main__":
    main()

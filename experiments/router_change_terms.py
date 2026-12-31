"""The DeepSeek-V4.1 replica's router logits s = W x over one engine-parameterised Adam step, split into the router's
own step (dW x), its input's change through the init weight (W0 dx) and the total (findings 2026-12-02).

Top-k selections are held over the step as conformance holds them (`validate.HeldSelection`; ``--free`` re-selects in
the after-step pass: a different quantity, which adds the flip term). Each open lr envelope runs on its coherent
branch at every ratio, as conformance's sweep past the meetings does, with the rules' past-crossover guards and the
floored-divisor crossovers lifted so that every ratio executes. Per router: the mean over seeds of each term's
per-seed slope with its standard error over seeds (its base value in brackets), kappa = rms(W0 dx) rms(x) /
(rms(s) rms(dx)) (1: dx random against W0's rows) and, at each ratio, the P_eff at which the sign action law
(`finite_width.SignAction`, damping 0) gives the measured own term over the entry step and the input's RMS.
``--plant q`` steps the routers at ratio^q times their derived lr (the planted fault: the own term moves by q, the
total by less), every router or only ``--planted`` (an upstream router's step reaches a later router's dx through the
selected weights: ``--planted`` isolates the target, so its W0 dx's sensitivity to its own lr reads apart from that);
``--init c`` scales every router's init (the own term does not move, the input term moves by c).

    PYTHONPATH=. python experiments/router_change_terms.py --seeds 8
    PYTHONPATH=. python experiments/router_change_terms.py --seeds 8 --plant 0.5 [--planted dec.0.moe.body.router]
    PYTHONPATH=. python experiments/router_change_terms.py --seeds 8 --init 0.1
"""
from __future__ import annotations

import argparse
import contextlib
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from experiments.models.frontier import REPLICAS
from tensor_engine import ADAM
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.effective_positions import declared
from tensor_engine.exponents import Envelope
from tensor_engine.finite_width import SignAction
from tensor_engine.init_law import InitLaw
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import BASE_EPS, HeldSelection, _initialised
from tests.coverage_replica import _example_of, derived

ROUTERS = tuple(f"{stack}.{block}.moe.body.router" for stack in ("enc", "dec") for block in (0, 1))
TERMS = ("own", "input", "total", "dx")


def _rms(t) -> float:
    return t.double().square().mean().sqrt().item()


def _coherent(rules):
    """Each open lr envelope on its coherent branch (the smallest width exponent)."""
    return {name: replace(r, lr=min(r.lr.terms, key=lambda m: m.get("width"))) if isinstance(r.lr, Envelope) else r
            for name, r in rules.items()}


def _p_eff(action: float, fan_in: int) -> float:
    """The P_eff at which the sign limit's action law at fan-in n, (m1^2 n^2 + (m3 - m2 - m1^2) n) / P_eff + m2 n
    (`SignAction.moments`), gives ``action``: the own term's mean square over the entry step's and the input's."""
    m1, m2, m3 = SignAction(declared(1.0, "the law's moments only")).moments
    return (m1 * m1 * fan_in ** 2 + (m3 - m2 - m1 * m1) * fan_in) / (action - m2 * fan_in)


def measure(seeds: int, ratios, plant: float, init: float, seq: int | None, free: bool, planted=ROUTERS) -> dict:
    traced, d, rules = derived("deepseek_v41")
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
            model, (idx,) = _initialised(replica.build(**values), _example_of("deepseek_v41"), traced, d, rules, {**fixed, **values},
                                         "cpu", InitLaw.GAUSSIAN)
            groups = traced.param_groups(model, rules, {**fixed, **values}, 1e-3, BASE_EPS / replica.seq,
                                         optimizer=ADAM, base_betas=DEFAULT_BETAS, reference=traced.bases)
            modules, seen, lrs = dict(model.named_modules()), {}, {}
            for group in groups:
                if group["name"].startswith(ROUTERS):
                    group["lr"] *= ratio ** plant if group["name"].startswith(tuple(planted)) else 1
                    lrs[group["name"].removesuffix(".weight")] = group["lr"]
            with torch.no_grad():
                for k in ROUTERS:
                    modules[k].weight.mul_(init)
            hooks = [modules[k].register_forward_pre_hook(lambda _, a, k=k: seen.__setitem__(k, a[0].detach()))
                     for k in ROUTERS]
            if seq is not None:
                idx = torch.randint(0, 256, (idx.shape[0], seq), generator=torch.Generator().manual_seed(3000 + seed))
            targets = torch.randint(0, 256, idx.shape, generator=torch.Generator().manual_seed(1000 + seed))
            model.train()
            with contextlib.nullcontext() if free else HeldSelection() as held:
                logits = model(idx)
                before, start = dict(seen), {k: modules[k].weight.detach().clone() for k in ROUTERS}
                F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).backward()
                EngineOptimizer(groups).step()
                with torch.no_grad():
                    if held is not None:
                        held.rewind()
                    model(idx)
            for k, w0 in start.items():
                w1, x0, x1 = modules[k].weight.detach(), before[k], seen[k]
                s0, moved, own = F.linear(x0, w0), F.linear(x1 - x0, w0), _rms(F.linear(x0, w1 - w0))
                found.setdefault(k, {}).setdefault(ratio, []).append({
                    "own": own, "input": _rms(moved), "total": _rms(F.linear(x1, w1) - s0),
                    "dx": _rms(x1 - x0), "kappa": _rms(moved) * _rms(x0) / (_rms(s0) * _rms(x1 - x0)),
                    "action": (own / (lrs[k] * _rms(x0))) ** 2, "fan_in": w0.shape[1]})
            for hook in hooks:
                hook.remove()
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4])
    parser.add_argument("--plant", type=float, default=0.0, help="the planted routers' lr times ratio^plant")
    parser.add_argument("--planted", nargs="+", default=ROUTERS, choices=ROUTERS, help="the routers --plant scales")
    parser.add_argument("--init", type=float, default=1.0, help="every router's init times this")
    parser.add_argument("--seq", type=int, help="positions per sequence (default: the replica's)")
    parser.add_argument("--free", action="store_true", help="re-select in the after-step pass")
    args = parser.parse_args()
    found = measure(args.seeds, args.ratios, args.plant, args.init, args.seq, args.free, args.planted)
    x = np.log(args.ratios)
    for k, by in found.items():
        line = []
        for term in TERMS:
            v = np.array([[row[term] for row in by[r]] for r in args.ratios])
            slopes = [np.polyfit(x, np.log(v[:, i]), 1)[0] for i in range(v.shape[1])]
            se = np.std(slopes, ddof=1) / math.sqrt(len(slopes)) if len(slopes) > 1 else math.nan
            line.append(f"{term} {np.mean(slopes):+.3f} ± {se:.3f} ({v[0].mean():.3g})")
        line += ["kappa " + " / ".join(f"{np.mean([row['kappa'] for row in by[r]]):.3g}" for r in args.ratios),
                 "P_eff " + " / ".join(f"{_p_eff(np.mean([row['action'] for row in by[r]]), by[r][0]['fan_in']):.3g}"
                                       for r in args.ratios)]
        print(k, " | ".join(line))


if __name__ == "__main__":
    main()

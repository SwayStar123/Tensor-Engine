"""The DeepSeek-V4.1 replica's mixing-logit gradient at init, per width (todo O21, PR #501's base_res rows): the
stream's spread across copies D_j = X_j - mean X, the output gradient's spread across targets dg_k = g_k - mean g, and
the mixing gradient G_jk = <g_k, X_j> (summed over positions and features) split into its doubly centred part
<dg_k, D_j>, which is all a logit gradient through a Sinkhorn keeps (row and column shifts of the logits leave it
unchanged), and the rest. Engine init and rules; one backward.

    PYTHONPATH=. python experiments/mhc_mixing_gradient.py --seeds 3 --ratios 1 2 4 8
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from experiments.mhc_gate_terms import _executed, ALPHAS
from experiments.models.deepseek import Sublayer
from experiments.models.frontier import REPLICAS
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.init_law import InitLaw
from tensor_engine.validate import _initialised
from tests.coverage_replica import _example, derived
from dataclasses import replace


def _rms(t) -> float:
    return t.pow(2).mean().sqrt().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--alpha0", type=float, default=0.01)
    args = parser.parse_args()
    traced, d, rules = derived()
    for name in ("dec.0.attn.hc.base_res", "dec.0.moe.hc.base_res", "enc_collapse.fn.weight"):
        print("engine grad", name, d.params[name].grad)
    rules = {n: replace(r, past_crossover=()) for n, r in rules.items()}
    d = replace(d, crossovers={k: tuple(c for c in cs if c.claim != FLOORED_DIVISOR) for k, cs in d.crossovers.items()})
    replica = REPLICAS["deepseek_v41"]
    base = {name: traced.bases[name] for name in traced.build_axes}
    fixed = {name: v for name, v in traced.bases.items() if name not in traced.build_axes}
    rows = {}
    for ratio in args.ratios:
        values = {**base, "width": round(base["width"] * ratio), "depth": 2}
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model, (idx,) = _initialised(replica.build(**values), _example, traced, d, _executed(rules, ratio),
                                         {**fixed, **values}, "cpu", InitLaw.GAUSSIAN)
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name.endswith(ALPHAS):
                        p.mul_(args.alpha0 / 0.01)
            seen = {}

            def hook(module, inputs, output, k):
                output.register_hook(lambda g: seen.__setitem__(k, (inputs[0].detach(), g.detach())))
            for k, m in model.named_modules():
                if isinstance(m, Sublayer):
                    m.register_forward_hook(lambda mod, i, o, k=k: hook(mod, i, o, k))
            targets = torch.randint(0, 256, idx.shape, generator=torch.Generator().manual_seed(1000 + seed))
            F.cross_entropy(model(idx).reshape(-1, 256), targets.reshape(-1)).backward()
            for k, (x, g) in seen.items():          # x, g: (B, T, n, d)
                dx, dg = x - x.mean(2, keepdim=True), g - g.mean(2, keepdim=True)
                full = torch.einsum("btjd,btkd->jk", x, g)
                centred = torch.einsum("btjd,btkd->jk", dx, dg)
                rows.setdefault(k, {}).setdefault(ratio, []).append(
                    {"D/X": _rms(dx) / _rms(x), "dg/g": _rms(dg) / _rms(g), "G": _rms(full), "G_cc": _rms(centred)})
    ratios = np.log(sorted(args.ratios))
    for k, by_ratio in rows.items():
        line = []
        for q in ("D/X", "dg/g", "G", "G_cc"):
            v = np.array([[s[q] for s in by_ratio[r]] for r in sorted(by_ratio)])
            slopes = [np.polyfit(ratios, np.log(v[:, i]), 1)[0] for i in range(v.shape[1])]
            se = np.std(slopes, ddof=1) / len(slopes) ** 0.5
            line.append(f"{q} {np.mean(slopes):+.2f}±{se:.2f} ({v[0].mean():.2e})")
        print(k, " | ".join(line))


if __name__ == "__main__":
    main()

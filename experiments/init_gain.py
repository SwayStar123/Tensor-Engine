"""How a fixed init weight W0 acts on the change of its input, measured (todo P0.7.1): the gain
|W0 dx| / (sigma sqrt(fan_in) |dx|) after one step, against width.

A change independent of W0 meets it with the CLT gain (this ratio is 1, whatever the width); the part of it built through
W0^T (`Assumptions.propagation`) meets it coherently, so the squared ratio grows linearly with the width,
ratio^2 = a + b n: a (about 1) is the independent part, b n the built part. Fitting a and b over widths separates the two
without an assumption about the exponent, and a b that vanishes shows that nothing is built through W0^T.

    python -m experiments.init_gain tied_head  # / untied_head: a readout's input change is built through its own
                                               # transpose (a tied head too): b > 0
    python -m experiments.init_gain gqa      # K / V projections of grouped-query attention (r ~ n): b > 0; W_q: b ~ 0
    python -m experiments.init_gain roundtrip  # W on a detached W^T c (the opposite orientation builds its input)
    python -m experiments.init_gain roundtrip_untied   # the control: W^T c from a different weight
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, _inputs, mean_loss, _ratios
from tensor_engine.model_zoo import models as M

CASES = {
    "gqa": dict(graph=lambda: M.deep_transformer(kv_groups=True), tensor="ln_attn", weights=("W_q", "W_k", "W_v"),
                base=lambda n: {"vocab": 512, "d_model": n, "heads": n // 16, "head_dim": 16, "d_ff": n * 8 // 3,
                                "kv_heads": 1}, depth={"stream": 2}, classes=512),
    "tied_head": dict(graph=lambda: M.deep_transformer(tied=True), tensor="ln_f", weights=("embed",),
                      base=lambda n: {"vocab": 16, "d_model": n, "heads": n // 16, "head_dim": 16, "d_ff": n * 8 // 3},
                      depth={"stream": 2}, classes=16),
    "untied_head": dict(graph=lambda: M.deep_transformer(), tensor="ln_f", weights=("unembed",),
                        base=lambda n: {"vocab": 16, "d_model": n, "heads": n // 16, "head_dim": 16, "d_ff": n * 8 // 3},
                        depth={"stream": 2}, classes=16),
    "roundtrip": dict(graph=M.tied_roundtrip, tensor="a_detached", weights=("W",),
                      base=lambda n: {"in": 8, "hidden": n, "code": 4}, depth={}, classes=4),
    "roundtrip_untied": dict(graph=lambda: M.tied_roundtrip(tied=False), tensor="a_detached", weights=("W",),
                             base=lambda n: {"in": 8, "hidden": n, "code": 4}, depth={}, classes=4),
}


def gains(case: str, optimizer, base_width: int, ratios, seeds, widen: dict | None = None) -> dict:
    """Per weight, the mean over ``seeds`` of |W0 dx|_rms / (sigma sqrt(fan_in) |dx|_rms) at each ratio (dx: the change of the
    weight's input tensor over one step). ``widen``: powers of n^1/2 added to a weight's derived init."""
    spec = CASES[case]
    graph = spec["graph"]()
    d = derive_for(graph, optimizer, init_independent_of=("depth",) if spec["depth"] else ())
    rules = parameterize(d, optimizer)
    if widen:
        from dataclasses import replace
        from fractions import Fraction

        from tensor_engine import Mono
        for name, k in widen.items():
            rules[name] = replace(rules[name], init_std=rules[name].init_std + Mono.of(width=Fraction(k, 2)))
    out = {name: [] for name in spec["weights"]}
    for ratio in ratios:
        acc = {name: [] for name in spec["weights"]}
        for seed in seeds:
            torch.manual_seed(seed)
            shape = Shape(spec["base"](base_width), _ratios("width", ratio), spec["depth"])
            model = GraphModel(graph, d, rules, shape)
            inputs = _inputs(graph, shape, 2, 8)
            logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
            targets = torch.randint(0, spec["classes"], (2, 8))
            mean_loss(graph, logits, targets, 2).backward()
            before = rec[spec["tensor"]][0].detach().clone()
            w0 = {name: next(v for k, v in model.params.items() if k.startswith(name + "__")).detach().clone()
                  for name in spec["weights"]}
            # a measurement, run past the crossovers it checks (`torch_model._measuring_param_groups`)
            EngineOptimizer(_measuring_param_groups(model, 1e-3, BASE_EPS / 8, optimizer=optimizer,
                                                    base_betas=(0.9, 0.99))).step()   # base_eps / seq
            with torch.no_grad():
                _, rec2 = model(None, record=True, inputs=inputs)
            dx = rec2[spec["tensor"]][0] - before
            for name, w in w0.items():
                flat = w.reshape(-1, w.shape[-1]) if name != "W" else w.reshape(w.shape[0], -1)
                flat = flat if flat.shape[1] == dx.shape[-1] else flat.T
                sigma = flat.pow(2).mean().sqrt().item()
                y = dx @ flat.T
                acc[name].append(y.pow(2).mean().sqrt().item() / dx.pow(2).mean().sqrt().item()
                                 / (sigma * flat.shape[1] ** 0.5))
        for name in acc:
            out[name].append(float(np.mean(acc[name])))
    return out


def fit(ratios, base_width: int, values) -> tuple[float, float]:
    """ratio^2 = a + b n by least squares over the widths n = base_width * ratio."""
    n = base_width * np.array(ratios, dtype=float)
    A = np.vstack([np.ones_like(n), n]).T
    (a, b), *_ = np.linalg.lstsq(A, np.asarray(values) ** 2, rcond=None)
    return float(a), float(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--ratios", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--widen", type=int, default=1, help="powers of n^1/2 added to the K / V init (gqa)")
    args = ap.parse_args()
    for opt in (ADAM, SGD):
        widen = {"W_k": args.widen, "W_v": args.widen} if args.case == "gqa" else None
        result = gains(args.case, opt, args.base, args.ratios, range(args.seeds), widen)
        for name, values in result.items():
            a, b = fit(args.ratios, args.base, values)
            print(f"{opt.name:5s} {name:5s} gain/CLT {[round(v, 2) for v in values]}  ratio^2 = {a:.2f} + {b:.2g} n")


if __name__ == "__main__":
    main()

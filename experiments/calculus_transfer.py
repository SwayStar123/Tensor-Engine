"""LR transfer across width for optimizers derived by the calculus (validation of `calculus.py`).

Each optimizer is a `Chain` transform; the engine derives its per-layer lr and eps exponents
(`derive_for` + `parameterize`) and `torch_optim.EngineOptimizer` (free groups, no sphere) runs it.
Model: the engine transformer (RoPE, SwiGLU, RMSNorm, QK-norm), TinyStories bytes. One global base lr is
swept per optimizer and width; with correct rules the best base lr stays put as width grows 4x.

    python -m experiments.calculus_transfer --optimizers adam,lion,muon,shampoo,soap
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from fractions import Fraction

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import derive_for, parameterize
from tensor_engine.calculus import ADAM, LION, MUON, SHAMPOO, SOAP, Chain, Rotated, transform_named
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.model_zoo.models import deep_transformer
from experiments.geometry_presets import BASE, BASE_DEPTH, batch, data
from experiments.xarch_transfer import fit_optimum

OPTIMIZERS = {"adam": ADAM, "lion": LION, "muon": MUON, "shampoo": SHAMPOO, "soap": SOAP,
              # SOAP's rules with the spread measured by experiments/soap_spectrum.py (left 0.75, right 0.2)
              "soap_measured": Chain(Rotated(True, True, rank="one", spread=(Fraction(3, 4), Fraction(1, 5))),
                                     "soap")}


def chain_groups(groups: list[dict], graph, kind: str, base_eps: float, precondition_every: int = 10) -> list[dict]:
    """``groups`` (`param_groups`, one per parameter) made to run the transform called ``kind``
    (`calculus.transform_named`; Shampoo / SOAP refresh their bases every ``precondition_every`` steps) for
    `EngineOptimizer`: matrices the transform, vectors its vector rule, never on a sphere."""
    transform = transform_named(kind, momentum=0.95, e_left="1/4", e_right="1/4", every=precondition_every)
    for g in groups:
        name = g["name"].rsplit("__", 1)[0]
        g["optimizer"] = Chain(transform)
        g["transform"] = transform if g["params"][0].dim() > 1 else transform.vectors()
        g["out_ndim"] = len(graph.params[name].out_dims)
        g.setdefault("eps", base_eps)
    return groups


def train(kind: str, width: float, lr: float, seed: int, steps: int, split, base_eps: float = 1e-8,
          precondition_every: int = 10) -> float:
    """``kind`` may be "<optimizer>@<rules>": run one optimizer with another descriptor's derived rules
    (e.g. "soap@adam": SOAP with Adam's lr/eps exponents, the dense-rotated-gradient limit)."""
    kind, _, rules_from = kind.partition("@")
    descriptor = OPTIMIZERS[rules_from or kind]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, descriptor, init_independent_of=("depth",))
    rules = parameterize(d, descriptor)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": 1.0}, BASE_DEPTH)).cuda()
    opt = EngineOptimizer(chain_groups(param_groups(model, lr, base_eps, optimizer=descriptor,
                                                    base_betas=(0.9, 0.99)), graph, kind, base_eps, precondition_every))
    rng = np.random.default_rng(seed)
    warmup = max(1, steps // 20)
    base = [g["lr"] for g in opt.param_groups]
    for step in range(steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warmup)
        tokens, targets = batch(split, rng, False)
        loss = loss_fn(model(tokens)[0], targets)
        if not torch.isfinite(loss):
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    eval_rng = np.random.default_rng(123)
    with torch.no_grad():
        return float(np.mean([loss_fn(model(x)[0], y).item() for x, y in (batch(split, eval_rng, True) for _ in range(8))]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizers", default="adam,lion,muon,shampoo,soap")
    ap.add_argument("--widths", default="2,8")
    ap.add_argument("--log2-lrs", default="-13,-11,-9,-7,-5,-3,-1")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precondition-every", type=int, default=10, help="Shampoo/SOAP basis refresh interval")
    args = ap.parse_args()
    split = data()
    lrs = [float(k) for k in args.log2_lrs.split(",")]
    print("eval loss; columns: global base lr")
    print("optimizer  d_model  " + "  ".join(f"2^{k:<5g}" for k in lrs) + "   best (fit)")
    for kind in args.optimizers.split(","):
        for w in (float(x) for x in args.widths.split(",")):
            t0 = time.time()
            row = [train(kind, w, 2 ** k, args.seed, args.steps, split, precondition_every=args.precondition_every)
                   for k in lrs]
            fit = fit_optimum(lrs, row)
            fitted = "edge" if fit is None else f"2^{fit:.2f}"
            print(f"{kind:9s}  {int(BASE['d_model'] * w):<7d}  " + "  ".join(f"{v:7.4f}" for v in row) +
                  f"   {np.nanmin(row):.4f} ({fitted})  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

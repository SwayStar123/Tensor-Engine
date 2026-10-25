"""Split the shared qk-norm gain's init gradient over heads into its coherent part (|sum_h E X_h|^2, unbiased under
exchangeable heads) and its incoherent part (the heads' spread), per layer, for the tied head, the untied head and the
tied head without its final norm (the two nulls). Findings 2026-10-25."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.tp.finite import _Ones
from tensor_engine.torch_model import GraphModel, Shape, loss_fn
from experiments._context import default_dtype
from experiments.damping_regime import TF, data


def graph(case: str) -> Graph:
    if case != "tied_no_final_norm":
        return deep_transformer(tied=case == "tied")
    norm = Graph.norm
    Graph.norm = lambda self, x, name, *a, **k: x if name == "ln_f" else norm(self, x, name, *a, **k)
    try:
        return deep_transformer(tied=True)
    finally:
        Graph.norm = norm


def parts(model, tokens, targets):
    """Per layer: (coherent, incoherent) parts of |dL/d k_norm|^2."""
    logits, rec = model(tokens, record=True, retain_grad=True)
    grads = torch.autograd.grad(loss_fn(logits, targets), rec["k_norm"])
    x = torch.stack([(g * k).sum(dim=tuple(range(k.dim() - 2))) for g, k in zip(grads, rec["k_norm"])])
    n = x.shape[1]
    spread = (x - x.mean(1, keepdim=True)).pow(2).sum(1) * n / (n - 1)
    return torch.stack([x.sum(1).pow(2) - spread, spread]).mean(-1).T.detach().numpy()


@default_dtype(torch.float64)
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=("tied", "untied", "tied_no_final_norm"), default="tied")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1, 4, 16, 64, 128])
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args(argv)
    g = graph(args.case)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    tokens, targets = data(16, 2, 4)
    for r in args.ratios:
        runs = []
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            runs.append(parts(GraphModel(g, d, rules, Shape(TF, _Ones({"width": r}), {"stream": args.depth})),
                              tokens, targets))
        runs = np.array(runs)
        mean, se = runs.mean(0), runs.std(0) / np.sqrt(len(runs))
        cells = "  ".join(f"layer {i}: coherent {m[0]:.2e} +- {s[0]:.1e}, incoherent {m[1]:.2e}"
                          for i, (m, s) in enumerate(zip(mean, se)))
        print(f"r={r:g}  {cells}", flush=True)


if __name__ == "__main__":
    main()

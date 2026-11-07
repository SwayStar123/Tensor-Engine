"""Split the shared qk-norm gain's init gradient over heads into its coherent part (|sum_h E X_h|^2, unbiased under
exchangeable heads) and its incoherent part (the heads' spread), per layer, for the tied head, the untied head and the
tied head without its final norm (the two nulls). ``--limit``: the TP limit's init-gradient series of the same gains
per seed and virtual width. Findings 2026-10-25."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.tp.program import LimitModel
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape, loss_fn
from experiments._context import default_dtype
from experiments.damping_regime import TF, data

CASES = {"tied": {"tied": True}, "untied": {}, "tied_no_final_norm": {"tied": True, "final_norm": False}}


def parts(model, tokens, targets):
    """Per layer: (coherent, incoherent) parts of |dL/d k_norm|^2; the mean |cos| of ln_f's output and its cotangent
    (nan without ln_f)."""
    logits, rec = model(tokens, record=True, retain_grad=True)
    final = rec.get("ln_f", [])
    grads = torch.autograd.grad(loss_fn(logits, targets), rec["k_norm"] + final)
    x = torch.stack([(g * k).sum(dim=tuple(range(k.dim() - 2))) for g, k in zip(grads, rec["k_norm"])])
    n = x.shape[1]
    spread = (x - x.mean(1, keepdim=True)).pow(2).sum(1) * n / (n - 1)
    cos = (torch.cosine_similarity(final[0], grads[-1], dim=-1).abs().mean().item() if final else float("nan"))
    return torch.stack([x.sum(1).pow(2) - spread, spread]).mean(-1).T.detach().numpy(), cos


def finite(g, d, rules, args, tokens, targets):
    for r in args.ratios:
        runs = []
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            shape = Shape(TF, AxisRatios({"width": r}), {"stream": args.depth})
            runs.append(parts(GraphModel(g, d, rules, shape), tokens, targets))
        cos = np.mean([c for _, c in runs])
        runs = np.array([p for p, _ in runs])
        mean, se = runs.mean(0), runs.std(0) / np.sqrt(len(runs))
        cells = "  ".join(f"layer {i}: coherent {m[0]:.2e} +- {s[0]:.1e}, incoherent {m[1]:.2e}"
                          for i, (m, s) in enumerate(zip(mean, se)))
        print(f"r={r:g} L={args.depth}  {cells}  |cos(ln_f, cotangent)| {cos:.2f}", flush=True)


def limit(g, d, rules, args, tokens, targets):
    base = {k: v for k, v in TF.items() if k != "ctx"}
    for virtual in args.virtual:
        for seed in range(args.seeds):
            model = LimitModel(g, d, rules, ADAM, base, {"stream": args.depth}, base_lr=0.02, virtual=virtual,
                               sample=256, seed=seed, training=False)
            model.forward(tokens)
            model.backward(targets)
            series = {k: p.cotangent() for k, p in model.params.items() if k.split("__")[0] in ("q_norm", "k_norm")}
            cells = " | ".join(f"{k}: " + ", ".join(f"r^{e} {t.coef.pow(2).mean().sqrt().item():.3g}"
                                                    for e, t in s.items()) for k, s in series.items())
            print(f"virtual {virtual} seed {seed}  {cells}", flush=True)


@default_dtype(torch.float64)
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), default="tied")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1, 4, 16, 64, 128])
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--limit", action="store_true")
    ap.add_argument("--virtual", type=int, nargs="+", default=[64, 128, 256])
    args = ap.parse_args(argv)
    g = deep_transformer(**CASES[args.case])
    d = derive_for(g, ADAM, init_independent_of=("depth",)) if args.limit else derive_for(g, ADAM)
    (limit if args.limit else finite)(g, d, parameterize(d, ADAM), args, *data(16, 2, 4))


if __name__ == "__main__":
    main()

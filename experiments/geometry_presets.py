"""Compare geometry presets (muP, unit scaling, HyperP, nGPT, synthesis) on the same model. (validation)

Each preset (`tensor_engine.geometry.PRESETS`) picks a stream (pre-norm or nGPT's normalised one),
an optimizer descriptor (Adam, or a `Sphere`) and a gauge; the engine derives every init scale,
multiplier, residual step and lr exponent for it. The model is the engine's pre-norm/nGPT
transformer (`tensor_engine.model_zoo.models.deep_transformer(modern=True)`: RoPE, SwiGLU, RMSNorm, QK-norm, no
biases) run through `GraphModel` on TinyStories bytes; one
global base lr is swept per preset and width. Good geometry = low loss, the same best lr at every
width, and a wide basin.

    python -m experiments.geometry_presets --presets mup,unit,hyperp,ngpt,synthesis
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.model_zoo.models import deep_transformer
from experiments.xarch_transfer import fit_optimum
from experiments.tinystories import splits, windows

BASE = {"vocab": 256, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 172}   # SwiGLU: d_ff ~ 8/3 d
BASE_DEPTH = {"stream": 2}
SEQ, BATCH = 128, 16


def data():
    return splits(((False, 0.9), (True, 1.0)))


def batch(split, rng, evaluating):
    s = windows(split[evaluating], 32 if evaluating else BATCH, SEQ, rng).long().cuda()
    return s[:, :-1], s[:, 1:]


def train(preset: str, width: float, lr: float, seed: int, steps: int, split,
          logit_scale: bool = False, zero_embed: bool = False, embed_std: float | None = None) -> float:
    geometry = PRESETS[preset]
    graph = deep_transformer(stream=geometry.stream, logit_scale=logit_scale, modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",),
                   init={"embed": "zero"} if zero_embed else None)
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": 1.0}, BASE_DEPTH), unit=geometry.unit,
                       base_init={"embed": embed_std} if embed_std else None,
                       seq_len=SEQ - 1 if geometry.unit else None).cuda()
    groups = param_groups(model, lr, 1e-12, optimizer=geometry.optimizer, base_betas=(0.9, 0.99))
    opt = EngineOptimizer(groups)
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
        return float(np.mean([loss_fn(model(t)[0], y).item() for t, y in (batch(split, eval_rng, True) for _ in range(8))]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", default="mup,unit,hyperp,ngpt,synthesis")
    ap.add_argument("--widths", default="2,8")                  # d_model 128, 512
    ap.add_argument("--log2-lrs", default="-11,-9,-7,-5,-3")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=488)
    ap.add_argument("--logit-scale", action="store_true", help="learned per-vocab logit scale (nGPT's s_z)")
    ap.add_argument("--zero-embed", action="store_true", help="zero-initialised token embedding (derived as such)")
    ap.add_argument("--embed-std", type=float, default=None, help="base init std of the token embedding (e.g. 1e-4)")
    args = ap.parse_args()
    split = data()
    lrs = [float(k) for k in args.log2_lrs.split(",")]
    print(f"median eval loss over {args.seeds} seeds; columns: global base lr")
    print("preset     d_model  " + "  ".join(f"2^{k:<5g}" for k in lrs) + "   best (fit)")
    for preset in args.presets.split(","):
        for w in (float(x) for x in args.widths.split(",")):
            t0 = time.time()
            losses = np.array([[train(preset, w, 2 ** k, s, args.steps, split, logit_scale=args.logit_scale,
                                      zero_embed=args.zero_embed, embed_std=args.embed_std)
                                for s in range(args.seeds)] for k in lrs])
            row = np.median(losses, axis=1)
            fits = [fit_optimum(lrs, losses[:, s]) for s in range(args.seeds)]
            fit = "edge" if any(f is None for f in fits) else f"2^{np.median(fits):.2f}"
            print(f"{preset:10s} {int(BASE['d_model'] * w):<7d}  " + "  ".join(f"{v:7.4f}" for v in row) +
                  f"   {np.nanmin(row):.4f} ({fit})  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

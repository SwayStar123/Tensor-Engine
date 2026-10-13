"""Parameter-free training: Prodigy vs Prodigy in engine-normalised coordinates (validation).

Same engine-initialised transformer (CompleteP-style, TinyStories bytes), trained with:
  * prodigy         one step size d for all groups (reference Prodigy);
  * engine-prodigy  one d, each group's steps scaled by its engine lr ratio at this shape;
  * adam            Adam with engine rules, base lr tuned at the base shape and transferred.
At the base shape the two Prodigy variants are identical by construction. The claim to test:
as the model is scaled, engine-prodigy keeps up with tuned Adam and its d stays put, while
plain Prodigy's single d becomes a compromise between groups whose natural lrs diverge.

    python -m experiments.param_free --widths 1,4
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from tensor_engine import ADAM, derive, parameterize
from experiments.prodigy import ScaledProdigy
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.model_zoo.models import deep_transformer
from experiments.batch_transfer import BASE, BASE_DEPTH, SEQ
from experiments.position_correlation import DATA, windows

BATCH = 16


def make_model(graph, d, rules, ratios, seed):
    torch.manual_seed(seed)
    return GraphModel(graph, d, rules, Shape(BASE, ratios, BASE_DEPTH)).cuda()


def evaluate(model, data):
    rng = np.random.default_rng(123)
    with torch.no_grad():
        losses = []
        for _ in range(8):
            seq = windows(data, 32, SEQ, rng)
            logits, _ = model(seq[:, :-1])
            losses.append(loss_fn(logits, seq[:, 1:]).item())
    return float(np.mean(losses))


def run(method, graph, d, rules, ratios, data, tokens, lr=None, seed=0):
    model = make_model(graph, d, rules, ratios, seed)
    if method == "adam":
        opt = torch.optim.Adam(param_groups(model, lr, 1e-12), betas=(0.9, 0.99))
    else:
        groups = []
        for key, p in model.params.items():
            name = key.rsplit("__", 1)[0]
            scale = rules[name].lr.value(ratios) if method.startswith("engine-prodigy") else 1.0
            grad_scale = d.params[name].grad.value(ratios)   # engine-predicted gradient-entry scale
            groups.append({"params": [p], "scale": scale, "grad_scale": grad_scale})
        opt = ScaledProdigy(groups, betas=(0.9, 0.99),
                            pooling={"engine-prodigy-pooled": "coordinates",
                                     "engine-prodigy-weighted": "engine"}.get(method, "gradient"))
    rng = np.random.default_rng(seed)
    steps = tokens // (BATCH * SEQ)
    d_trace = []
    for step in range(steps):
        seq = windows(data["train"], BATCH, SEQ, rng)
        logits, _ = model(seq[:, :-1])
        loss = loss_fn(logits, seq[:, 1:])
        if not torch.isfinite(loss):
            return float("nan"), d_trace
        opt.zero_grad()
        loss.backward()
        opt.step()
        if method != "adam" and step in (steps // 10, steps // 2, steps - 1):
            d_trace.append(opt.d)
    return evaluate(model, data["eval"]), d_trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="1,4")
    ap.add_argument("--depth", type=float, default=2.0)
    ap.add_argument("--tokens", type=int, default=1_000_000)
    ap.add_argument("--adam-lrs", default="0.004,0.008,0.016")
    ap.add_argument("--methods", default="prodigy,engine-prodigy,engine-prodigy-pooled,adam")
    args = ap.parse_args()

    raw = np.frombuffer(open(DATA, "rb").read(), dtype=np.uint8)
    split = int(len(raw) * 0.9)
    data = {"train": raw[:split], "eval": raw[split:]}
    graph = deep_transformer()
    d = derive(graph, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)

    widths = [float(w) for w in args.widths.split(",")]
    base_ratios = {"width": widths[0], "depth": args.depth}
    print(f"tokens {args.tokens:,}, batch {BATCH}x{SEQ}, depth ratio {args.depth}")
    t0 = time.time()
    adam = {lr: run("adam", graph, d, rules, base_ratios, data, args.tokens, lr)[0]
            for lr in (float(x) for x in args.adam_lrs.split(","))}
    best_lr = min(adam, key=adam.get)
    print(f"adam lr sweep at width x{widths[0]:g}: " + ", ".join(f"{lr:g}: {l:.4f}" for lr, l in adam.items())
          + f"  -> transfer lr {best_lr:g}   ({time.time() - t0:.0f}s)", flush=True)

    for w in widths:
        ratios = {"width": w, "depth": args.depth}
        row = {}
        for method in args.methods.split(","):
            t0 = time.time()
            if method == "adam" and w == widths[0]:
                loss, trace = adam[best_lr], []
            else:
                loss, trace = run(method, graph, d, rules, ratios, data, args.tokens, best_lr)
            row[method] = loss
            d_text = "" if not trace else "  d: " + " -> ".join(f"{x:.2e}" for x in trace)
            print(f"width x{w:<3g} {method:15s} eval loss {loss:.4f}{d_text}   ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

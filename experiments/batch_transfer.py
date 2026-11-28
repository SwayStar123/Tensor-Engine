"""Does the engine's batch-size rule transfer the learning rate? (validation, small runs)

Fixed token budget D; batch sizes B (sequences of SEQ bytes). The engine's schedule
(tensor_engine/sde.py, noise regime, Adam) scales lr ~ B^1/2 and 1 - beta ~ B at fixed D,
relative to the largest batch. For each B, sweep the *base* lr (the value at the reference
batch); if the rule is right, the best base lr is the same for every B. Also run the
"no batch rule" baseline (same raw lr and betas at every B) for comparison.

    python -m experiments.batch_transfer
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.model_zoo.models import deep_transformer
from experiments.tinystories import splits, windows

BASE = {"vocab": 256, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 256}
BASE_DEPTH = {"stream": 2}
SEQ = 128
REF_BATCH = 64
BETA1, BETA2 = 0.9, 0.99            # at the reference batch


def train(data, rules, batch, lr_base, tokens, scaled, seed=0):
    torch.manual_seed(seed)
    graph, d = rules["_graph"], rules["_derivation"]
    r = {k: v for k, v in rules.items() if not k.startswith("_")}
    model = GraphModel(graph, d, r, Shape(BASE, {"width": 2.0, "depth": 2.0}, BASE_DEPTH)).cuda()
    ratio = batch / REF_BATCH
    lr = lr_base * (math.sqrt(ratio) if scaled else 1.0)
    b1 = 1 - (1 - BETA1) * (ratio if scaled else 1.0)
    b2 = 1 - (1 - BETA2) * (ratio if scaled else 1.0)
    opt = torch.optim.Adam(param_groups(model, lr, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.99)), betas=(b1, b2))
    rng = np.random.default_rng(seed)
    steps = tokens // (batch * SEQ)
    for _ in range(steps):
        seq = windows(data["train"], batch, SEQ, rng)
        logits, _ = model(seq[:, :-1])
        loss = loss_fn(logits, seq[:, 1:])
        if not torch.isfinite(loss):
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    eval_rng = np.random.default_rng(123)
    with torch.no_grad():
        losses = []
        for _ in range(8):
            seq = windows(data["eval"], 32, SEQ, eval_rng)
            logits, _ = model(seq[:, :-1])
            losses.append(loss_fn(logits, seq[:, 1:]).item())
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2_000_000)
    ap.add_argument("--batches", default="8,16,32,64")
    ap.add_argument("--lrs", default="0.001,0.002,0.004,0.008,0.016,0.032")
    args = ap.parse_args()

    data = splits((("train", 0.9), ("eval", 1.0)))
    graph = deep_transformer()
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = dict(parameterize(derivation, ADAM))   # width/depth only; the batch rule is applied in train()
    rules["_graph"], rules["_derivation"] = graph, derivation

    batches = [int(b) for b in args.batches.split(",")]
    lrs = [float(x) for x in args.lrs.split(",")]
    for scaled in (True, False):
        label = "engine batch rule (lr ~ sqrt(B), 1-beta ~ B)" if scaled else "no batch rule (same lr, betas)"
        print(f"\n{label}: eval loss after {args.tokens:,} tokens; rows = batch, columns = base lr")
        print("batch  " + "  ".join(f"{lr:>7g}" for lr in lrs) + "   best")
        for b in batches:
            t0 = time.time()
            losses = [train(data, rules, b, lr, args.tokens, scaled) for lr in lrs]
            best = lrs[int(np.nanargmin(losses))]
            print(f"{b:<6} " + "  ".join(f"{l:7.4f}" for l in losses) + f"   {best:g}   ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

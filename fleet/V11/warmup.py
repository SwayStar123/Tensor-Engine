"""F200-V11: which clock does a warmup transfer on? (see PREREG.md)

    python fleet/V11/warmup.py pilot|run [--jobs 4]
"""
from __future__ import annotations

import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

VOCAB, SEQ = 16, 32
BASE = {"vocab": VOCAB, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 128, "ctx": SEQ}
BASE_DEPTH = {"stream": 2}
REF_BATCH = 8
BETA1, BETA2 = 0.9, 0.99
OUT = Path(__file__).resolve().parent / "results"
_ENGINE = {}


def engine():
    if not _ENGINE:
        from tensor_engine import ADAM, derive_for, parameterize
        from tensor_engine.model_zoo.models import deep_transformer
        graph = deep_transformer(pos_embed=True)
        d = derive_for(graph, ADAM, init_independent_of=("depth",))
        _ENGINE.update(graph=graph, d=d, rules=dict(parameterize(d, ADAM)))
    return _ENGINE


def chain():
    """A fixed sparse order-2 Markov source over VOCAB symbols."""
    g = torch.Generator().manual_seed(1234)
    gamma = torch.empty(VOCAB * VOCAB, VOCAB).exponential_(generator=g) ** 10.0    # heavy tails: sparse rows
    return gamma / gamma.sum(1, keepdim=True)


def sample(table, batch, g):
    seq = torch.empty(batch, SEQ + 1, dtype=torch.long)
    seq[:, :2] = torch.randint(0, VOCAB, (batch, 2), generator=g)
    for t in range(2, SEQ + 1):
        seq[:, t] = torch.multinomial(table[seq[:, t - 2] * VOCAB + seq[:, t - 1]], 1, generator=g)[:, 0]
    return seq


def lr_factor(t, warmup, steps):
    """Linear warmup over ``warmup`` steps times a cosine to 10% on the fraction clock t / steps."""
    return min(1.0, (t + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t / steps)))


def train(job):
    width, batch, steps, warmup, lr_base, seed = job
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    e = engine()
    model = GraphModel(e["graph"], e["d"], e["rules"], Shape(BASE, {"width": float(width), "depth": 1.0}, BASE_DEPTH))
    # the engine's noise-regime batch rule at fixed tokens, lr ~ B^1/2; betas on the fixed memory class
    groups = param_groups(model, lr_base * math.sqrt(batch / REF_BATCH), 1e-12, base_betas=(BETA1, BETA2), stock=True)
    peaks = [group["lr"] for group in groups]
    opt = torch.optim.Adam(groups)
    table, g = chain(), torch.Generator().manual_seed(seed)
    diverged = False
    for t in range(steps):
        for group, peak in zip(opt.param_groups, peaks):
            group["lr"] = peak * lr_factor(t, warmup, steps)
        seq = sample(table, batch, g)
        logits, _ = model(seq[:, :-1])
        loss = loss_fn(logits, seq[:, 1:])
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    final = math.log(VOCAB)
    if not diverged:
        ge = torch.Generator().manual_seed(99)
        with torch.no_grad():
            seq = sample(table, 1024, ge)
            logits, _ = model(seq[:, :-1])
            final = loss_fn(logits, seq[:, 1:]).item()
        if not math.isfinite(final):
            final, diverged = math.log(VOCAB), True
    return {"width": width, "batch": batch, "steps": steps, "warmup": warmup, "lr": lr_base, "seed": seed,
            "loss": final, "diverged": diverged}


def run_jobs(jobs, path, n):
    OUT.mkdir(exist_ok=True)
    with Pool(n) as pool, open(OUT / path, "w") as f:
        for row in pool.imap_unordered(train, jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()


# name -> (width, batch, steps, warmup grid in steps)
CONDITIONS = {
    "ref": (1, 8, 400, (1, 6, 12, 25, 50, 100, 200)),
    "duration4": (1, 8, 1600, (1, 6, 12, 25, 50, 100, 200, 400, 800)),      # also the batch arm's reference
    "width8": (8, 8, 400, (1, 6, 12, 25, 50, 100, 200)),
    "batch16": (1, 128, 100, (1, 2, 3, 6, 12, 25, 50, 100, 200, 400)),      # duration4's tokens
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "run"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--lrs", default="")
    ap.add_argument("--warmups", default="1,100")
    args = ap.parse_args()
    if args.mode == "pilot":        # reference condition only, seed 100 (not a confirmatory seed)
        width, batch, steps, _ = CONDITIONS["ref"]
        jobs = [(width, batch, steps, int(w), float(lr), 100) for lr in args.lrs.split(",")
                for w in args.warmups.split(",")]
        run_jobs(jobs, "pilot.jsonl", args.jobs)
    else:
        roles = json.loads((Path(__file__).resolve().parent / "roles.json").read_text())
        jobs = [(width, batch, steps, w, lr, seed) for width, batch, steps, grid in CONDITIONS.values()
                for lr in roles.values() for w in grid for seed in (0, 1, 2)]
        jobs.sort(key=lambda j: -j[0] * j[0] * j[1] * j[2])     # longest first
        run_jobs(jobs, "runs.jsonl", args.jobs)


if __name__ == "__main__":
    main()

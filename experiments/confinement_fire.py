"""When does the confinement detector fire, across conditions? (validation; findings 2026-10-02)

The shipped `EngineOptimizer(lr_free=True, anytime=True)` with its derived schedule (`walk.confinement_schedule`:
window = 3 filter memories, a check every memory, the first window from step ``check_every``: first check at
window + check_every), HyperP, CPU, on
* tasks: ``text`` (TinyStories bytes) or ``markov`` (a random sparse order-1 byte chain: a different, easy task),
* modes: ``stream`` (fresh batches every step) or ``fixed`` (one batch: a basin to become confined in),
* widths, batch sizes, and ``r_eps`` (DoG's starting angle: the angle-scale perturbation).
Reports the step the detector fired (t0), the first possible check, and the statistics at the last
checks. A detector that always fires at its first check detects nothing (CLAUDE.md, experiment protocol).

    python -m experiments.confinement_fire --task text --mode stream --widths 1,2 --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from experiments.confinement_null import BASE, BASE_DEPTH
from experiments.position_correlation import DATA
from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.model_zoo.models import deep_transformer

SEQ = 128


class Text:
    def __init__(self):
        raw = np.frombuffer(open(DATA, "rb").read(), dtype=np.uint8)
        self.data = raw[:int(len(raw) * 0.9)]

    def batch(self, n: int, rng) -> torch.Tensor:
        starts = rng.integers(0, len(self.data) - SEQ - 1, n)
        return torch.tensor(np.stack([self.data[i:i + SEQ + 1] for i in starts]), dtype=torch.long)


class Markov:
    """A random order-1 chain over 256 byte values: each symbol has 8 successors with Dirichlet weights."""

    def __init__(self, seed: int = 0, branching: int = 8):
        rng = np.random.default_rng(10_000 + seed)
        self.next = np.stack([rng.choice(256, branching, replace=False) for _ in range(256)])
        self.cum = np.cumsum(rng.dirichlet(np.ones(branching), 256), axis=1)

    def batch(self, n: int, rng) -> torch.Tensor:
        out = np.empty((n, SEQ + 1), dtype=np.int64)
        out[:, 0] = rng.integers(0, 256, n)
        for i in range(SEQ):
            pick = (rng.random((n, 1)) > self.cum[out[:, i]]).sum(1).clip(max=self.cum.shape[1] - 1)
            out[:, i + 1] = self.next[out[:, i], pick]
        return torch.tensor(out)


def run(task, mode: str, width: float, depth: float, batch: int, seed: int, steps: int, r_eps: float,
        window=None, check_every=None) -> dict:
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH))
    opt = EngineOptimizer(param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer), lr_free=True,
                          anytime=True, r_eps=r_eps, window=window, check_every=check_every)
    rng = np.random.default_rng(seed)
    fixed = task.batch(batch, rng)
    for _ in range(steps):
        s = fixed if mode == "fixed" else task.batch(batch, rng)
        loss = loss_fn(model(s[:, :-1])[0], s[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if opt.t0 is not None:
            break
    return {"width": width, "depth": depth, "batch": batch, "seed": seed, "mode": mode, "r_eps": r_eps,
            "t0": opt.t0, "eta0": opt.eta0, "window": opt.window, "check_every": opt.check_every,
            "checks": opt.checks, "loss": loss.item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="text", choices=("text", "markov"))
    ap.add_argument("--mode", default="stream", choices=("fixed", "stream"))
    ap.add_argument("--widths", default="1")
    ap.add_argument("--depths", default="1")
    ap.add_argument("--batches", default="16")
    ap.add_argument("--r-eps", default="0.01")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--window", type=int, default=None, help="default: derived")
    ap.add_argument("--check-every", type=int, default=None, help="default: derived")
    ap.add_argument("--out", default="results/confinement_fire")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    task = Text() if args.task == "text" else Markov()
    for w in (float(x) for x in args.widths.split(",")):
        for dep in (float(x) for x in args.depths.split(",")):
            for b in (int(x) for x in args.batches.split(",")):
                for eps in (float(x) for x in args.r_eps.split(",")):
                    for seed in (int(x) for x in args.seeds.split(",")):
                        r = run(task, args.mode, w, dep, b, seed, args.steps, eps, args.window, args.check_every)
                        tag = f"{args.task}_{args.mode}_w{w:g}_d{dep:g}_b{b}_e{eps:g}_c{r['check_every']}_s{seed}"
                        with open(os.path.join(args.out, tag + ".json"), "w") as fh:
                            json.dump(r, fh)
                        trail = "  ".join(f"{t}:{s:.4f}/{sd:.4f}" for t, s, sd in r["checks"][-4:])
                        first_check = r["window"] + r["check_every"]
                        first = r["t0"] == first_check
                        print(f"{tag}: t0 {r['t0']} (first possible check {first_check}"
                              f"{', AT IT' if first else ''}, every {r['check_every']}), loss {r['loss']:.3f}\n"
                              f"    stat/sd {trail}", flush=True)


if __name__ == "__main__":
    main()

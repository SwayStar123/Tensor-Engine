"""Does the loss-optimal base weight decay transfer across depth under the horizon or the fixed-point reading of
`decay_reading`, and which does the engine's choice (`parameterize(d, ADAM, run=DecayRun(...))`) pick?

alpha = 1/2 pre-norm transformer on a fixed finite training set drawn from a fixed random sparse Markov chain (a
decayed run has an interior held-out optimum), run through the shipped path (`GraphModel`, `param_groups`,
`EngineOptimizer`, every group decayed with the base weight decay). Arms differ only in the weight decay of the groups
whose step share is below 1. Statistic: wd* from a quadratic fit of the seed-mean held-out loss in log wd, the transfer
slope d log wd* / d log L over the depth ratios, both with bootstrap CIs over seeds (every seed shares data, init seed
and batch order across wd, arm and depth). Detector: the same run with an extra L^(1/2) on those groups' wd must move
the slope by -1/2.

    python experiments/decay_regime.py pilot <c> [steps]   # base and deepest wd sweep, horizon arm
    python experiments/decay_regime.py run [--extra]        # grid x arms x depths x seeds, then the table
"""
import argparse
from functools import cache
import dataclasses
import json
import math
import multiprocessing as mp
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.decay_reading import DecayReading, DecayRun
from tensor_engine.model_zoo import models as M
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, DEFAULT_BETAS, _ratios

ROOT = Path(__file__).parents[1] / "results" / "decay_regime"
BASE = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
RATIOS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)
CS = (1.0, 10.0, 40.0)
ARMS = ("horizon", "fixed_point")
LR, STEPS, BATCH, TRAIN_SEQS, HELD_SEQS, SUCCESSORS = 1e-2, 500, 16, 64, 512, 4
GRID_STEP = 2    # wd grid: GRID_POINTS log-spaced points around the c target's wd, a factor sqrt 2 apart
GRID_POINTS = 5
NOISE = 0.5    # fraction of training labels resampled uniformly at each step
BOOTSTRAP = 2000


# the chain's law is drawn once per process, in this order, so every worker sees the same chain
_LAW = np.random.default_rng(0)
_SUCC = np.stack([_LAW.choice(BASE["vocab"], SUCCESSORS, replace=False) for _ in range(BASE["vocab"])])
_CUM = _LAW.dirichlet(np.ones(SUCCESSORS), BASE["vocab"]).cumsum(1)


def sequences(seed, count):
    """``count`` sequences of ctx + 1 tokens from the fixed sparse Markov chain."""
    rng = np.random.default_rng(seed)
    tokens = np.empty((count, BASE["ctx"] + 1), dtype=np.int64)
    tokens[:, 0] = rng.integers(BASE["vocab"], size=count)
    for t in range(1, BASE["ctx"] + 1):
        pick = (rng.random(count)[:, None] > _CUM[tokens[:, t - 1]]).sum(1).clip(max=SUCCESSORS - 1)
        tokens[:, t] = _SUCC[tokens[:, t - 1], pick]
    return torch.from_numpy(tokens)


@cache
def derived():
    graph = M.deep_transformer(branch_scale=Mono.of(depth="-1/2"))
    d = derive_for(graph, ADAM)
    return graph, d, parameterize(d, ADAM)


@cache
def readings():
    """By group whose step share is below 1, its two readings (read at a run with c > 1: both are listed)."""
    _, d, _ = derived()
    rules = parameterize(d, ADAM, run=DecayRun(LR, 1.0, 500))
    return {name: {r.reading.value: r.weight_decay for r in rule.decay_readings}
            for name, rule in rules.items() if rule.decay_readings}


def arm_rules(base, arm, extra):
    """``base`` rules with the weight decay of every group whose step share is below 1 read as ``arm`` says (and
    times L^(1/2) with ``extra``, the detector)."""
    rules = dict(base)
    for name, wd in readings().items():
        rules[name] = dataclasses.replace(base[name], weight_decay=wd[arm] + Mono.of(depth=Fraction(1, 2)) if extra
                                          else wd[arm])
    return rules


def train(arm, ratio, seed, base_wd, steps=STEPS, extra=False):
    """Held-out cross-entropy after ``steps`` AdamW steps (minibatches of the seed's fixed training set, ``NOISE`` of its labels fresh noise), the clean training
    loss and the last step's RMS realised step of the share < 1 groups."""
    graph, d, base = derived()
    rules = arm_rules(base, arm, extra)
    shape = Shape(BASE, _ratios("depth", ratio), {"stream": 2})
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, shape)
    groups = param_groups(model, LR, BASE_EPS, optimizer=ADAM, base_weight_decay=base_wd, base_betas=DEFAULT_BETAS)
    optimizer = EngineOptimizer(groups)
    train_set, held = sequences(1000 + seed, TRAIN_SEQS), sequences(5000, HELD_SEQS)
    order = np.random.default_rng(seed)
    noise_rng = torch.Generator().manual_seed(seed)
    vocab = BASE["vocab"]

    def loss(tokens, noise=0.0):
        targets = tokens[:, 1:]
        if noise:    # fresh uniform labels at a fraction of positions, so the training loss has a floor
            targets = torch.where(torch.rand(targets.shape, generator=noise_rng) < noise,
                                  torch.randint(0, vocab, targets.shape, generator=noise_rng), targets)
        (y,) = model(None, inputs={"tokens": F.one_hot(tokens[:, :-1], vocab).float()})[0]
        return F.cross_entropy(y.reshape(-1, vocab), targets.reshape(-1))

    step_rms = 0.0
    for t in range(steps):
        before = {k: p.detach().clone() for k, p in model.params.items()} if t == steps - 1 else None
        optimizer.zero_grad()
        loss(train_set[order.choice(TRAIN_SEQS, BATCH, replace=False)], NOISE).backward()
        optimizer.step()
    for g in groups:
        if g["name"].rsplit("__", 1)[0] in readings():    # the realised step u = (decayed weight - new weight) / lr
            p = model.params[g["name"]]
            u = (before[g["name"]] * (1 - g["lr"] * g["weight_decay"]) - p.detach()) / g["lr"]
            step_rms += float(u.pow(2).mean().sqrt()) / sum(1 for h in groups if h["name"].rsplit("__", 1)[0] in readings())
    with torch.no_grad():
        return float(loss(held)), float(loss(train_set)), step_rms


def grid(c, steps=STEPS):
    centre = c / (LR * steps)
    return [centre * GRID_STEP ** (i - GRID_POINTS // 2) for i in range(GRID_POINTS)]


def job(args):
    torch.set_num_threads(1)
    c, steps, arm, ratio, wd, seed, extra = args
    held, fit, step = train(arm, ratio, seed, wd, steps, extra)
    return {"c": c, "steps": steps, "arm": arm, "ratio": ratio, "wd": wd, "seed": seed, "extra": extra,
            "held": held, "train": fit, "step_rms": step}


def vertex(log_wd, loss):
    """The quadratic fit's vertex in log wd, NaN when the fit is not convex or its vertex is off the grid."""
    a, b, _ = np.polyfit(log_wd, loss, 2)
    x = -b / (2 * a)
    return x if a > 0 and log_wd.min() <= x <= log_wd.max() else math.nan


def estimates(rows, c, arm, extra, rng=None):
    """({ratio: log wd*}, slope) from the seed-mean curves, over a bootstrap resample of the seeds if ``rng``."""
    mine = [r for r in rows if (r["c"], r["arm"], r["extra"]) == (c, arm, extra)]
    seeds = sorted({r["seed"] for r in mine})
    picks = list(rng.choice(seeds, len(seeds))) if rng is not None else seeds
    star = {}
    for ratio in sorted({r["ratio"] for r in mine}):
        wds = sorted({r["wd"] for r in mine if r["ratio"] == ratio})
        curve = [np.mean([r["held"] for s in picks for r in mine
                          if r["ratio"] == ratio and r["wd"] == wd and r["seed"] == s]) for wd in wds]
        star[ratio] = vertex(np.log(wds), np.array(curve))
    ok = [(math.log(k), v) for k, v in star.items() if not math.isnan(v)]
    slope = np.polyfit(*zip(*ok), 1)[0] if len(ok) >= 3 else math.nan
    return star, slope


def summary(rows):
    rng = np.random.default_rng(0)
    out = []
    for c, arm, extra in sorted({(r["c"], r["arm"], r["extra"]) for r in rows}):
        star, slope = estimates(rows, c, arm, extra)
        boots = [estimates(rows, c, arm, extra, rng) for _ in range(BOOTSTRAP)]
        slopes = np.array([s for _, s in boots])
        lo, hi = np.nanpercentile(slopes, [2.5, 97.5])
        out.append({"c": c, "arm": arm, "extra": extra, "wd_star": {k: math.exp(v) for k, v in star.items()},
                    "slope": slope, "ci": [lo, hi], "valid_boot": float(np.mean(~np.isnan(slopes)))})
        print(json.dumps(out[-1]), flush=True)
    return out


def engine_choice(c, steps):
    """The engine's reading (or undetermined) per share < 1 group for the declared run at the c target."""
    _, d, _ = derived()
    rules = parameterize(d, ADAM, run=DecayRun(LR, c / (LR * steps), steps))
    return {n: ("undetermined" if isinstance(r.weight_decay, Undetermined) else r.decay_reading.value)
            for n, r in rules.items() if r.decay_readings}


def pilot(c, steps):
    pool = mp.get_context("spawn").Pool(3)
    wds = grid(c, steps)
    jobs = [(c, steps, "horizon", ratio, wd, s, False) for ratio in (1, RATIOS[-1]) for wd in wds for s in SEEDS[:1]]
    for r in pool.imap(job, jobs):
        print(json.dumps(r), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "run", "report"))
    parser.add_argument("c", nargs="?", type=float)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("--cs", nargs="+", type=float, default=CS)
    parser.add_argument("--ratios", nargs="+", type=int, default=RATIOS)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "runs.jsonl"
    if args.mode == "pilot":
        pilot(args.c, args.steps)
        return
    key = ("c", "steps", "arm", "ratio", "wd", "seed", "extra")
    done = {tuple(r[k] for k in key) for r in map(json.loads, path.open())} if path.exists() else set()
    jobs = [(c, args.steps, arm, ratio, wd, s, args.extra) for c in args.cs for arm in args.arms
            for ratio in args.ratios for wd in grid(c, args.steps) for s in SEEDS
            if (c, args.steps, arm, ratio, wd, s, args.extra) not in done]
    if args.mode == "run":
        with mp.get_context("spawn").Pool(3) as pool, path.open("a") as f:
            for r in pool.imap_unordered(job, jobs):
                f.write(json.dumps(r) + "\n")
                f.flush()
    rows = [json.loads(line) for line in path.open()]
    table = summary(rows)
    steps = {r["c"]: r["steps"] for r in rows}
    engine = {c: engine_choice(c, steps[c]) for c in steps}
    (ROOT / "summary.json").write_text(json.dumps({"engine": engine, "table": table}, indent=1))


if __name__ == "__main__":
    main()

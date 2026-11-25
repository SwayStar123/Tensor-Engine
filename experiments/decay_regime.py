"""Does the loss-optimal base weight decay transfer across depth under the horizon or the fixed-point reading of
`decay_reading`?

alpha = 1/2 pre-norm transformer on a fixed finite training set drawn from a fixed random sparse Markov chain with
half the training labels resampled each step (a loss floor), run through the shipped path (`GraphModel`,
`param_groups`, `EngineOptimizer`). Both arms are built by the engine: horizon = `parameterize(d, ADAM)` (its default
reading), fixed point = `parameterize(d, ADAM, run=DecayRun(lr, wd, steps, coherent=True))` at each grid point's own
base run. Statistic: wd* from a quadratic fit of the seed-mean held-out loss in log wd and the slope d log wd* / d log L
over the depth ratios, descriptive (the contrast has no calibrated null); bootstrap over seeds, the arms paired (every
seed shares data, init seed and batch order across wd, arm and depth). Detector: an extra L^(1/2) on the lazy groups'
wd, against the response expected from the measured per-set curvatures (`expected_response`).

    python experiments/decay_regime.py pilot [--steps S]   # base and deepest wd sweep, horizon arm
    python experiments/decay_regime.py run                  # every cell, arm, depth and seed, then the table
"""
import argparse
from collections import Counter
from functools import cache
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.decay_reading import DECAY_HORIZON, DecayRun
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo import models as M
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, DEFAULT_BETAS, _ratios

ROOT = Path(__file__).parents[1] / "results" / "decay_regime"
BASE = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
CELLS = {(2.0, 500): (1, 2, 4, 8), (10.0, 2500): (1, 2, 4)}    # (c target, steps): depth ratios
CS = {500: 2.0, 2500: 10.0}
SEEDS = (0, 1, 2)
LR, BATCH, TRAIN_SEQS, HELD_SEQS, SUCCESSORS = 1e-2, 16, 64, 512, 4
GRID_STEP = 2    # wd grid: GRID_POINTS log-spaced points around the c target's wd, a factor 2 apart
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
    return graph, derive_for(graph, ADAM)


@cache
def lazy_groups():
    """The groups whose step share is below 1 (the engine's no-run rules carry the share)."""
    _, d = derived()
    return frozenset(n for n, r in parameterize(d, ADAM).items() if r.step_share not in (None, ONE))


def engine_cell(arm, ratio, wd, steps, coherent=True, seed=0):
    """(model, groups, answer) for ``arm`` at one size and base run. horizon: the engine's no-run rules; fixed_point: a
    declared run at this grid point. ``answer``: the engine's reading per lazy group (fixed_point / horizon /
    undetermined) and ``render`` ("ok", or the refusal of `param_groups`); model and groups are None unless the arm's
    reading holds for every lazy group and the render is accepted."""
    graph, d = derived()
    run = None if arm == "horizon" else DecayRun(LR, wd, steps, coherent=coherent)
    rules = parameterize(d, ADAM, run=run)
    lazy = {n: rules[n] for n in lazy_groups()}
    reads = {n: "undetermined" if isinstance(r.weight_decay, Undetermined)
             else r.decay_reading.value if r.decay_reading else "horizon" for n, r in lazy.items()}
    if run is None:
        assert all(DECAY_HORIZON in r.assumes for r in lazy.values()), "horizon arm without its stated reading"
    answer = {"reads": dict(Counter(reads.values())), "render": "ok"}
    torch.manual_seed(seed)
    try:
        model = GraphModel(graph, d, rules, Shape(BASE, _ratios("depth", ratio), {"stream": 2}))
        groups = param_groups(model, LR, BASE_EPS, optimizer=ADAM, base_weight_decay=wd, base_betas=DEFAULT_BETAS,
                              base_steps=steps)
    except (DerivationError, ValueError) as e:
        answer["render"] = f"refused: {e}"
        return None, None, answer
    if set(reads.values()) != {arm}:
        return None, None, answer
    return model, groups, answer


def train(arm, ratio, seed, wd, steps, probe=""):
    """(held-out cross-entropy, clean training loss, last step's RMS realised step of the lazy groups, engine answer)
    after ``steps`` AdamW steps (minibatches of the seed's fixed training set, ``NOISE`` of its labels fresh noise).
    ``probe``: "extra" multiplies the lazy groups' rendered wd by ratio^(1/2) (detector); "A" / "B" render the base
    wd at the grid centre and scale the lazy / other groups' wd to ``wd`` (their sensitivities)."""
    centre = grid_centre(steps)
    model, groups, answer = engine_cell(arm, ratio, centre if probe in ("A", "B") else wd, steps, seed=seed)
    if model is None:
        return None, None, None, answer
    for g in groups:
        lazy = g["name"].rsplit("__", 1)[0] in lazy_groups()
        if probe == "extra" and lazy:
            g["weight_decay"] *= ratio ** 0.5
        elif (probe, lazy) in (("A", True), ("B", False)):
            g["weight_decay"] *= wd / centre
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

    for t in range(steps):
        before = {k: p.detach().clone() for k, p in model.params.items()} if t == steps - 1 else None
        optimizer.zero_grad()
        loss(train_set[order.choice(TRAIN_SEQS, BATCH, replace=False)], NOISE).backward()
        optimizer.step()
    lazy = [g for g in groups if g["name"].rsplit("__", 1)[0] in lazy_groups()]
    step_rms = 0.0
    for g in lazy:    # the realised step u = (decayed weight - new weight) / lr
        p = model.params[g["name"]]
        u = (before[g["name"]] * (1 - g["lr"] * g["weight_decay"]) - p.detach()) / g["lr"]
        step_rms += float(u.pow(2).mean().sqrt()) / len(lazy)
    with torch.no_grad():
        return float(loss(held)), float(loss(train_set)), step_rms, answer


def grid_centre(steps):
    return CS[steps] / (LR * steps)


def grid(steps):
    return [grid_centre(steps) * GRID_STEP ** (i - GRID_POINTS // 2) for i in range(GRID_POINTS)]


def job(args):
    torch.set_num_threads(1)
    c, steps, arm, ratio, wd, seed, probe = args
    held, fit, step, answer = train(arm, ratio, seed, wd, steps, probe)
    return {"c": c, "steps": steps, "arm": arm, "ratio": ratio, "wd": wd, "seed": seed, "probe": probe,
            "held": held, "train": fit, "step_rms": step, "engine": answer}


def vertex(log_wd, loss):
    """The quadratic fit's vertex in log wd, NaN when the fit is not convex or its vertex is off the grid."""
    a, b, _ = np.polyfit(log_wd, loss, 2)
    x = -b / (2 * a)
    return x if a > 0 and log_wd.min() <= x <= log_wd.max() else math.nan


def curves(rows, cell, arm, probe, picks):
    """{ratio: (log wds, seed-mean held loss over ``picks``)} of one (c, steps) cell's arm."""
    mine = [r for r in rows if (r["c"], r["steps"], r["arm"], r["probe"]) == (*cell, arm, probe)
            and r["held"] is not None and r["seed"] in set(picks)]
    out = {}
    for ratio in sorted({r["ratio"] for r in mine}):
        wds = sorted({r["wd"] for r in mine if r["ratio"] == ratio})
        by = {(r["wd"], r["seed"]): r["held"] for r in mine if r["ratio"] == ratio}
        out[ratio] = (np.log(wds), np.array([np.mean([by[wd, s] for s in picks if (wd, s) in by]) for wd in wds]))
    return out


def estimates(rows, cell, arm, probe, picks):
    """({ratio: log wd*}, slope of log wd* in log ratio) from the seed-mean curves over ``picks`` (seeds, repeats
    allowed); NaN where the curve has no interior optimum (slope: fewer than 3 ratios have one)."""
    star = {ratio: vertex(x, y) for ratio, (x, y) in curves(rows, cell, arm, probe, picks).items()}
    ok = [(math.log(k), v) for k, v in star.items() if not math.isnan(v)]
    return star, (np.polyfit(*zip(*ok), 1)[0] if len(ok) >= 3 else math.nan)


def expected_response(rows, cell, picks):
    """The detector's expected slope response (the extra L^(1/2) on the lazy set A, horizon arm). Loss ~ quadratic in
    the log wd of A and of the others B: curvatures kA, kB (sweeps of one set about the grid centre) and kT (the
    uniform sweep, the horizon arm itself); the cross term follows from kT = kA + kB + 2 kAB and the joint optimum moves
    by -(1/2 ln r) (kA + kAB) / kT = -(1/2 ln r) (kT + kA - kB) / (2 kT). NaN where a curvature is not convex."""
    k = {name: {r: np.polyfit(x, y, 2)[0] for r, (x, y) in curves(rows, cell, "horizon", probe, picks).items()}
         for name, probe in (("A", "A"), ("B", "B"), ("T", ""))}
    ratios = sorted(set(k["A"]) & set(k["B"]) & set(k["T"]))
    if len(ratios) < 3 or any(k[n][r] <= 0 for n in k for r in ratios):
        return math.nan, {}
    share = {r: (k["T"][r] + k["A"][r] - k["B"][r]) / (2 * k["T"][r]) for r in ratios}
    shift = [-0.5 * math.log(r) * share[r] for r in ratios]
    return np.polyfit([math.log(r) for r in ratios], shift, 1)[0], share


def interval(values):
    ok = [v for v in values if not math.isnan(v)]
    return [float(x) for x in np.percentile(ok, [2.5, 97.5])] if ok else [math.nan, math.nan]


def summary(rows, cell):
    """One (c, steps) cell's table: wd* per arm and depth with seed-bootstrap CIs (resamples without an interior optimum
    or with other depth coverage than the point estimate are counted), the descriptive slope per arm, the paired
    contrast (the arms share each resample) and the detector's response against its expectation."""
    rng = np.random.default_rng(0)
    seeds = sorted({r["seed"] for r in rows})
    arms = [("horizon", ""), ("fixed_point", ""), ("horizon", "extra")]
    point = {a: estimates(rows, cell, *a, seeds) for a in arms}
    boots = []
    for _ in range(BOOTSTRAP):
        picks = [int(s) for s in rng.choice(seeds, len(seeds))]
        boots.append(({a: estimates(rows, cell, *a, picks) for a in arms}, expected_response(rows, cell, picks)[0]))
    out = {"c": cell[0], "steps": cell[1], "resamples": BOOTSTRAP}
    for a, (star, slope) in point.items():
        covered = {k for k, v in star.items() if not math.isnan(v)}
        out[a[0] + ("+extra" if a[1] else "")] = {
            "wd_star": {k: None if math.isnan(v) else math.exp(v) for k, v in star.items()},
            "wd_star_ci": {k: [math.exp(x) for x in interval([b[0][a][0].get(k, math.nan) for b in boots])]
                           for k in star},
            "no_interior": {k: sum(math.isnan(b[0][a][0].get(k, math.nan)) for b in boots) for k in star},
            "coverage_changed": sum({k for k, v in b[0][a][0].items() if not math.isnan(v)} != covered for b in boots),
            "slope": slope, "slope_ci": interval([b[0][a][1] for b in boots]),
            "slope_failed": sum(math.isnan(b[0][a][1]) for b in boots)}
    for name, (a, b) in {"contrast": (("fixed_point", ""), ("horizon", "")),
                         "detector": (("horizon", "extra"), ("horizon", ""))}.items():
        diffs = [x[0][a][1] - x[0][b][1] for x in boots]
        out[name] = {"estimate": point[a][1] - point[b][1], "ci": interval(diffs),
                     "failed": sum(math.isnan(v) for v in diffs), "sd": float(np.nanstd(diffs))}
    expect, share = expected_response(rows, cell, seeds)
    out["detector"].update(expected=expect, expected_ci=interval([b[1] for b in boots]), lazy_share=share,
                           failed_expected=sum(math.isnan(b[1]) for b in boots))
    return out


def engine_table():
    """By cell, grid wd and depth, the engine's answer for the fixed-point arm's declared run, coherent True and False."""
    return {f"c={c} steps={steps} wd={wd:.4g} ratio={ratio} coherent={coherent}":
            engine_cell("fixed_point", ratio, wd, steps, coherent)[2]
            for (c, steps), ratios in CELLS.items() for wd in grid(steps) for ratio in ratios
            for coherent in (True, False)}


def pilot(steps):
    ratios = CELLS[(CS[steps], steps)]
    jobs = [(CS[steps], steps, "horizon", ratio, wd, 0, "") for ratio in (1, ratios[-1]) for wd in grid(steps)]
    for r in mp.get_context("spawn").Pool(3).imap(job, jobs):
        print(json.dumps(r), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "run", "report"))
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "runs.jsonl"
    if args.mode == "pilot":
        pilot(args.steps)
        return
    key = ("c", "steps", "arm", "ratio", "wd", "seed", "probe")
    done = {tuple(r[k] for k in key) for r in map(json.loads, path.open())} if path.exists() else set()
    sets = (("horizon", ""), ("fixed_point", ""), ("horizon", "extra"), ("horizon", "A"), ("horizon", "B"))
    jobs = [(c, steps, arm, ratio, wd, s, probe) for (c, steps), ratios in CELLS.items() for arm, probe in sets
            for ratio in ratios for wd in grid(steps) for s in SEEDS
            if (c, steps, arm, ratio, wd, s, probe) not in done]
    jobs.sort(key=lambda j: -j[1] * j[3])       # longest first
    if args.mode == "run":
        with mp.get_context("spawn").Pool(3) as pool, path.open("a") as f:
            for r in pool.imap_unordered(job, jobs):
                f.write(json.dumps(r) + "\n")
                f.flush()
    rows = [json.loads(line) for line in path.open()]
    table = []
    for cell in CELLS:
        table.append(summary(rows, cell))
        print(json.dumps(table[-1]), flush=True)
    (ROOT / "summary.json").write_text(json.dumps({"engine": engine_table(), "table": table}, indent=1))


if __name__ == "__main__":
    main()

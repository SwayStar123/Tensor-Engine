"""One run of the depth-coherence check (PREREGISTRATION.md); appends a JSON line to OUT.

    python research/depth_coherence/train.py OUT MODEL DEPTH K SEED

MODEL prenorm | attnres (`attnres_depth/models.py`, the `branch_depth_exponent` harness) or mhc
(`mhc_transfer/mhc_models.py`, its harness, engine arm). The engine's init, groups and coefficients at DEPTH, the branch
outputs' (wo, w2) init and lr x 2^K, each model's base lr and steps. Probes on a fixed batch: each block's (mHC: each
sublayer's branch) output change from init at fixed fractions of training, and its change over one step at half of it.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "attnres_depth"), str(HERE.parent / "mhc_transfer")]

from run import BATCH, SEQ, evaluate, schedule  # noqa: E402
from experiments.xarch_common import python_source  # noqa: E402

BASE = {"prenorm": (-5.5, 400), "attnres": (-8.0, 400), "mhc": (-6.0, 200)}     # each study's base log2 lr and steps
CHECKPOINTS = (0.25, 0.5, 1.0)
PROBE = 8


def harness(path: Path):
    spec = importlib.util.spec_from_file_location(path.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def coherence(changes) -> dict:
    """The blocks' changes Delta_b: sum ratio R = |sum Delta_b| / sum |Delta_b|, and their common share's square, the
    norm-weighted mean pairwise cosine rho^2 = sum_{b != c} <Delta_b, Delta_c> / sum_{b != c} |Delta_b| |Delta_c|
    (`assumptions.DEPTH_COHERENCE`: R^2 (sum |Delta|)^2 = sum |Delta|^2 + rho^2 ((sum |Delta|)^2 - sum |Delta|^2))."""
    flat = torch.stack([c.flatten().double() for c in changes])
    norms = flat.norm(dim=1)
    total, squares = norms.sum(), norms.pow(2).sum()
    summed = flat.sum(0).norm()
    return {"sum_ratio": (summed / total).item(),
            "rho2": ((summed.pow(2) - squares) / (total.pow(2) - squares)).item(), "blocks": len(changes)}


def model_parts(model: str, depth: int, k: float, seed: int, width: int):
    """The net, its optimizer, and a function returning the per-block outputs of a probe forward."""
    if model == "mhc":
        h = harness(HERE.parent / "mhc_transfer" / "train.py")
        traced, rules = h.engine()
        net, opt = h.build(traced, rules, "engine", h.W0, depth, BASE[model][0], seed, k)
        probe = h.Probe(net)

        def outputs(x):
            probe.on, probe.rows = True, []
            with torch.no_grad():
                net(x)
            probe.on = False
            return [r["F"] for r in probe.rows]
        return net, opt, outputs
    h = harness(HERE.parent / "branch_depth_exponent" / "train.py")
    sys.modules["run"].WIDTH = width         # `run.build`'s width (its engine is traced at width 64)
    attnres = model == "attnres"
    traced, rules = h.engine(attnres)
    net, opt, _ = h.build(traced, rules, attnres, "engine", depth, BASE[model][0], seed, k)
    probe = h.Probe(net)
    h.models.depth_read = probe.read

    def outputs(x):
        probe.on, probe.reads, probe.writes, probe.inputs = True, [], [], []
        with torch.no_grad():
            net(x)
        probe.on = False
        return probe.writes
    return net, opt, outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model", choices=tuple(BASE))
    p.add_argument("depth", type=int)
    p.add_argument("k", type=float)
    p.add_argument("seed", type=int)
    p.add_argument("--width", type=int, default=64, help="pre-norm / AttnRes only")
    a = p.parse_args()
    assert a.width == 64 or a.model != "mhc", "mhc runs at width 64"
    torch.set_num_threads(1)
    steps = BASE[a.model][1]
    net, opt, outputs = model_parts(a.model, a.depth, a.k, a.seed, a.width)
    data = python_source()
    data.seq, data.eval_windows = SEQ, 256
    (probe_x,), _ = data.batch(torch.Generator().manual_seed(999), PROBE)
    marks = {round(f * steps): f for f in CHECKPOINTS}
    half = round(0.5 * steps)
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(1000 + a.seed)
    start, train, status, probes = time.time(), [], "complete", []
    init = outputs(probe_x)
    before = None
    for t in range(steps + 1):
        if t in marks:
            now = outputs(probe_x)
            probes.append({"fraction": marks[t], "cumulative": coherence([o - o0 for o, o0 in zip(now, init)])})
            if t == half:
                before = now
        if t == half + 1:
            probes.append({"fraction": "step at 0.5",
                           "step": coherence([o - o0 for o, o0 in zip(outputs(probe_x), before)])})
        if t == steps:
            break
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * schedule(t, steps)
        (x,), y = data.batch(gen, BATCH)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            status = "diverged"
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        train.append(loss.item())
    done = status == "complete"
    row = {"model": a.model, "width": a.width, "depth": a.depth, "k": a.k, "seed": a.seed, "steps": steps, "log2_lr": BASE[a.model][0],
           "status": status, "secs": round(time.time() - start, 1),
           "val": evaluate(net, data, "val") if done else None,
           "test": evaluate(net, data, "test") if done else None, "probes": probes}
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "probes"}))


if __name__ == "__main__":
    main()

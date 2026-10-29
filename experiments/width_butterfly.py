"""Width tames the butterfly? Function- vs weight-space divergence of rounding-only run pairs across width.

Preregistered in `experiments/width_butterfly_preregistration.md` (committed before the first run). Pairs share init
and data and differ only in rounding: bf16 autocast compute, or a permuted batch row order (reduction order only).
The null is two fp32 runs with different init seeds on the same data. Arms: the engine's rules through the shipped
frontend path, SP at a fixed lr, and SP with lr ∝ 1/width. Validation only; nothing here feeds the engine.

    python -m experiments.width_butterfly            # ~15 min on 2 threads
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.torch_models import MLP

D_IN, CLASSES, BATCH, EVAL = 32, 10, 64, 1024
CHECKPOINTS = (1, 3, 10, 30, 100, 300)
MATRICES = ("fc2.weight", "head.weight")
BASE_WIDTH = 64


def task(steps: int):
    """Teacher-labelled Gaussian inputs: one fixed training stream and a held-out set, shared by every run."""
    g = torch.Generator().manual_seed(1000)
    teacher = (torch.randn(D_IN, 64, generator=g) / D_IN ** 0.5, torch.randn(64, CLASSES, generator=g) / 8)

    def label(x):
        return (torch.tanh(x @ teacher[0]) @ teacher[1]).argmax(-1)

    xs = torch.randn(steps, BATCH, D_IN, generator=g)
    perms = torch.stack([torch.randperm(BATCH, generator=g) for _ in range(steps)])
    x_eval = torch.randn(EVAL, D_IN, generator=g)
    return xs, label(xs), perms, x_eval, label(x_eval)


def build(arm: str, width: int, lr: float, seed: int, traced, rules):
    torch.manual_seed(seed)
    model = MLP(width, D_IN, CLASSES)
    if arm == "engine":
        scale = {"width": width}
        traced.init_(model, rules, scale)
        traced.apply_multipliers(model, rules, scale)
        groups = traced.param_groups(model, rules, scale, lr, base_eps=1e-12)
        return model, torch.optim.Adam(groups, betas=(0.9, 0.99))
    lr = lr * BASE_WIDTH / width if arm == "sp_inv" else lr
    return model, torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-12)


def run(arm, width, lr, seed, variant, data, traced, rules, steps):
    """Train once; return held-out logits and (W_t - W_0) of `MATRICES` at each checkpoint, and the final loss."""
    xs, ys, perms, x_eval, y_eval = data
    model, opt = build(arm, width, lr, seed, traced, rules)
    params = dict(model.named_parameters())
    w0 = {k: params[k].detach().clone() for k in MATRICES}
    base = [g["lr"] for g in opt.param_groups]
    warmup = max(1, steps // 20)
    out = {}
    for step in range(steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warmup)
        x, y = xs[step], ys[step]
        if variant == "reorder":
            x, y = x[perms[step]], y[perms[step]]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=variant == "bf16"):
            loss = F.cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            return None
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step + 1 in CHECKPOINTS:
            with torch.no_grad():       # the function is read in fp32 for every variant
                out[step + 1] = (model(x_eval), {k: params[k].detach() - w0[k] for k in MATRICES})
    with torch.no_grad():
        final = F.cross_entropy(model(x_eval), y_eval).item()
    return out, final


def rms(t: torch.Tensor) -> float:
    return t.pow(2).mean().sqrt().item()


def divergence(a, b, steps):
    """Per checkpoint: D_f relative to RMS of a's logits, and D_W relative to a's update, per matrix."""
    rows = {}
    for t in (c for c in CHECKPOINTS if c <= steps):
        (fa, wa), (fb, wb) = a[t], b[t]
        rows[str(t)] = {"f": rms(fa - fb) / rms(fa),
                        **{k: (wa[k] - wb[k]).norm().item() / wa[k].norm().item() for k in MATRICES}}
    return rows


def tune(arm, data, traced, rules, steps):
    losses = {}
    for e in range(-12, -4):
        result = run(arm, BASE_WIDTH, 2.0 ** e, 0, "ref", data, traced, rules, steps)
        losses[e] = math.inf if result is None else result[1]
    best = min(losses, key=losses.get)
    print(f"{arm}: base-width held-out loss by log2 lr {losses} -> 2^{best}", flush=True)
    return 2.0 ** best


def slope(widths, values):
    keep = [(w, v) for w, v in zip(widths, values) if v is not None and v > 0 and math.isfinite(v)]
    if len(keep) < 3:
        return None
    x, y = np.log([w for w, _ in keep]), np.log([v for _, v in keep])
    return float(np.polyfit(x, y, 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="64,128,256,512,1024,2048")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--arms", default="engine,sp,sp_inv")
    ap.add_argument("--out", default="results/width_butterfly.json")
    args = ap.parse_args()
    torch.set_num_threads(2)
    widths = [int(w) for w in args.widths.split(",")]
    data = task(args.steps)
    traced = trace(MLP, lambda m: (torch.randn(2, D_IN),), (BASE_WIDTH, 2 * BASE_WIDTH), {"x": "BF"})
    derivation = derive(traced.graph)
    assert not derivation.issues, derivation.issues
    rules = parameterize(derivation, ADAM)
    t_start = time.time()
    lrs = {"engine": tune("engine", data, traced, rules, args.steps)}
    lrs["sp"] = lrs["sp_inv"] = tune("sp", data, traced, rules, args.steps)

    results = {"lrs": lrs, "steps": args.steps, "widths": widths, "rows": []}
    for arm in args.arms.split(","):
        for width in widths:
            t0 = time.time()
            refs = [run(arm, width, lrs[arm], s, "ref", data, traced, rules, args.steps) for s in range(args.seeds)]
            if width == widths[0]:
                again = run(arm, width, lrs[arm], 0, "ref", data, traced, rules, args.steps)
                if again is None or refs[0] is None:
                    print(f"{arm} n={width}: seed-0 reference diverged, repeat check skipped", flush=True)
                    results["rows"].append({"arm": arm, "width": width, "pair": "repeat", "seed": 0, "diverged": True})
                else:
                    identical = all(torch.equal(again[0][t][0], refs[0][0][t][0]) for t in again[0])
                    results["rows"].append({"arm": arm, "width": width, "pair": "repeat", "seed": 0,
                                            "bitwise": identical})
            for s in range(args.seeds):
                pairs = {"null": refs[(s + 1) % args.seeds]}
                pairs.update({v: run(arm, width, lrs[arm], s, v, data, traced, rules, args.steps)
                              for v in ("bf16", "reorder")})
                for pair, other in pairs.items():
                    row = {"arm": arm, "width": width, "pair": pair, "seed": s,
                           "loss": None if refs[s] is None else refs[s][1]}
                    if refs[s] is None or other is None:
                        row["diverged"] = True
                    else:
                        row["div"] = divergence(refs[s][0], other[0], args.steps)
                    results["rows"].append(row)
            lost = sum(r["arm"] == arm and r["width"] == width and r.get("diverged", False) for r in results["rows"])
            print(f"{arm} n={width} done ({time.time() - t0:.0f}s), diverged rows {lost}", flush=True)
    results["seconds"] = time.time() - t_start
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    report(results, args.seeds)


def lookup(results, arm, pair, seed, width):
    for r in results["rows"]:
        if (r["arm"], r["pair"], r["seed"], r["width"]) == (arm, pair, seed, width):
            return r
    return None


def value(row, step, key):
    if row is None or row.get("diverged"):
        return None
    return row["div"][str(step)][key]


def report(results, seeds):
    widths, final = results["widths"], max(c for c in CHECKPOINTS if c <= results["steps"])
    arms = sorted({r["arm"] for r in results["rows"]}, key=["engine", "sp", "sp_inv"].index)
    for r in results["rows"]:
        if r["pair"] == "repeat":
            print(f"repeat {r['arm']} n={r['width']}: "
                  + ("diverged" if r.get("diverged") else f"bitwise identical = {r['bitwise']}"))
    for arm in arms:
        for pair in ("bf16", "reorder", "null"):
            for key in ("f",) + MATRICES:
                print(f"\n{arm} {pair} {key}: mean over seeds [min, max]; columns = steps {CHECKPOINTS}")
                for width in widths:
                    cells = []
                    for t in (c for c in CHECKPOINTS if c <= results["steps"]):
                        vs = [value(lookup(results, arm, pair, s, width), t, key) for s in range(seeds)]
                        vs = [v for v in vs if v is not None]
                        cells.append(f"{np.mean(vs):.2e}" if vs else "  diverged")
                    print(f"  n={width:<5} " + " ".join(cells))
                per_seed = [slope(widths, [value(lookup(results, arm, pair, s, w), final, key) for w in widths])
                            for s in range(seeds)]
                per_seed = [p for p in per_seed if p is not None]
                if per_seed:
                    print(f"  slope vs n at step {final}: {np.mean(per_seed):+.3f} "
                          f"[{min(per_seed):+.3f}, {max(per_seed):+.3f}]")
                step1 = [slope(widths, [value(lookup(results, arm, pair, s, w), 1, key) for w in widths])
                         for s in range(seeds)]
                step1 = [p for p in step1 if p is not None]
                if key == "f" and step1:
                    print(f"  slope vs n at step 1: {np.mean(step1):+.3f} [{min(step1):+.3f}, {max(step1):+.3f}]")
        for pair in ("bf16", "reorder"):
            print(f"\n{arm} {pair}: precision D_f / null D_f at step {final}, and t* (first checkpoint >= 0.5 x null)")
            for width in widths:
                ratios, stars = [], []
                for s in range(seeds):
                    p, n = lookup(results, arm, pair, s, width), lookup(results, arm, "null", s, width)
                    if value(p, final, "f") is None or value(n, final, "f") is None:
                        continue
                    ratios.append(value(p, final, "f") / value(n, final, "f"))
                    hit = [t for t in CHECKPOINTS if t <= results["steps"]
                           and value(p, t, "f") >= 0.5 * value(n, t, "f")]
                    stars.append(hit[0] if hit else None)
                print(f"  n={width:<5} ratio {np.mean(ratios) if ratios else float('nan'):.3f} "
                      f"[{min(ratios, default=float('nan')):.3f}, {max(ratios, default=float('nan')):.3f}]  t* {stars}")


if __name__ == "__main__":
    main()

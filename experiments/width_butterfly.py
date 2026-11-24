"""Width tames the butterfly? Function- vs weight-space divergence of rounding-only run pairs across width.

Preregistered in `experiments/width_butterfly_preregistration.md` (committed before the first run). Pairs share init
and data and differ only in rounding: bf16 autocast compute, or a permuted batch row order (reduction order only).
The null is two fp32 runs with different init seeds on the same data. Arms: the engine's rules through the shipped
frontend path, SP at a fixed lr, and SP with lr ∝ 1/width. Validation only; nothing here feeds the engine.

    python -m experiments.width_butterfly            # ~11 min on 2 threads
    python -m experiments.width_butterfly --report results/width_butterfly.json   # tables and verdicts only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive_for, parameterize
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
        traced.init_(model, rules, scale, reference=traced.bases)
        traced.apply_multipliers(model, rules, scale, reference=traced.bases)
        groups = traced.param_groups(model, rules, scale, lr, base_eps=1e-12, base_betas=(0.9, 0.99),
                                     reference=traced.bases)
        return model, torch.optim.Adam(groups, betas=(0.9, 0.99))
    lr = lr * BASE_WIDTH / width if arm == "sp_inv" else lr
    return model, torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-12)


def run(arm, width, lr, seed, variant, data, traced, rules, steps, checkpoints=CHECKPOINTS, warmup=None):
    """Train once; return held-out logits and (W_t - W_0) of `MATRICES` at each checkpoint, and the final loss."""
    xs, ys, perms, x_eval, y_eval = data
    model, opt = build(arm, width, lr, seed, traced, rules)
    params = dict(model.named_parameters())
    w0 = {k: params[k].detach().clone() for k in MATRICES}
    base = [g["lr"] for g in opt.param_groups]
    warmup = max(1, steps // 20) if warmup is None else warmup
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
        if step + 1 in checkpoints:
            with torch.no_grad():       # the function is read in fp32 for every variant
                out[step + 1] = (model(x_eval), {k: params[k].detach() - w0[k] for k in MATRICES})
    with torch.no_grad():
        final = F.cross_entropy(model(x_eval), y_eval).item()
    return out, final


def rms(t: torch.Tensor) -> float:
    return t.pow(2).mean().sqrt().item()


def divergence(a, b, checkpoints):
    """Per checkpoint: D_f relative to RMS of a's logits, and D_W relative to a's update, per matrix."""
    rows = {}
    for t in checkpoints:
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


def experiment(widths, steps, seeds, arms, variants, checkpoints, warmup=None, lrs=None):
    """Every (arm, width, seed) reference, its rounding variants and the seed null; `lrs=None` tunes at n=64."""
    data = task(steps)
    torch.manual_seed(0)        # the frontend reads base init stds off the traced modules' random draws
    traced = trace(MLP, lambda m: (torch.randn(2, D_IN),), (BASE_WIDTH, 2 * BASE_WIDTH), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    assert not derivation.unresolved, derivation.unresolved
    rules = parameterize(derivation, ADAM)
    t_start = time.time()
    if lrs is None:
        lrs = {"engine": tune("engine", data, traced, rules, steps)}
        lrs["sp"] = lrs["sp_inv"] = tune("sp", data, traced, rules, steps)

    def train(arm, width, seed, variant):
        return run(arm, width, lrs[arm], seed, variant, data, traced, rules, steps, checkpoints, warmup)

    results = {"lrs": lrs, "steps": steps, "widths": widths, "seeds": seeds, "checkpoints": list(checkpoints),
               "rows": []}
    for arm in arms:
        for width in widths:
            t0 = time.time()
            refs = [train(arm, width, s, "ref") for s in range(seeds)]
            if width == widths[0]:
                again = train(arm, width, 0, "ref")
                if again is None or refs[0] is None:
                    print(f"{arm} n={width}: seed-0 reference diverged, repeat check skipped", flush=True)
                    results["rows"].append({"arm": arm, "width": width, "pair": "repeat", "seed": 0, "diverged": True})
                else:
                    identical = all(torch.equal(again[0][t][0], refs[0][0][t][0]) for t in again[0])
                    results["rows"].append({"arm": arm, "width": width, "pair": "repeat", "seed": 0,
                                            "bitwise": identical})
            for s in range(seeds):
                pairs = {"null": refs[(s + 1) % seeds]}
                pairs.update({v: train(arm, width, s, v) for v in variants})
                for pair, other in pairs.items():
                    row = {"arm": arm, "width": width, "pair": pair, "seed": s,
                           "loss": None if refs[s] is None else refs[s][1]}
                    if refs[s] is None or other is None:
                        row["diverged"] = True
                    else:
                        row["div"] = divergence(refs[s][0], other[0], checkpoints)
                    results["rows"].append(row)
            lost = sum(r["arm"] == arm and r["width"] == width and r.get("diverged", False) for r in results["rows"])
            print(f"{arm} n={width} done ({time.time() - t0:.0f}s), diverged rows {lost}", flush=True)
    results["seconds"] = time.time() - t_start
    return results


def lookup(results, arm, pair, seed, width):
    for r in results["rows"]:
        if (r["arm"], r["pair"], r["seed"], r["width"]) == (arm, pair, seed, width):
            return r
    return None


def value(row, step, key):
    if row is None or row.get("diverged"):
        return None
    return row["div"][str(step)][key]


def seed_slopes(results, arm, pair, key, step):
    """Per seed, slope of log D vs log n at `step` (None where fewer than three widths are finite)."""
    widths = results["widths"]
    return [slope(widths, [value(lookup(results, arm, pair, s, w), step, key) for w in widths])
            for s in range(results["seeds"])]


def ratio(results, arm, pair, seed, width, step):
    """Precision D_f over the seed null's D_f, or None if either run diverged."""
    p = value(lookup(results, arm, pair, seed, width), step, "f")
    n = value(lookup(results, arm, "null", seed, width), step, "f")
    return None if p is None or n is None else p / n


def t_star(results, arm, pair, seed, width, threshold=0.5):
    """First checkpoint at which the precision D_f reaches `threshold` x the null's, or None."""
    hit = [t for t in results["checkpoints"]
           if (r := ratio(results, arm, pair, seed, width, t)) is not None and r >= threshold]
    return hit[0] if hit else None


def summary(values):
    vs = [v for v in values if v is not None]
    return f"{np.mean(vs):+.3f} [{min(vs):+.3f}, {max(vs):+.3f}]" if vs else "n/a"


def band(name, claim, values, lo=-math.inf, hi=math.inf):
    """A verdict row: confirmed iff every seed's value lies in [lo, hi]; not evaluable if a seed has no value."""
    if any(v is None for v in values):
        verdict = "not evaluable"
    else:
        verdict = "confirmed" if all(lo <= v <= hi for v in values) else "refuted"
    return name, claim, f"[{lo:g}, {hi:g}]", summary(values), verdict


def monotone_t_star(name, results, arm, pair, sigma):
    """t*(n) (seed median per width) non-increasing in n if sigma < 1/2, non-decreasing if sigma > 1/2."""
    stars = [[t_star(results, arm, pair, s, w) for s in range(results["seeds"])] for w in results["widths"]]
    claim = f"{arm} {pair} t*(n) sign, sigma {summary(sigma)}"
    shown = "t* " + " ".join("/".join("-" if t is None else str(t) for t in ts) for ts in stars)
    if any(v is None for v in sigma) or any(t is None for ts in stars for t in ts):
        return name, claim, "sign", shown, "not evaluable"
    medians = [float(np.median(ts)) for ts in stars]
    if np.mean(sigma) < 0.5:
        ok = all(a >= b for a, b in zip(medians, medians[1:]))
    else:
        ok = all(a <= b for a, b in zip(medians, medians[1:]))
    return name, claim, "sign", shown, "confirmed" if ok else "refuted"


def worst_ratio(results, arm, step):
    """Per seed, the largest precision/null D_f ratio over widths and rounding pairs."""
    pairs = sorted({r["pair"] for r in results["rows"]} - {"null", "repeat"})
    return [max((r for w in results["widths"] for p in pairs
                 if (r := ratio(results, arm, p, s, w, step)) is not None), default=None)
            for s in range(results["seeds"])]


def registered(results):
    """The H1-H9 verdicts of `experiments/width_butterfly_preregistration.md`, at the final step."""
    final, widths, top = results["steps"], results["widths"], results["widths"][-1]
    h7 = band("H7", "sp bf16 D_f slope (or unstable at large n)", seed_slopes(results, "sp", "bf16", "f", final),
              lo=-0.25)
    if any(r.get("diverged") for r in results["rows"] if r["arm"] == "sp" and r["width"] >= widths[-2]):
        h7 = h7[:4] + ("confirmed (unstable)",)
    w_over_f = []
    for s in range(results["seeds"]):
        row = lookup(results, "engine", "bf16", s, top)
        w = value(row, final, "fc2.weight")
        w_over_f.append(None if w is None else w / value(row, final, "f"))
    sigma = [None if v is None else -v for v in seed_slopes(results, "engine", "bf16", "f", 1)]
    return [
        band("H1", "engine bf16 D_f slope", seed_slopes(results, "engine", "bf16", "f", final), -0.75, -0.15),
        band("H2", "engine reorder D_f slope", seed_slopes(results, "engine", "reorder", "f", final), -1.25, -0.25),
        band("H3", "engine max over n, pairs: precision/null D_f", worst_ratio(results, "engine", final), hi=1.2),
        band("H3", "sp_inv max over n, pairs: precision/null D_f", worst_ratio(results, "sp_inv", final), hi=1.2),
        band("H4", "engine null D_f slope", seed_slopes(results, "engine", "null", "f", final), -0.75, -0.25),
        band("H5", "sp null D_f slope", seed_slopes(results, "sp", "null", "f", final), -0.25, 0.25),
        band("H5", "sp_inv null D_f slope", seed_slopes(results, "sp_inv", "null", "f", final), -0.25, 0.25),
        band("H6", "sp_inv bf16 D_f slope", seed_slopes(results, "sp_inv", "bf16", "f", final), -0.75, -0.15),
        h7,
        band("H8a", "engine bf16 fc2 D_W slope", seed_slopes(results, "engine", "bf16", "fc2.weight", final),
             -0.25, 0.25),
        band("H8b", f"engine bf16 fc2 D_W / D_f at n={top}", w_over_f, lo=10),
        monotone_t_star("H9", results, "engine", "bf16", sigma),
    ]


def report(results, verdicts=registered, title="Preregistered verdicts (H1-H9; H8 = H8a and H8b)"):
    widths, seeds, checkpoints, final = results["widths"], results["seeds"], results["checkpoints"], results["steps"]
    arms = sorted({r["arm"] for r in results["rows"]}, key=["engine", "sp", "sp_inv"].index)
    pairs = [p for p in ("bf16", "reorder", "null") if any(r["pair"] == p for r in results["rows"])]
    for r in results["rows"]:
        if r["pair"] == "repeat":
            print(f"repeat {r['arm']} n={r['width']}: "
                  + ("diverged" if r.get("diverged") else f"bitwise identical = {r['bitwise']}"))
    for arm in arms:
        for pair in pairs:
            for key in ("f",) + MATRICES:
                print(f"\n{arm} {pair} {key}: mean over seeds; columns = steps {tuple(checkpoints)}")
                for width in widths:
                    cells = []
                    for t in checkpoints:
                        vs = [value(lookup(results, arm, pair, s, width), t, key) for s in range(seeds)]
                        vs = [v for v in vs if v is not None]
                        cells.append(f"{np.mean(vs):.2e}" if vs else "  diverged")
                    print(f"  n={width:<5} " + " ".join(cells))
                print(f"  slope vs n at step {final}: {summary(seed_slopes(results, arm, pair, key, final))}")
                if key == "f":
                    print(f"  slope vs n at step 1: {summary(seed_slopes(results, arm, pair, key, 1))}")
        for pair in (p for p in pairs if p != "null"):
            print(f"\n{arm} {pair}: precision D_f / null D_f at step {final}, and t* (first checkpoint >= 0.5 x null)")
            for width in widths:
                rs = [ratio(results, arm, pair, s, width, final) for s in range(seeds)]
                stars = [t_star(results, arm, pair, s, width) for s in range(seeds)]
                print(f"  n={width:<5} ratio {summary(rs)}  t* {stars}")
    print(f"\n{title}: per-seed mean [min, max]; confirmed needs every seed in band")
    for name, claim, rng, measured, verdict in verdicts(results):
        print(f"  {name:<4} {claim:<50} {rng:<14} {measured:<26} {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="64,128,256,512,1024,2048")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--arms", default="engine,sp,sp_inv")
    ap.add_argument("--out", default="results/width_butterfly.json")
    ap.add_argument("--report", help="print the tables and verdicts of a saved run instead of running")
    args = ap.parse_args()
    if args.report:
        report(json.loads(Path(args.report).read_text()))
        return
    torch.set_num_threads(2)
    results = experiment([int(w) for w in args.widths.split(",")], args.steps, args.seeds, args.arms.split(","),
                         ("bf16", "reorder"), [c for c in CHECKPOINTS if c <= args.steps])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    report(results)


if __name__ == "__main__":
    main()

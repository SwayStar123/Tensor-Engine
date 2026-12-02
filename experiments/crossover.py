"""Crossover width of HDiT's grown middle-stream start along width_outer (validation, CPU, public API via
`coord_check_axes`).

    D=<cifar-10-batches-py>
    python -m experiments.crossover predict --data $D --steps 10 --lr 0.00390625 --seeds 3 --out results/crossover_s10
    python -m experiments.crossover compare --data $D --records results/coord_wide --out results/crossover_s10
    python -m experiments.crossover terms --data $D --steps 10 --lr 0.00390625 --seeds 3 --ratios 1,2,4,8,16 \\
        --out results/crossover_s10

Along width_outer (ratio r = w_outer / 32) merge reads the outer stream x (Theta(1)) with fan-in 4 w_outer, init
~ 1/w_outer and Adam lr ~ 1/w_outer; split reads the middle stream z with fan-in w_mid (fixed): init and lr flat. On
the probe batch each output change splits exactly into terms (0: before, 1: after `steps` steps, D = 1 - 0):

    merge  Dh = F + C,        F = DW x1 (exponent 0: aligned update, LLN),  C = W0 Dx (-1/2: CLT gain of W0);
    split  Dy = Sc + Sa + Sb, Sc = S1 (Dz - C) (0),  Sa = DS z0 (-1/2: z0 = merge's init output),  Sb = S1 C (-1/2).

The engine reads the stream's trained scale as max(init I r^-1/2, change |F|): the change overtakes the init above

    r* = (I_1 / |F_1|)^2,      w* = 32 r*,      r*(lr, t) ~ r*(lr0, t0) (lr0 t0 / (lr t))^2 while |F| ~ lr t,

with I_1 = rms(W0 x0) and F_1 at ratio 1. The predicted change curve keeps each term's base vector and scales it by
r^exponent: rms^2(r) = sum_kl G_kl r^(p_k + p_l), G the terms' Gram (mean products) at ratio 1, per seed, then the
seed-mean RMS; the slope per doubling is log2 of consecutive ratios. Inputs are ratio-1 quantities only (base
constants); nothing is fitted across widths. The -1/2 terms die at r_merge = (|C_1| / |F_1|)^2 and
r_split = (|Sa_1 + Sb_1| / |Sc_1|)^2. Below r* the curve's premise (F, Sc flat) need not hold: the measured terms say
whether it does (`terms`).

The engine refuses its setup above ratio 1 along width_outer alone (`coord_check_axes.refusals`: merge.proj's init
envelope moves its branches apart, #448), so `terms` runs only at ratio 1 and `compare` finds no engine records past it;
`predict` reads ratio 1 only.

|F| grows sublinearly in lr t at ratio 1 (x4 steps: x1.7), so the run below was chosen from ratio-1 decompositions.

Prediction, written before the run (`coord_check_axes run --conditions width_outer --ratios 1,2,4,8,16 --steps 40
--lr 0.015625`, 3 seeds; `predict` at these settings): r* = 0.124 (w* = 4), r_merge = 0.056, r_split = 0.044, so the
whole range lies above every crossover. Slope per doubling over 1..16: merge.proj -0.01 -0.00 -0.00 +0.00 (fit -0.00),
split.proj -0.03 -0.02 -0.01 -0.01 (fit -0.01). Criterion: in `coord_check_axes analyze` merge.proj's and split.proj's
fitted seed-mean slopes are within 0.2 of 0 and each doubling within 0.2 of the curve; `terms` gives F within 0.2 of
flat per doubling. A failure refutes the reading that above w* the start's change is width-free.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

import experiments.coord_check_axes as c
from experiments.hdit_diffusion import eval_batch, hdit_engine, load_cifar

TERMS = {"merge": {"F": 0.0, "C": -0.5}, "split": {"Sc": 0.0, "Sa": -0.5, "Sb": -0.5}}
MODULES = {"merge": "merge.proj", "split": "split.proj"}


def rms(t):
    return t.double().pow(2).mean().sqrt().item()


def mean_product(a, b):
    return (a.double() * b.double()).mean().item()


def decompose(images, engine, ratio, seed, steps, lr, batch=c.BATCH):
    """{"init": {merge, split}, "terms": {layer: {term: tensor}}, "losses"} of one engine-arm run at ``ratio``."""
    model, optimizer, _ = c.build_arm(engine, "engine", c.axes_at(("width_outer",), ratio), seed, lr)
    probe, _ = eval_batch(images, "val", c.PROBE_BATCH, c.PROBE_SEED)
    inputs = {}
    layers = {name: getattr(model, name).proj for name in MODULES}
    handles = [layer.register_forward_pre_hook(lambda m, a, name=name: inputs.__setitem__(name, a[0].detach()))
               for name, layer in layers.items()]
    with torch.no_grad():
        model(*probe)
    before = {name: (inputs[name], layer.weight.detach().clone()) for name, layer in layers.items()}
    losses = c.train(images, model, optimizer, seed, steps, batch)
    with torch.no_grad():
        model(*probe)
    for handle in handles:
        handle.remove()
    (x0, w0), (z0, s0) = before["merge"], before["split"]
    x1, w1, z1, s1 = inputs["merge"], layers["merge"].weight.detach(), inputs["split"], layers["split"].weight.detach()
    cross = F.linear(x1 - x0, w0)
    terms = {"merge": {"F": F.linear(x1, w1 - w0), "C": cross},
             "split": {"Sc": F.linear(z1 - z0 - cross, s1), "Sa": F.linear(z0, s1 - s0), "Sb": F.linear(cross, s1)}}
    return {"init": {"merge": F.linear(x0, w0), "split": F.linear(z0, s0)}, "terms": terms, "losses": losses}


def base_constants(run):
    """The ratio-1 numbers the prediction reads: init RMS, each term's Gram, the crossovers r*, r_merge, r_split."""
    init, terms = {k: rms(v) for k, v in run["init"].items()}, run["terms"]
    gram = {layer: {f"{a}.{b}": mean_product(ts[a], ts[b]) for a in ts for b in ts} for layer, ts in terms.items()}
    slow = {layer: sum(t for name, t in ts.items() if TERMS[layer][name] < 0) for layer, ts in terms.items()}
    return {"init": init, "gram": gram, "total": {layer: rms(sum(ts.values())) for layer, ts in terms.items()},
            "r_star": (init["merge"] / rms(terms["merge"]["F"])) ** 2,
            "r_merge": (rms(slow["merge"]) / rms(terms["merge"]["F"])) ** 2,
            "r_split": (rms(slow["split"]) / rms(terms["split"]["Sc"])) ** 2,
            "losses": run["losses"]}


def predicted_rms(gram, layer, ratio):
    exponents = TERMS[layer]
    return float(np.sqrt(sum(value * ratio ** (exponents[a] + exponents[b])
                             for key, value in gram[layer].items() for a, b in [key.split(".")])))


def doubling_slopes(ratios, values):
    return [float(np.log2(values[i + 1] / values[i]) / np.log2(ratios[i + 1] / ratios[i]))
            for i in range(len(ratios) - 1)]


def prediction(constants, ratios):
    """{layer: (seed-mean predicted change per ratio, slope per doubling, fitted slope over ``ratios``)}."""
    out = {}
    for layer in TERMS:
        mean = np.mean([[predicted_rms(k["gram"], layer, r) for r in ratios] for k in constants], axis=0)
        out[layer] = (mean.tolist(), doubling_slopes(ratios, mean), c.slope(ratios, mean))
    return out


def base_text(constants, ratios, steps, lr):
    lines = [f"steps {steps}, lr {lr}, base width_outer {c.BASES['width_outer']}, {len(constants)} seeds"]
    for key in ("r_star", "r_merge", "r_split"):
        values = [k[key] for k in constants]
        lines.append(f"  {key}: {np.mean(values):.3g} (seeds {', '.join(f'{v:.3g}' for v in values)})"
                     + (f"; w* = {c.BASES['width_outer'] * np.mean(values):.0f}" if key == "r_star" else ""))
    for k in constants:
        merge = k["gram"]["merge"]
        lines.append(f"  init merge {k['init']['merge']:.4f} split {k['init']['split']:.4f}; |F| "
                     f"{np.sqrt(merge['F.F']):.4f} |C| {np.sqrt(merge['C.C']):.4f}; final loss {k['losses'][-1]:.4f}")
    for layer, (_, steps_, fit) in prediction(constants, ratios).items():
        lines.append(f"  predicted {MODULES[layer]} slope per doubling over {ratios}: "
                     f"{' '.join(f'{s:+.2f}' for s in steps_)}; fit {fit:+.2f}")
    return lines


def measured(records):
    """{layer: (slope per doubling, fitted slope)} of the engine arm's seed-mean change, as `coord_check_axes` fits."""
    engine = [r for r in records if r["arm"] == "engine"]
    table, varying = c.pooled(engine, "delta"), c.varying_copies(engine, "delta")
    return {layer: (list(fit.steps), fit.slope) for layer, fit in
            ((layer, c.fit_module(table[module], varying=module in varying)) for layer, module in MODULES.items())}


def run_base(images, engine, steps, lr, seeds):
    return [base_constants(decompose(images, engine, 1, seed, steps, lr)) for seed in range(seeds)]


def terms_text(images, engine, ratios, steps, lr, seeds):
    """The measured RMS of each term per ratio (seed-mean) and its slope per doubling: a check of the exponents."""
    rows = {}
    for ratio in ratios:
        runs = [decompose(images, engine, ratio, seed, steps, lr) for seed in range(seeds)]
        for layer, ts in TERMS.items():
            for name in ("init", *ts):
                values = [rms(run["init"][layer] if name == "init" else run["terms"][layer][name]) for run in runs]
                rows.setdefault(f"{layer} {name}", []).append(float(np.mean(values)))
    return [f"  {name}: " + " ".join(f"{v:.4f}" for v in values) + "  per doubling "
            + " ".join(f"{s:+.2f}" for s in doubling_slopes(ratios, values))
            + (f" (exponent {TERMS[name.split()[0]][name.split()[1]]:+.1f})" if not name.endswith("init") else "")
            for name, values in rows.items()]


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("predict", "compare", "terms"))
    parser.add_argument("--data", required=True)
    parser.add_argument("--records", help="compare: a coord_check_axes width_outer results dir")
    parser.add_argument("--steps", type=int, default=c.STEPS)
    parser.add_argument("--lr", type=float, default=c.LR)
    parser.add_argument("--seeds", type=int, help="predict, terms: seeds per cell (compare: the records' seeds)")
    parser.add_argument("--ratios", type=c.parse_ratios, default=(1, 2, 4, 8, 16))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command != "compare" and args.seeds is None:
        parser.error(f"{args.command} needs --seeds (the count coord_check_axes' `analyze` reports as powering every "
                     "module)")
    images, engine = load_cifar(args.data), hdit_engine()
    steps, lr, ratios, seeds = args.steps, args.lr, args.ratios, args.seeds
    if args.command == "compare":
        records = c.load_records(args.records)
        settings = records[0]["settings"]
        steps, lr, ratios = settings["steps"], settings["lr"], tuple(settings["ratios"])
        seeds = len({r["seed"] for r in records})
    if args.command == "terms":
        lines = [f"measured terms, steps {steps}, lr {lr}, ratios {ratios}, {seeds} seeds"]
        lines += terms_text(images, engine, ratios, steps, lr, seeds)
    else:
        constants = run_base(images, engine, steps, lr, seeds)
        lines = base_text(constants, ratios, steps, lr)
    if args.command == "compare":
        base = {r["seed"]: r["delta"] for r in records if r["arm"] == "engine" and r["ratio"] == 1}
        error = max(abs(k["total"][layer] / base[seed][MODULES[layer]] - 1)
                    for seed, k in enumerate(constants) for layer in MODULES)
        lines.append(f"  the decomposed base runs reproduce the records' ratio-1 change to {error:.1e} (relative)")
        for layer, (steps_, fit) in measured(records).items():
            lines.append(f"  measured {MODULES[layer]} slope per doubling: {' '.join(f'{s:+.2f}' for s in steps_)}; "
                         f"fit {fit:+.2f}")
    text = "\n".join(lines)
    print(text)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{args.command}.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()

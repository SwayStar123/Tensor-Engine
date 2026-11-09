"""Dropout's noise-to-signal exponents: engine derivation vs measurement (validation of `Derivation.noise_ratio`).

The engine predicts, from the dropout primitive's rules alone, how the relative size of a fresh-per-step mask's noise
scales with width and depth (`rules.noise_assumptions`). Here that is measured on the shipped path (derive_for ->
parameterize -> GraphModel -> param_groups -> EngineOptimizer) with `validate.measure_noise`: at init and after
training with the engine's Adam rules, 3 seeds per point, the log-log slope of noise / signal (and of noise and
signal separately) against width or depth, compared with the engine's exponent.

  E1  width: muP MLP (hidden 64..2048), per-coordinate and per-example masks; an SP-style init (every matrix at
      1/sqrt(fan_in): W_h1 and W_out pinned to n^-1/2) and the readout pinned alone (the engine then lowers W_h1's
      init, `derive_for(init=...)` adapts the rest).
  E2  depth: residual stack at alpha = 1/2 and 1 (L = 2..64), width 128, both mask kinds.

Engine exponents: at init the noise exponent minus the forward exponent; "trained" is `Derivation.noise_ratio`
(noise minus max(forward, change)): at init a tensor's size is its init scale, which is smaller than its trained scale
at the logits, so the two differ there. Task: labels / next tokens from a fixed random teacher (a 2-layer tanh
network; a random bigram chain). Null: p = 0 must measure noise 0.

    python -m experiments.dropout_noise [--quick] [--only e1|e2]
"""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import Mono
from tensor_engine.calculus import ADAM
from tensor_engine.parameterization import parameterize
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import _mean_loss, measure_noise_layers
from tensor_engine.model_zoo.models import dropout_mlp, dropout_stack

D_IN, D_OUT, VOCAB = 32, 10, 64
BASE_LR, BASE_EPS = 3e-3, 1e-8                     # eps negligible against the mean loss's gradient at any seq here
TEACHER_SEED = 1234
OUT = Path("results") / "dropout_noise"


# ----- the shipped path ---------------------------------------------------------------------------------------------
def derive(graph, init=None, independent=()):
    """(derivation, rules) through derive_for -> parameterize (ADAM, the engine's rules)."""
    d = derive_for(graph, ADAM, init_independent_of=independent, init=init)
    return d, parameterize(d, ADAM)


def build(graph, derived, base: dict, ratios: dict, base_depth: dict | None = None, seed: int = 0):
    """A `GraphModel` of ``derived`` (`derive`'s) at the sizes ``base`` x ``ratios``."""
    d, rules = derived
    torch.manual_seed(seed)
    return GraphModel(graph, d, rules, Shape(base, ratios, base_depth or {}))


def train(model, batches, steps: int, base_lr: float = BASE_LR):
    """``steps`` Adam steps (EngineOptimizer on param_groups) of the mean loss (`validate._mean_loss`, the engine's
    use-mean step) on ``batches(step) -> (inputs, targets)``; dropout on (the model's training mode)."""
    opt = EngineOptimizer(param_groups(model, base_lr, BASE_EPS, optimizer=ADAM, base_betas=(0.9, 0.99)))
    model.train()
    for step in range(steps):
        inputs, targets = batches(step)
        logits, _ = model(None, inputs=inputs)
        loss = _mean_loss(model.graph, logits, targets, targets.shape[0])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())


# ----- tasks ----------------------------------------------------------------------------------------------------------
def mlp_task(batch: int, seed: int):
    """Dense inputs, labels from a fixed random 2-layer tanh teacher; ``batches(step)`` is fresh data every step."""
    teacher = torch.Generator().manual_seed(TEACHER_SEED)
    A = torch.randn(D_IN, 64, generator=teacher) / math.sqrt(D_IN)
    B = torch.randn(64, D_OUT, generator=teacher) / 8
    gen = torch.Generator().manual_seed(1000 + seed)

    def draw(n):
        x = torch.randn(n, 1, D_IN, generator=gen)
        return {"x": x}, (torch.tanh(x @ A) @ B).argmax(-1)

    return (lambda step: draw(batch)), draw(512)[0]


def bigram_task(batch: int, seq: int, seed: int, probe: int = 256):
    """Token sequences from a fixed random bigram chain; the target is the next token."""
    teacher = torch.Generator().manual_seed(TEACHER_SEED)
    probs = torch.softmax(2.0 * torch.randn(VOCAB, VOCAB, generator=teacher), -1)
    gen = torch.Generator().manual_seed(1000 + seed)

    def draw(n):
        ids = [torch.randint(0, VOCAB, (n,), generator=gen)]
        for _ in range(seq):
            ids.append(torch.multinomial(probs[ids[-1]], 1, generator=gen)[:, 0])
        ids = torch.stack(ids, 1)
        return {"tokens": F.one_hot(ids[:, :-1], VOCAB).float()}, ids[:, 1:]

    return (lambda step: draw(batch)), draw(probe)[0]


# ----- measurement ----------------------------------------------------------------------------------------------------
def measure(model, inputs, names, pairs: int):
    """{name: (noise, signal, last-layer noise, last-layer signal)}: layers combined as RMS."""
    out = {}
    for n, per_layer in measure_noise_layers(model, inputs, names, pairs).items():
        rms = [math.sqrt(np.mean([v[i] ** 2 for v in per_layer])) for i in (0, 1)]
        out[n] = (rms[0], rms[1], per_layer[-1][0], per_layer[-1][1])
    return out


def slope(xs, ys) -> float:
    if not all(y > 0 for y in ys):
        return float("nan")
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def tail(xs, ys, k: int = 3) -> float:
    """The slope over the ``k`` largest sizes (the asymptote's side of a finite-size crossover)."""
    return slope(xs[-k:], ys[-k:])


def spread(values):
    v = [x for x in values if x == x]
    return (float(np.mean(v)), float(min(v)), float(max(v))) if v else (float("nan"),) * 3


def fmt(s):
    return f"{s[0]:+.2f} [{s[1]:+.2f},{s[2]:+.2f}]"


def engine_ratios(d, names, axis: str) -> dict:
    """The engine's noise-to-signal exponents along ``axis`` (`Derivation.noise_ratio`: noise minus the trained scale,
    the larger of the init scale and the change). At init that is the measured ratio only where the trained scale is the
    init scale; elsewhere (the logits) None: the engine makes no init claim."""
    ratio = {n: float(d.noise_ratio()[n].get(axis)) for n in names}
    return {"init": {n: ratio[n] if d.trained(n) == d.forward[n] else None for n in names}, "trained": ratio}


def show(x) -> str:
    return "n/a" if x is None else f"{x:+.2f}"


# ----- E1: width ------------------------------------------------------------------------------------------------------
def e1(widths, seeds, steps, pairs, p=0.2, lr=BASE_LR):
    names = ["drop0", "W_h1", "h1", "drop1", "W_out"]
    results = {}
    half = Mono.of(width=Fraction(-1, 2))
    for variant, per, init in (("mup", "coordinate", None), ("mup", "example", None),
                               ("sp init", "coordinate", {"W_out": half, "W_h1": half}),
                               ("sp init", "example", {"W_out": half, "W_h1": half}),
                               ("readout pin only", "coordinate", {"W_out": half}),
                               ("null p=0", "coordinate", None)):
        graph = dropout_mlp(p=0.0 if variant == "null p=0" else p, per=per)
        derived = derive(graph, init=init)
        d = derived[0]
        assert d.issues == [], d.issues
        engine = engine_ratios(d, names, "width")
        data = {n: {"init": {"noise": [], "signal": []}, "trained": {"noise": [], "signal": []}} for n in names}
        loss = []
        for seed in range(seeds):
            per_w = {"init": [], "trained": []}
            for width in widths:
                model = build(graph, derived, {"in": D_IN, "hidden": widths[0], "out": D_OUT},
                              {"width": width / widths[0]}, seed=seed)
                batches, probe = mlp_task(64, seed)
                per_w["init"].append(measure(model, probe, names, pairs))
                loss.append(train(model, batches, steps, lr))
                per_w["trained"].append(measure(model, probe, names, pairs))
            for n in names:
                for phase in per_w:
                    data[n][phase]["noise"].append([m[n][0] for m in per_w[phase]])
                    data[n][phase]["signal"].append([m[n][1] for m in per_w[phase]])
        results[(variant, per)] = {"engine": engine, "data": data, "loss": float(np.mean(loss))}
    return names, results


def report_e1(widths, names, results):
    print("\nE1 width (slope of log quantity vs log width over", widths, "; mean [min,max] over seeds)")
    for (variant, per), r in results.items():
        print(f"\n{variant}, per={per}   (mean final train loss {r['loss']:.2f})")
        print(f"{'tensor':8s} {'phase':8s} {'engine':>7s} {'ratio slope':>20s} {'tail':>7s} {'noise slope':>20s} {'signal slope':>20s}")
        for n in names:
            for phase in ("init", "trained"):
                noise, signal = r["data"][n][phase]["noise"], r["data"][n][phase]["signal"]
                if all(max(v) == 0 for v in noise):
                    print(f"{n:8s} {phase:8s} {'-':>7s} noise exactly 0 at every width and seed (null)")
                    continue
                ratio = spread([slope(widths, np.array(a) / np.array(b)) for a, b in zip(noise, signal)])
                last = spread([tail(widths, np.array(a) / np.array(b)) for a, b in zip(noise, signal)])[0]
                ns = spread([slope(widths, a) for a in noise])
                ss = spread([slope(widths, b) for b in signal])
                print(f"{n:8s} {phase:8s} {show(r['engine'][phase][n]):>7s} {fmt(ratio):>20s} {last:+7.2f} {fmt(ns):>20s} {fmt(ss):>20s}")


# ----- E2: depth ------------------------------------------------------------------------------------------------------
def e2(depths, seeds, steps, pairs, width=128, p=0.2, lr=BASE_LR):
    names = ["res", "ln_f", "u", "W_down", "drop", "unembed"]
    base = {"vocab": VOCAB, "d": width, "ff": 4 * width}
    results = {}
    for alpha in (Fraction(1, 2), Fraction(1)):
        for per in ("coordinate", "example"):
            graph = dropout_stack(alpha, p=p, per=per)
            derived = derive(graph, independent=("depth",))
            d = derived[0]
            assert d.issues == [], d.issues
            engine = engine_ratios(d, names, "depth")
            data = {n: {ph: {"noise": [], "signal": [], "last_noise": [], "last_signal": []}
                        for ph in ("init", "trained")} for n in names}
            for seed in range(seeds):
                per_l = {"init": [], "trained": []}
                for L in depths:
                    model = build(graph, derived, base, {"depth": L / depths[0], "width": 1.0}, {"stream": depths[0]},
                                  seed=seed)
                    batches, probe = bigram_task(32, 16, seed)
                    per_l["init"].append(measure(model, probe, names, pairs))
                    train(model, batches, steps, lr)
                    per_l["trained"].append(measure(model, probe, names, pairs))
                for n in names:
                    for phase in per_l:
                        for i, key in enumerate(("noise", "signal", "last_noise", "last_signal")):
                            data[n][phase][key].append([m[n][i] for m in per_l[phase]])
            results[(str(alpha), per)] = {"engine": engine, "data": data}
    return names, results


def report_e2(depths, names, results):
    print("\nE2 depth (slope vs L over", depths, "; mean [min,max] over seeds; 'res' last = final stream)")
    for (alpha, per), r in results.items():
        print(f"\nalpha={alpha}, per={per}")
        print(f"{'tensor':8s} {'phase':8s} {'engine':>7s} {'ratio (layer RMS)':>20s} {'tail':>7s} {'ratio (last layer)':>20s}"
              f" {'noise slope':>20s} {'signal slope':>20s}")
        for n in names:
            for phase in ("init", "trained"):
                v = r["data"][n][phase]
                fit = lambda a, b: spread([slope(depths, np.array(x) / np.array(y)) for x, y in zip(a, b)])
                last = spread([tail(depths, np.array(x) / np.array(y)) for x, y in zip(v['noise'], v['signal'])])[0]
                print(f"{n:8s} {phase:8s} {show(r['engine'][phase][n]):>7s} {fmt(fit(v['noise'], v['signal'])):>20s} {last:+7.2f} "
                      f"{fmt(fit(v['last_noise'], v['last_signal'])):>20s} "
                      f"{fmt(spread([slope(depths, a) for a in v['noise']])):>20s} "
                      f"{fmt(spread([slope(depths, b) for b in v['signal']])):>20s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller sizes, for a smoke run")
    ap.add_argument("--only", choices=["e1", "e2"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--max-width", type=int, default=2048)
    ap.add_argument("--max-depth", type=int, default=64)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--lr", type=float, default=BASE_LR)
    ap.add_argument("--tag", default="", help="suffix of the result files")
    ap.add_argument("--report-only", action="store_true", help="print the tables of saved results (--tag) and stop")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    widths = [w for w in (64, 128, 256, 512, 1024, 2048) if w <= (256 if args.quick else args.max_width)]
    depths = [L for L in (2, 4, 8, 16, 32, 64) if L <= (8 if args.quick else args.max_depth)]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        for name, report, sizes in (("e1", report_e1, widths), ("e2", report_e2, depths)):
            if args.only in (None, name) and (OUT / f"{name}{args.tag}.json").exists():
                saved = json.loads((OUT / f"{name}{args.tag}.json").read_text())
                res = {tuple(k.split("|")): v for k, v in saved.items()}
                report(sizes, list(next(iter(res.values()))["data"]), res)
        return
    if args.only in (None, "e1"):
        names, res = e1(widths, args.seeds, args.steps, args.pairs, lr=args.lr)
        report_e1(widths, names, res)
        (OUT / f"e1{args.tag}.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in res.items()}, default=float))
    if args.only in (None, "e2"):
        names, res = e2(depths, args.seeds, args.steps, args.pairs, lr=args.lr)
        report_e2(depths, names, res)
        (OUT / f"e2{args.tag}.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in res.items()}, default=float))


if __name__ == "__main__":
    main()

"""Per-group lr constants from the limit (T11): the engine's first-step prediction against measurement, and against the
optimum at longer horizons. CPU, the shipped path (`GraphModel`, `EngineOptimizer`), float64 for the first step.

    python -m experiments.step_group_constants first  --optimizer adam   --widths 64,128,256 --seeds 3
    python -m experiments.step_group_constants first  --optimizer hyperp --widths 64,128,256 --seeds 3
    python -m experiments.step_group_constants horizon --optimizer adam  --width 64 --horizons 1,4,16,64,256

``first``: per parameter class (hidden / lookup / readout / vector, from `param_geometry` predicates, not names) the
predicted and measured function-space step of a first optimizer step of that class alone: the part along -dL/df ("aligned",
the gain / |dL/df|) and the RMS of the whole change, per unit base lr. The multiplier that equalises two classes' steps is
the ratio of these.

``horizon``: the same classes' lr multipliers tuned by a sweep (as `group_lr.py`: one class's lr x 2^k around the best
global lr) after t steps of training on bytes of this repository's text. At t = 1 the optimum is the greedy step of the
quadratic model; the drift to larger t shows how much of a measured constant is long-horizon.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, MUON, SGD, derive_for, parameterize
from tensor_engine.geometry import HYPERP
from tensor_engine.param_geometry import both_fans_grow, fixed_fan_in, fixed_fan_out, is_vector, param_geometry
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.torch_ops import ENCODINGS
from tensor_engine.tp.finite import finite_trace
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.models import gpt

OPTIMIZERS = {"adam": ADAM, "sgd": SGD, "muon": MUON, "hyperp": HYPERP}
CLASSES = (("vector", is_vector), ("lookup", fixed_fan_in), ("readout", fixed_fan_out), ("hidden", both_fans_grow))
RESULTS = Path("results/t11")


def classify(graph) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name, geometry in param_geometry(graph).items():
        for cls, predicate in CLASSES:
            if predicate(geometry):
                groups.setdefault(cls, []).append(name)
                break
    return groups


def base_shape(vocab: int, ctx: int, d_model: int, head_dim: int = 16) -> dict:
    return {"vocab": vocab, "ctx": ctx, "d_model": d_model, "heads": d_model // head_dim, "head_dim": head_dim,
            "d_ff": 4 * d_model}


def zipf(vocab: int, exponent: float = 1.0) -> list[float]:
    p = 1.0 / np.arange(1, vocab + 1) ** exponent
    return (p / p.sum()).tolist()


def first_step_table(optimizer, widths, seeds, vocab, seq, batch, base_width, probs):
    """Per width and class: predicted and measured aligned / rms steps (mean and sd over seeds)."""
    graph = gpt(2)
    base = base_shape(vocab, seq, base_width)
    groups = classify(graph)
    out = {}
    for width in widths:
        ratios = {"width": width / base_width}
        derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
        model = GraphModel(graph, derivation, parameterize(derivation, optimizer), Shape(base, _ratios_of(ratios), {}))
        predicted = step_constants(model, optimizer, batch=batch, seq_len=seq, token_probs=probs)
        measured = [measure_first_step(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=s, token_probs=probs,
                                       groups=groups) for s in range(seeds)]
        row = {}
        for cls, names in groups.items():
            f = predicted.function_space(set(names))
            aligned = [m.aligned[cls] for m in measured]
            rms = [m.rms[cls] for m in measured]
            row[cls] = dict(pred_aligned=f["aligned"], pred_rms=f["rms"], pred_gain=f["gain"],
                            aligned=float(np.mean(aligned)), aligned_sd=float(np.std(aligned)),
                            rms=float(np.mean(rms)), rms_sd=float(np.std(rms)))
        out[width] = row
        print(f"width {width}", flush=True)
        for cls, r in row.items():
            print(f"  {cls:8s} aligned pred {r['pred_aligned']:10.4g} meas {r['aligned']:10.4g} (sd {r['aligned_sd']:.2g})"
                  f"   rms pred {r['pred_rms']:9.4g} meas {r['rms']:9.4g} (sd {r['rms_sd']:.2g})", flush=True)
    return out


def tp_limit_table(optimizer, ratios, draws, batch=4, base=None, act="tanh", lr=1e-4):
    """The total first-order gain of an MLP's first step: the engine's prediction at each width ratio, the measurement at
    that width, and the Tensor Programs limit (`tp.LimitModel`, width -> infinity: the loss gradient is then exactly
    softmax(0) - onehot and the logits' change is the limit's order-1 term). The gain is -<dL/df, df> / lr summed over
    the batch of single-position inputs; every number averages ``draws`` random (inputs, targets)."""
    from tensor_engine.tp.program import LimitModel
    from tests.models import mlp
    graph = mlp(depth=2, act=act)
    base = base or {"in": 8, "hidden": 16, "out": 8}
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(derivation, optimizer)
    classes = base["out"]
    key = (graph.loss_inputs[0].name, 0)                         # the logits
    data = []
    for seed in range(draws):
        g = torch.Generator().manual_seed(seed)
        data.append((torch.randint(0, base["in"], (batch, 1), generator=g), torch.randint(0, classes, (batch, 1), generator=g)))

    def gain_of(logits_before, logits_after, loss_gradient):
        return float(-(loss_gradient * (logits_after - logits_before)).sum()) / lr

    limit = []
    for seed, (tokens, targets) in enumerate(data):
        trace = LimitModel(graph, derivation, rules, optimizer, base, base_lr=lr, virtual=256, sample=1024,
                           seed=seed).train(tokens, targets, 1)
        change = (trace.values[1][key] - trace.values[0][key]).coef(0)
        # width -> infinity: the logits vanish at init, so dL/df = (1/V - onehot) / batch exactly
        dl = (torch.full(change.shape, 1.0 / classes, dtype=change.dtype)
              - torch.nn.functional.one_hot(targets, classes).to(change.dtype)) / batch
        limit.append(gain_of(torch.zeros_like(change), change, dl))
    out = {"limit": float(np.mean(limit)), "limit_sd": float(np.std(limit) / math.sqrt(draws)), "widths": {}}
    for ratio in ratios:
        model = GraphModel(graph, derivation, rules, Shape(base, _ratios_of({"width": ratio}), {}))
        predicted = step_constants(model, optimizer, batch=batch, seq_len=1).gain()
        measured, paired = [], []
        for seed, (tokens, targets) in enumerate(data):
            run = finite_trace(graph, derivation, rules, optimizer, base, {"width": ratio}, tokens, targets, 1,
                               base_lr=lr, seed=seed)
            paired.append(gain_of(run["values"][0][key].double(), run["values"][1][key].double(),
                                  run["grads"][0][key].double()))
            measured.append(sum(measure_first_step(graph, optimizer, base, {"width": ratio}, batch=batch, seq=1,
                                                   seed=seed).gain.values()))
        out["widths"][ratio] = dict(predicted=predicted, measured=float(np.mean(measured)),
                                    paired_finite=float(np.mean(paired)),
                                    paired_finite_sd=float(np.std(np.array(paired) - np.array(limit)) / math.sqrt(draws)))
        print(f"{optimizer.name} width x{ratio}: engine {predicted:.4g}  finite (paired draws) {np.mean(paired):.4g}  "
              f"finite (measure_first_step) {np.mean(measured):.4g}  TP limit {out['limit']:.4g} +- {out['limit_sd']:.2g}  "
              f"finite - limit {np.mean(paired) - out['limit']:+.3g} +- {out['widths'][ratio]['paired_finite_sd']:.2g}", flush=True)
    return out


def corpus_bytes() -> torch.Tensor:
    """Bytes of the repository's own text (docs and sources): a natural-language-like byte stream, nothing downloaded."""
    root = Path(__file__).resolve().parent.parent
    files = sorted((root / "docs").rglob("*.md")) + sorted((root / "tensor_engine").rglob("*.py"))
    data = b"".join(f.read_bytes() for f in files)
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).long()


class Trainer:
    """Trains the engine-native GPT on the byte corpus with the shipped optimizer; per-class lr multipliers."""

    def __init__(self, optimizer, width, base_width, seq, batch, data, groups):
        self.graph, self.optimizer, self.seq, self.batch, self.data, self.groups = gpt(2), optimizer, seq, batch, data, groups
        self.base = base_shape(256, seq, base_width)
        self.shape = Shape(self.base, _ratios_of({"width": width / base_width}), {})
        self.derivation = derive_for(self.graph, optimizer, init_independent_of=("depth",))
        self.rules = parameterize(self.derivation, optimizer)
        self.size = {t.name: self.shape.size(self.graph, t.dims[0].name)
                     for t in self.graph.tensors.values() if t.producer is None}
        self.encoding = {t.name: ENCODINGS[t.encoding] for t in self.graph.tensors.values() if t.producer is None}

    def inputs(self, ids):
        out = {}
        for name, enc in self.encoding.items():
            out[name] = enc.build(ids if enc.from_ids else torch.zeros_like(ids), self.size[name])
        return out

    def batch_of(self, rng, n):
        starts = rng.integers(0, len(self.data) - self.seq - 1, n)
        ids = torch.stack([self.data[s:s + self.seq] for s in starts])
        targets = torch.stack([self.data[s + 1:s + self.seq + 1] for s in starts])
        return ids, targets

    def run(self, lr, multipliers, steps, seed):
        torch.manual_seed(seed)
        model = GraphModel(self.graph, self.derivation, self.rules, self.shape)
        pgroups = param_groups(model, lr, None, optimizer=self.optimizer)
        for g in pgroups:
            for cls, names in self.groups.items():
                if g["name"].rsplit("__", 1)[0] in names:
                    g["lr"] *= multipliers.get(cls, 1.0)
        opt = EngineOptimizer(pgroups)
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            ids, targets = self.batch_of(rng, self.batch)
            (logits,), _ = model(None, inputs=self.inputs(ids))
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            if not torch.isfinite(loss):
                return float("nan")
            opt.zero_grad()
            loss.backward()
            opt.step()
        eval_rng = np.random.default_rng(12345)
        with torch.no_grad():
            losses = []
            for _ in range(4):
                ids, targets = self.batch_of(eval_rng, self.batch)
                (logits,), _ = model(None, inputs=self.inputs(ids))
                losses.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())
        return float(np.mean(losses))


def parabola_optimum(ks, losses):
    """The minimiser of the parabola through the best grid point and its neighbours; None at the grid's edge."""
    i = int(np.nanargmin(losses))
    if i in (0, len(ks) - 1):
        return None
    a, b, c = losses[i - 1], losses[i], losses[i + 1]
    denominator = a - 2 * b + c
    return ks[i] if denominator <= 0 else ks[i] + 0.5 * (ks[1] - ks[0]) * (a - c) / denominator


def horizon_table(optimizer, width, base_width, seq, batch, horizons, seeds, log2_lrs, log2_mults):
    data = corpus_bytes()
    groups = classify(gpt(2))
    trainer = Trainer(optimizer, width, base_width, seq, batch, data, groups)
    out = {}
    for steps in horizons:
        by_lr = np.array([[trainer.run(2.0 ** k, {}, steps, s) for s in range(seeds)] for k in log2_lrs])
        best = float(np.nanargmin(np.nanmedian(by_lr, axis=1)))
        lr = 2.0 ** log2_lrs[int(best)]
        row = {"best_log2_lr": log2_lrs[int(best)], "loss_x1": float(np.nanmedian(by_lr[int(best)]))}
        for cls in groups:
            losses = np.array([[trainer.run(lr, {cls: 2.0 ** k}, steps, s) for s in range(seeds)] for k in log2_mults])
            fits = [parabola_optimum(log2_mults, losses[:, s]) for s in range(seeds)]
            row[cls] = dict(median_fit=None if any(f is None for f in fits) else float(np.median(fits)),
                            fits=fits, loss_by_mult=np.nanmedian(losses, axis=1).tolist())
        out[steps] = row
        print(f"horizon {steps}: best global lr 2^{row['best_log2_lr']:g}, loss {row['loss_x1']:.4f}", flush=True)
        for cls in groups:
            fit = row[cls]["median_fit"]
            print(f"  {cls:8s} best multiplier " + ("edge" if fit is None else f"2^{fit:+.2f}") + "  fits " +
                  " ".join("edge" if f is None else f"{f:+.2f}" for f in row[cls]["fits"]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["first", "horizon", "tp"])
    ap.add_argument("--optimizer", default="adam", choices=sorted(OPTIMIZERS))
    ap.add_argument("--widths", default="64,128,256")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--base-width", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--seq", type=int, default=127)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tokens", choices=["uniform", "zipf"], default="uniform")
    ap.add_argument("--horizons", default="1,4,16,64,256")
    ap.add_argument("--log2-lrs", default="-11,-10,-9,-8,-7,-6,-5,-4,-3")
    ap.add_argument("--log2-mults", default="-4,-3,-2,-1,0,1,2,3,4,5")
    ap.add_argument("--ratios", default="1,4,16,64")
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    optimizer = OPTIMIZERS[args.optimizer]
    if args.mode == "first":
        probs = zipf(args.vocab) if args.tokens == "zipf" else None
        result = first_step_table(optimizer, [int(w) for w in args.widths.split(",")], args.seeds, args.vocab, args.seq,
                                  args.batch, args.base_width, probs)
    elif args.mode == "tp":
        result = tp_limit_table(optimizer, [float(w) for w in args.ratios.split(",")], args.draws)
    else:
        result = horizon_table(optimizer, args.width, args.base_width, args.seq, args.batch,
                               [int(h) for h in args.horizons.split(",")], args.seeds,
                               [float(k) for k in args.log2_lrs.split(",")], [float(k) for k in args.log2_mults.split(",")])
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

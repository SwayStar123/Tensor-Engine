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


def greedy_table(optimizer, widths, seeds, vocab, seq, batch, base_width, probs):
    """The one-step optimum of each class alone, measured on the batch the gradient came from (float64): the lr minimising the
    loss after one step of that class alone, against the engine's quadratic-model prediction (`function_space`'s ``greedy``).
    Lr grid: 2^-14 .. 2^4 in steps of 1/4 octave, minimum refined by a parabola in log lr through the best point and its
    neighbours."""
    graph = gpt(2)
    base = base_shape(vocab, seq, base_width)
    groups = classify(graph)
    grid = [2.0 ** (k / 4) for k in range(-56, 17)]
    out = {}
    for width in widths:
        ratios = {"width": width / base_width}
        derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
        rules = parameterize(derivation, optimizer)
        shape = Shape(base, _ratios_of(ratios), {})
        predicted = step_constants(GraphModel(graph, derivation, rules, shape), optimizer, batch=batch, seq_len=seq,
                                   token_probs=probs)
        measured = {cls: [] for cls in groups}
        sizes = {t.name: shape.size(graph, t.dims[0].name) for t in graph.tensors.values() if t.producer is None}
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, derivation, rules, shape).double()
            inputs = {}
            ids = (torch.randint(0, vocab, (batch, seq)) if probs is None
                   else torch.multinomial(torch.as_tensor(probs), batch * seq, True).view(batch, seq))
            for t in graph.tensors.values():
                if t.producer is None:
                    enc = ENCODINGS[t.encoding]
                    inputs[t.name] = enc.build(ids if enc.from_ids else torch.zeros_like(ids), sizes[t.name]).double()
            targets = torch.randint(0, vocab, (batch, seq))

            def loss_of():
                (logits,), _ = model(None, inputs=inputs)
                return F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1), reduction="sum") / batch
            loss_of().backward()
            keys = {k: p for k, p in model.params.items() if p.grad is not None}
            saved = {k: p.detach().clone() for k, p in keys.items()}
            grads = {k: p.grad.detach().clone() for k, p in keys.items()}
            for cls, names in groups.items():
                losses = []
                for lr in grid:
                    for k, p in keys.items():
                        p.grad = grads[k].clone()
                    pgroups = param_groups(model, lr, None, optimizer=optimizer)
                    for g in pgroups:
                        if g["name"].rsplit("__", 1)[0] not in set(names):
                            g["lr"] = 0.0
                    EngineOptimizer(pgroups).step()
                    with torch.no_grad():
                        losses.append(float(loss_of()))
                    with torch.no_grad():
                        for k, p in keys.items():
                            p.copy_(saved[k])
                i = int(np.argmin(losses))
                x = math.log2(grid[i])
                if 0 < i < len(grid) - 1:
                    a, b, c = losses[i - 1], losses[i], losses[i + 1]
                    denominator = a - 2 * b + c
                    if denominator > 0:
                        x += 0.25 * 0.5 * (a - c) / denominator
                measured[cls].append(x if 0 < i < len(grid) - 1 else float("nan"))
        row = {}
        for cls, names in groups.items():
            f = predicted.function_space(set(names))
            row[cls] = dict(pred_log2=math.log2(f["greedy"]), meas_log2=float(np.nanmean(measured[cls])),
                            meas_sd=float(np.nanstd(measured[cls])), meas_seeds=measured[cls])
        out[width] = row
        print(f"width {width}", flush=True)
        for cls, r in row.items():
            print(f"  {cls:8s} best one-step lr  predicted 2^{r['pred_log2']:+.2f}   measured 2^{r['meas_log2']:+.2f} "
                  f"(sd {r['meas_sd']:.2f}) ", flush=True)
    return out


def coherence_table(optimizer, widths, seeds, vocab, seq, batch, base_width):
    """Where the RMS function-space step of a class exceeds the independent-uses prediction: the measured change of the
    logits df (per unit lr, one class stepped alone, float64) split into the part along -dL/df (``aligned``), the part
    shared by all uses (its mean over uses, ``shared``), and the pairwise correlation of the remaining parts of two uses
    in the same sequence (``within``) and in different sequences (``across``). The engine's prediction assumes the uses'
    changes are uncorrelated apart from the aligned part."""
    graph = gpt(2)
    base = base_shape(vocab, seq, base_width)
    groups = classify(graph)
    out = {}
    for width in widths:
        ratios = {"width": width / base_width}
        derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
        rules = parameterize(derivation, optimizer)
        shape = Shape(base, _ratios_of(ratios), {})
        predicted = step_constants(GraphModel(graph, derivation, rules, shape), optimizer, batch=batch, seq_len=seq)
        sizes = {t.name: shape.size(graph, t.dims[0].name) for t in graph.tensors.values() if t.producer is None}
        rows = {cls: [] for cls in groups}
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, derivation, rules, shape).double()
            ids = torch.randint(0, vocab, (batch, seq))
            inputs = {}
            for t in graph.tensors.values():
                if t.producer is None:
                    enc = ENCODINGS[t.encoding]
                    inputs[t.name] = enc.build(ids if enc.from_ids else torch.zeros_like(ids), sizes[t.name]).double()
            targets = torch.randint(0, vocab, (batch, seq))
            (logits,), rec = model(None, inputs=inputs, record=True, retain_grad=True)
            (graph_out,) = graph.loss_inputs
            F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1), reduction="sum").div(batch).backward()
            dl = rec[graph_out.name][0].grad.detach()
            keys = {k: p for k, p in model.params.items() if p.grad is not None}
            saved = {k: p.detach().clone() for k, p in keys.items()}
            before = logits.detach().clone()
            eta = 1e-6
            for cls, names in groups.items():
                pgroups = param_groups(model, eta, None, optimizer=optimizer)
                for g in pgroups:
                    if g["name"].rsplit("__", 1)[0] not in set(names):
                        g["lr"] = 0.0
                EngineOptimizer(pgroups).step()
                with torch.no_grad():
                    (after,), _ = model(None, inputs=inputs)
                    for k, p in keys.items():
                        p.copy_(saved[k])
                    for k, p in keys.items():
                        p.grad = None if p.grad is None else p.grad
                df = (after - before) / eta
                total = float(df.pow(2).mean())
                aligned = float(-(df * dl).sum()) / float(dl.norm())
                aligned_ms = aligned ** 2 / df.numel()
                rest = df + dl * (aligned / float(dl.norm()))              # df minus its component along -dl
                shared = rest.mean(dim=(0, 1))
                shared_ms = float(shared.pow(2).mean())
                flat = rest.reshape(batch, seq, vocab)
                within_pairs = across_pairs = 0.0
                if seq > 1:
                    sum_seq = flat.sum(1)
                    within = float((sum_seq.pow(2).sum() - flat.pow(2).sum())) / (seq - 1) / (batch * seq * vocab)
                    total_sum = flat.sum((0, 1))
                    across = float(total_sum.pow(2).sum() - sum_seq.pow(2).sum()) / ((batch - 1) * seq) / (batch * seq * vocab) if batch > 1 else 0.0
                    within_pairs, across_pairs = within, across
                rest_ms = float(rest.pow(2).mean())
                rows[cls].append((total, aligned_ms, rest_ms, shared_ms, within_pairs / rest_ms, across_pairs / rest_ms))
        row = {}
        for cls, names in groups.items():
            arr = np.array(rows[cls]).mean(0)
            f = predicted.function_space(set(names))
            row[cls] = dict(rms_sq=arr[0], aligned_sq=arr[1], rest_sq=arr[2], shared_sq=arr[3], within_corr=arr[4],
                            across_corr=arr[5], pred_rms_sq=f["rms"] ** 2,
                            pred_rest_sq=f["rms"] ** 2 - f["aligned"] ** 2 / (batch * seq * vocab))
        out[width] = row
        print(f"width {width}: mean squares of df per unit lr (per use and logit)", flush=True)
        for cls, r in row.items():
            print(f"  {cls:8s} total {r['rms_sq']:9.4g} (pred {r['pred_rms_sq']:9.4g})  aligned {r['aligned_sq']:9.4g}  "
                  f"rest {r['rest_sq']:9.4g} (pred {r['pred_rest_sq']:9.4g})  shared-by-all-uses {r['shared_sq']:9.4g}  "
                  f"corr within {r['within_corr']:+.3f} across {r['across_corr']:+.3f}", flush=True)
    return out


def fresh_gain_table(optimizer, widths, seeds, seq, batch, base_width, fresh=4):
    """The first-order gain of a class's first step on its own batch (what `step_constants` predicts: it includes the batch's
    noise) against the gain on fresh batches from the same data, <E G_fresh, -dW> / eta, which is the gain that learning sees.
    Data: bytes of this repository's text. For targets independent of the inputs (the synthetic protocol of ``first``) the
    population gradient is zero and the fresh gain vanishes: the ratio fresh / same is the class's signal-to-noise ratio."""
    graph = gpt(2)
    base = base_shape(256, seq, base_width)
    groups = classify(graph)
    data = corpus_bytes()
    rng = np.random.default_rng(0)
    out = {}
    for width in widths:
        ratios = {"width": width / base_width}
        derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
        rules = parameterize(derivation, optimizer)
        shape = Shape(base, _ratios_of(ratios), {})
        sizes = {t.name: shape.size(graph, t.dims[0].name) for t in graph.tensors.values() if t.producer is None}
        rows = {cls: [] for cls in groups}
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, derivation, rules, shape).double()

            def batch_of():
                starts = rng.integers(0, len(data) - seq - 1, batch)
                ids = torch.stack([data[s:s + seq] for s in starts])
                targets = torch.stack([data[s + 1:s + seq + 1] for s in starts])
                inputs = {}
                for t in graph.tensors.values():
                    if t.producer is None:
                        enc = ENCODINGS[t.encoding]
                        inputs[t.name] = enc.build(ids if enc.from_ids else torch.zeros_like(ids), sizes[t.name]).double()
                return inputs, targets

            def gradient(inputs, targets):
                model.zero_grad()
                (logits,), _ = model(None, inputs=inputs)
                F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1), reduction="sum").div(batch).backward()
                return {k: p.grad.detach().clone() for k, p in model.params.items() if p.grad is not None}
            own = gradient(*batch_of())
            others = [gradient(*batch_of()) for _ in range(fresh)]
            saved = {k: p.detach().clone() for k, p in model.params.items() if k in own}
            eta = 1e-6
            for cls, names in groups.items():
                for k, p in model.params.items():
                    if k in own:
                        p.grad = own[k].clone()
                pgroups = param_groups(model, eta, None, optimizer=optimizer)
                for g in pgroups:
                    if g["name"].rsplit("__", 1)[0] not in set(names):
                        g["lr"] = 0.0
                EngineOptimizer(pgroups).step()
                moved = {k: saved[k] - model.params[k].detach() for k in own}
                with torch.no_grad():
                    for k in own:
                        model.params[k].copy_(saved[k])
                same = sum(float((own[k] * moved[k]).sum()) for k in own) / eta
                fresh_gain = np.mean([sum(float((o[k] * moved[k]).sum()) for k in own) for o in others]) / eta
                rows[cls].append((same, fresh_gain))
        row = {}
        for cls in groups:
            arr = np.array(rows[cls])
            row[cls] = dict(same=float(arr[:, 0].mean()), fresh=float(arr[:, 1].mean()), fresh_sd=float(arr[:, 1].std()),
                            ratio=float(arr[:, 1].mean() / arr[:, 0].mean()))
        out[width] = row
        print(f"width {width}: first-step gain per unit lr on the own batch vs fresh batches (bytes of this repository)", flush=True)
        for cls, r in row.items():
            print(f"  {cls:8s} same-batch {r['same']:9.4g}  fresh {r['fresh']:9.4g} (sd {r['fresh_sd']:.2g})  "
                  f"fresh / same {r['ratio']:.3f}", flush=True)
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
            for _ in range(2):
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
    ap.add_argument("mode", choices=["first", "horizon", "tp", "greedy", "coherence", "fresh"])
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
    elif args.mode == "greedy":
        probs = zipf(args.vocab) if args.tokens == "zipf" else None
        result = greedy_table(optimizer, [int(w) for w in args.widths.split(",")], args.seeds, args.vocab, args.seq,
                              args.batch, args.base_width, probs)
    elif args.mode == "fresh":
        result = fresh_gain_table(optimizer, [int(w) for w in args.widths.split(",")], args.seeds, args.seq, args.batch,
                                  args.base_width)
    elif args.mode == "coherence":
        result = coherence_table(optimizer, [int(w) for w in args.widths.split(",")], args.seeds, args.vocab, args.seq,
                                 args.batch, args.base_width)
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

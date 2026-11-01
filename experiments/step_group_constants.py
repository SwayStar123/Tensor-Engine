"""Per-group lr constants from the limit (T11): the engine's first-step prediction against measurement. CPU, the shipped path
(`GraphModel`, `EngineOptimizer`), float64. Results are printed and optionally written as JSON (outside the source tree).

    python -m experiments.step_group_constants first     --optimizer adam   --widths 64,128,256 --seeds 3
    python -m experiments.step_group_constants tp        --optimizer adam   --ratios 1,4,16,64 --draws 24
    python -m experiments.step_group_constants greedy    --optimizer adam   --widths 64 --seeds 2 --seq 32
    python -m experiments.step_group_constants coherence --optimizer adam   --widths 128 --seeds 2
    python -m experiments.step_group_constants fresh     --optimizer hyperp --widths 128 --seeds 3

``first``: per parameter class (hidden / lookup / readout / vector, from `param_geometry` predicates, not names) the predicted
and measured function-space step of a first optimizer step of that class alone: the part along -dL/df (``aligned``, the gain
over |dL/df|) and the RMS of the whole change, per unit base lr. The multiplier that equalises two classes' steps is the ratio.
``tp``: the total first-step gain of an MLP against the Tensor Programs limit and finite width.
``greedy``: the lr that minimises the loss after one step of one class alone (measured), against the engine's quadratic model.
``coherence``: where the RMS step exceeds the independent-uses prediction (the part shared by all uses, correlations).
``fresh``: a class's gain on its own batch against fresh batches of the same data (bytes of this repository's text).
``laws``: the engine's predicted per-class multipliers (equal loss-aligned step, equal RMS step, one-step quadratic optimum)
under the random-target law and under the byte law of this repository's text (`assumptions.DataLaw`), at the GPU configuration.
``horizon``: the GPU per-class lr sweep (findings 2026-09-30: one class's lr times 2^k around the best global lr, warmup then
constant, the held-out loss after the last step) on the bigram chain of the research notes' text (`text_markov`), in the Tensor
Programs limit (`Horizon.run`; valid while its particles resolve the run's directions, results/t11 `tp_validity`) or at a finite width
ratio (``--finite``, `Horizon.finite`), runs cached in a JSON-lines file so an interrupted table resumes:

    python -m experiments.step_group_constants horizon --model gpt --vocab 64 --seq 32 --horizons 50,200,488 --finite 4 --cache c.jsonl

``limit``: the lr each class would want after T online steps, computed in the Tensor Programs limit (`tp.LimitModel`, theory
only: width -> infinity, no finite-width run): one class trained alone at a grid of lrs on a teacher task (the target is a fixed
permutation of the input token), the loss after T steps on the next fresh batch, the optimum by a parabola in log lr. The
limit's cost grows like T^2 (a width series with a column per step and sample), which is why T stops at tens of steps.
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
from tensor_engine.assumptions import DataLaw
from tensor_engine.geometry import HYPERP
from tensor_engine.param_geometry import both_fans_grow, fixed_fan_in, fixed_fan_out, is_vector, param_geometry
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_ops import ENCODINGS
from tensor_engine.torch_optim import DEFAULT_EPS, EngineOptimizer
from tensor_engine.tp.finite import finite_trace
from tensor_engine.validate import _ratios_of, measure_first_step
from tensor_engine.model_zoo.models import gpt, mlp

OPTIMIZERS = {"adam": ADAM, "sgd": SGD, "muon": MUON, "hyperp": HYPERP}
CLASSES = (("vector", is_vector), ("lookup", fixed_fan_in), ("readout", fixed_fan_out), ("hidden", both_fans_grow))
ETA = 1e-6


def classify(graph) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name, geometry in param_geometry(graph).items():
        for cls, predicate in CLASSES:
            if predicate(graph.params[name], geometry):
                groups.setdefault(cls, []).append(name)
                break
    return groups


def zipf(vocab: int, exponent: float = 1.0) -> list[float]:
    p = 1.0 / np.arange(1, vocab + 1) ** exponent
    return (p / p.sum()).tolist()


def corpus_bytes() -> torch.Tensor:
    """Bytes of the repository's own text (docs and sources): a natural-language-like byte stream, nothing downloaded."""
    root = Path(__file__).resolve().parent.parent
    files = sorted((root / "docs").rglob("*.md")) + sorted((root / "tensor_engine").rglob("*.py"))
    return torch.frombuffer(bytearray(b"".join(f.read_bytes() for f in files)), dtype=torch.uint8).long()


class Gpt:
    """The engine-native GPT (`tensor_engine.model_zoo.models.gpt`) at one shape under one optimizer: models, input encoding, classes."""

    def __init__(self, optimizer, vocab, seq, base_width, width):
        self.optimizer, self.vocab, self.seq = optimizer, vocab, seq
        self.graph = gpt(2)
        self.base = {"vocab": vocab, "ctx": seq, "d_model": base_width, "heads": base_width // 16, "head_dim": 16,
                     "d_ff": 4 * base_width}
        self.ratios = {"width": width / base_width}
        self.derivation = derive_for(self.graph, optimizer, init_independent_of=("depth",))
        self.rules = parameterize(self.derivation, optimizer)
        self.shape = Shape(self.base, _ratios_of(self.ratios), {})
        self.groups = classify(self.graph)

    def model(self, seed: int) -> GraphModel:
        torch.manual_seed(seed)
        return GraphModel(self.graph, self.derivation, self.rules, self.shape).double()

    def predicted(self, batch, data=None):
        return step_constants(GraphModel(self.graph, self.derivation, self.rules, self.shape), self.optimizer, batch=batch,
                              seq_len=self.seq, data=data)

    def inputs(self, ids):
        out = {}
        for t in self.graph.tensors.values():
            if t.producer is None:
                enc = ENCODINGS[t.encoding]
                size = self.shape.size(self.graph, t.dims[0].name)
                out[t.name] = enc.build(ids if enc.from_ids else torch.zeros_like(ids), size).double()
        return out

    def random_batch(self, batch, data=None):
        """Random tokens and targets independent of them, from the laws of ``data`` (uniform by default)."""
        def draw(law):
            return (torch.randint(0, self.vocab, (batch, self.seq)) if law is None
                    else torch.multinomial(torch.as_tensor(law), batch * self.seq, True).view(batch, self.seq))
        data = data or DataLaw()
        return self.inputs(draw(data.tokens)), draw(data.targets)

    def text_batch(self, batch, data, rng):
        starts = rng.integers(0, len(data) - self.seq - 1, batch)
        ids = torch.stack([data[s:s + self.seq] for s in starts])
        return self.inputs(ids), torch.stack([data[s + 1:s + self.seq + 1] for s in starts])

    def loss(self, model, inputs, targets, batch):
        """Summed over positions, averaged over the batch (as `validate.measure`)."""
        (logits,), _ = model(None, inputs=inputs)
        return F.cross_entropy(logits.reshape(-1, self.vocab), targets.reshape(-1), reduction="sum") / batch

    def step_class(self, model, names, lr):
        """One optimizer step of the classes' parameters ``names`` alone at base lr ``lr`` from the current gradients (kept in
        ``p.grad``); returns each parameter's change and restores the parameters."""
        keys = {k: p for k, p in model.params.items() if p.grad is not None}
        saved = {k: p.detach().clone() for k, p in keys.items()}
        grads = {k: p.grad.clone() for k, p in keys.items()}
        pgroups = param_groups(model, lr, DEFAULT_EPS, optimizer=self.optimizer, base_betas=(0.9, 0.99))
        for g in pgroups:
            if g["name"].rsplit("__", 1)[0] not in set(names):
                g["lr"] = 0.0
        EngineOptimizer(pgroups).step()
        moved = {k: saved[k] - p.detach() for k, p in keys.items()}

        def restore():
            for k, p in keys.items():
                p.data.copy_(saved[k])
                p.grad = grads[k].clone()
        return moved, restore


def first_step_table(optimizer, widths, seeds, vocab, seq, batch, base_width, data):
    """Per width and class: predicted and measured aligned / rms steps (mean and sd over seeds)."""
    out = {}
    for width in widths:
        setup = Gpt(optimizer, vocab, seq, base_width, width)
        predicted = setup.predicted(batch, data)
        measured = [measure_first_step(setup.graph, optimizer, setup.base, setup.ratios, batch=batch, seq=seq, seed=s,
                                       data=data, groups=setup.groups) for s in range(seeds)]
        row = {}
        for cls, names in setup.groups.items():
            f = predicted.function_space(set(names))
            aligned = [m.aligned[cls] for m in measured]
            rms = [m.rms[cls] for m in measured]
            row[cls] = dict(pred_aligned=f["aligned"], pred_rms=f["rms"], pred_gain=f["gain"], pred_greedy=f["greedy"],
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

    def gain_of(before, after, loss_gradient):
        return float(-(loss_gradient * (after - before)).sum()) / lr

    limit = []
    for seed, (tokens, targets) in enumerate(data):
        trace = LimitModel(graph, derivation, rules, optimizer, base, base_lr=lr, virtual=256, sample=1024,
                           seed=seed).train(tokens, targets, 1)
        change = (trace.values[1][key] - trace.values[0][key]).coef(0)
        # width -> infinity: the logits vanish at init, so dL/df = (1/V - onehot) / batch exactly
        dl = (torch.full(change.shape, 1.0 / classes, dtype=change.dtype)
              - F.one_hot(targets, classes).to(change.dtype)) / batch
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
        sd = float(np.std(np.array(paired) - np.array(limit)) / math.sqrt(draws))
        out["widths"][ratio] = dict(predicted=predicted, measured=float(np.mean(measured)),
                                    paired_finite=float(np.mean(paired)), paired_finite_sd=sd)
        print(f"{optimizer.name} width x{ratio}: engine {predicted:.4g}  finite (paired draws) {np.mean(paired):.4g}  "
              f"finite (measure_first_step) {np.mean(measured):.4g}  TP limit {out['limit']:.4g} +- {out['limit_sd']:.2g}  "
              f"finite - limit {np.mean(paired) - out['limit']:+.3g} +- {sd:.2g}", flush=True)
    return out


def greedy_table(optimizer, widths, seeds, vocab, seq, batch, base_width, data):
    """The one-step optimum of each class alone, measured on the batch the gradient came from (float64, targets independent
    of the inputs): the lr minimising the loss after one step of that class alone, against the engine's quadratic-model
    prediction (`function_space`'s ``greedy``). Lr grid 2^-14 .. 2^4 in steps of 1/4 octave; the minimum is refined by a
    parabola in log lr through the best point and its neighbours (NaN at the grid's edge)."""
    grid = [2.0 ** (k / 4) for k in range(-56, 17)]
    out = {}
    for width in widths:
        setup = Gpt(optimizer, vocab, seq, base_width, width)
        predicted = setup.predicted(batch, data)
        measured = {cls: [] for cls in setup.groups}
        for seed in range(seeds):
            model = setup.model(seed)
            inputs, targets = setup.random_batch(batch, data)
            setup.loss(model, inputs, targets, batch).backward()
            for cls, names in setup.groups.items():
                losses = []
                for lr in grid:
                    _, restore = setup.step_class(model, names, lr)
                    with torch.no_grad():
                        losses.append(float(setup.loss(model, inputs, targets, batch)))
                    restore()
                i = int(np.argmin(losses))
                x = math.log2(grid[i])
                if 0 < i < len(grid) - 1:
                    a, b, c = losses[i - 1], losses[i], losses[i + 1]
                    if a - 2 * b + c > 0:
                        x += 0.125 * (a - c) / (a - 2 * b + c)
                measured[cls].append(x if 0 < i < len(grid) - 1 else float("nan"))
        row = {}
        for cls, names in setup.groups.items():
            row[cls] = dict(pred_log2=math.log2(predicted.function_space(set(names))["greedy"]),
                            meas_log2=float(np.nanmean(measured[cls])), meas_sd=float(np.nanstd(measured[cls])),
                            meas_seeds=measured[cls])
        out[width] = row
        print(f"width {width}", flush=True)
        for cls, r in row.items():
            print(f"  {cls:8s} best one-step lr  predicted 2^{r['pred_log2']:+.2f}   measured 2^{r['meas_log2']:+.2f} "
                  f"(sd {r['meas_sd']:.2f})", flush=True)
    return out


def coherence_table(optimizer, widths, seeds, vocab, seq, batch, base_width):
    """Where the RMS function-space step of a class exceeds the independent-uses prediction: the measured change of the
    logits df (per unit lr, one class stepped alone) split into the part along -dL/df (``aligned``), the part of the rest
    shared by all uses (its mean over uses, ``shared``), and the pairwise correlation of the rest between two uses in the
    same sequence (``within``) and in different sequences (``across``). The engine assumes the uses' changes are
    uncorrelated apart from the aligned part."""
    out = {}
    for width in widths:
        setup = Gpt(optimizer, vocab, seq, base_width, width)
        predicted = setup.predicted(batch)
        rows = {cls: [] for cls in setup.groups}
        for seed in range(seeds):
            model = setup.model(seed)
            inputs, targets = setup.random_batch(batch)
            (logits,), rec = model(None, inputs=inputs, record=True, retain_grad=True)
            F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1), reduction="sum").div(batch).backward()
            dl = rec[setup.graph.loss_inputs[0].name][0].grad.detach()
            before = logits.detach().clone()
            for cls, names in setup.groups.items():
                _, restore = setup.step_class(model, names, ETA)
                with torch.no_grad():
                    (after,), _ = model(None, inputs=inputs)
                restore()
                df = (after - before) / ETA
                aligned = float(-(df * dl).sum()) / float(dl.norm())
                rest = df + dl * (aligned / float(dl.norm()))                    # df minus its component along -dl
                rest_ms = float(rest.pow(2).mean())
                by_sequence = rest.sum(1)
                everything = rest.sum((0, 1))
                scale = batch * seq * vocab * rest_ms
                within = float(by_sequence.pow(2).sum() - rest.pow(2).sum()) / (seq - 1) / scale if seq > 1 else 0.0
                across = (float(everything.pow(2).sum() - by_sequence.pow(2).sum()) / ((batch - 1) * seq) / scale
                          if batch > 1 else 0.0)
                rows[cls].append((float(df.pow(2).mean()), aligned ** 2 / df.numel(), rest_ms,
                                  float(rest.mean((0, 1)).pow(2).mean()), within, across))
        row = {}
        for cls, names in setup.groups.items():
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
    noise) against the gain on fresh batches from the same data, <E G_fresh, -dW> / eta, the gain that learning sees. Data:
    bytes of this repository's text. For targets independent of the inputs the population gradient is zero and the fresh gain
    vanishes: the ratio fresh / same is the class's signal-to-noise ratio."""
    data = corpus_bytes()
    rng = np.random.default_rng(0)
    out = {}
    for width in widths:
        setup = Gpt(optimizer, 256, seq, base_width, width)
        rows = {cls: [] for cls in setup.groups}
        for seed in range(seeds):
            model = setup.model(seed)

            def gradient():
                model.zero_grad()
                setup.loss(model, *setup.text_batch(batch, data, rng), batch).backward()
                return {k: p.grad.detach().clone() for k, p in model.params.items() if p.grad is not None}
            own = gradient()
            others = [gradient() for _ in range(fresh)]
            for cls, names in setup.groups.items():
                for k, p in model.params.items():
                    p.grad = own[k].clone() if k in own else None
                moved, restore = setup.step_class(model, names, ETA)
                restore()
                same = sum(float((own[k] * moved[k]).sum()) for k in own) / ETA
                fresh_gain = np.mean([sum(float((o[k] * moved[k]).sum()) for k in own) for o in others]) / ETA
                rows[cls].append((same, fresh_gain))
        row = {}
        for cls in setup.groups:
            arr = np.array(rows[cls])
            row[cls] = dict(same=float(arr[:, 0].mean()), fresh=float(arr[:, 1].mean()), fresh_sd=float(arr[:, 1].std()),
                            ratio=float(arr[:, 1].mean() / arr[:, 0].mean()))
        out[width] = row
        print(f"width {width}: first-step gain per unit lr, own batch vs fresh batches (bytes of this repository)", flush=True)
        for cls, r in row.items():
            print(f"  {cls:8s} same-batch {r['same']:9.4g}  fresh {r['fresh']:9.4g} (sd {r['fresh_sd']:.2g})  "
                  f"fresh / same {r['ratio']:.3f}", flush=True)
    return out


def laws_table(optimizer, width, vocab, seq, batch, base_width):
    """Per criterion and class: log2 of the multiplier that equalises the class with the hidden class, predicted under uniform
    tokens and random targets, and under the byte unigram law of the repository's text for tokens and targets."""
    setup = Gpt(optimizer, vocab, seq, base_width, width)
    text = DataLaw.from_counts(np.bincount(corpus_bytes().numpy(), minlength=vocab)[:vocab] + 1)
    out = {}
    for label, law in (("random targets", None), ("text law", text)):
        predicted = setup.predicted(batch, law)
        row = {}
        for by in ("gain", "rms", "greedy"):
            m = predicted.group_constants(setup.groups, "hidden", by=by)
            row[by] = {cls: math.log2(v) for cls, v in m.items() if cls != "hidden"}
        out[label] = row
        print(f"{optimizer.name} d {width}, V {vocab}, T {seq}, B {batch}, {label}:", flush=True)
        for by, r in row.items():
            print(f"  {by:7s} " + "  ".join(f"{cls} {v:+.2f}" for cls, v in r.items()), flush=True)
    return out


def limit_table(model: str, optimizer, classes, steps, grid, seeds, batch=16, virtual=32, sample=128):
    """Per class: the loss after T = 1 .. ``steps`` online steps against the class's lr (one value per entry of ``grid``, as a
    multiple of the engine's own per-parameter lr), in the Tensor Programs limit, and its optimum. One run gives the losses at
    every T <= ``steps`` (the loss at step T is that of the model after T updates on the fresh batch T + 1)."""
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Scalar
    if model == "mlp":
        graph, base, positions, vocab = mlp(depth=2, act="tanh", biases=True), {"in": 8, "hidden": 16, "out": 8}, 1, 8
    else:
        graph, base, positions, vocab = (gpt(1), {"vocab": 16, "ctx": 4, "d_model": 16, "heads": 2, "head_dim": 8,
                                                  "d_ff": 32}, 4, 16)
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(derivation, optimizer)
    groups = classify(graph)
    key = (graph.loss_inputs[0].name, 0)

    def data(rng):
        tokens = torch.randint(0, vocab, (batch, positions), generator=rng)
        return tokens, (3 * tokens + 1) % vocab                     # a teacher: a fixed permutation of the token

    def run(members, lr, seed):
        rng = torch.Generator().manual_seed(seed)
        m = LimitModel(graph, derivation, rules, optimizer, base, base_lr=1.0, virtual=virtual, sample=sample, seed=seed)
        for name, h in m.hyper.items():
            if h.lr is not None:
                h.lr = Scalar(h.lr.coef * (lr if name in members else 0.0), h.lr.exp)
        losses = []
        for t in range(steps + 1):
            tokens, targets = data(rng)
            values = m.forward(tokens, step=t)
            logits = values[key].value.coef(0)
            logits = torch.zeros(batch, positions, vocab, dtype=torch.float64) if logits is None else logits
            losses.append(float(F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1), reduction="sum")) / batch)
            if t < steps:
                m.backward(targets)
                m.step(t + 1)
        m.tape.clear()
        return losses

    out = {}
    for cls in classes:
        names = set(groups[cls])
        table = np.array([[run(names, g, seed) for seed in range(seeds)] for g in grid])    # (lrs, seeds, steps + 1)
        row = limit_optima(grid, table.mean(axis=1))
        out[cls] = row
        print(f"{model} {optimizer.name} class {cls}: log2 lr by T (minimum / half-gain): "
              + ", ".join(f"T={t}: {row['minimum'][t]:.2f} / {row['half_gain'][t]:.2f}" for t in range(1, steps + 1)), flush=True)
    return out


def fit_optimum(log2_lrs, losses):
    """Sub-grid optimum, as `lr_transfer.fit_optimum` (which needs the GPU data): the vertex of a parabola in (log2 lr, log loss)
    through the minimum and up to two neighbours on each side; None at the grid's edge or for a non-convex fit."""
    x, y = np.asarray(log2_lrs, float), np.log(np.asarray(losses, float))
    finite = np.isfinite(y)
    if not finite.any():
        return None
    i = int(np.nanargmin(np.where(finite, y, np.inf)))
    if i == 0 or i == len(x) - 1 or not (finite[i - 1] and finite[i + 1]):
        return None
    keep = [k for k in range(max(0, i - 2), min(len(x), i + 3)) if finite[k]]
    a, b, _ = np.polyfit(x[keep], y[keep], 2)
    return float(-b / (2 * a)) if a > 0 else None


def text_markov(vocab: int) -> DataLaw:
    """The bigram Markov chain of the research notes' text (docs/research, which this work does not edit) over ``vocab``
    symbols: the vocab - 1 most frequent bytes
    and one symbol for every other byte, with a half count added to every transition (no zero rows)."""
    root = Path(__file__).resolve().parent.parent / "docs" / "research"
    data = np.frombuffer(b"".join(f.read_bytes() for f in sorted(root.glob("*.md"))), dtype=np.uint8)
    order = np.argsort(-np.bincount(data, minlength=256), kind="stable")
    symbol = np.full(256, vocab - 1)
    symbol[order[:vocab - 1]] = np.arange(vocab - 1)
    ids = symbol[data]
    counts = np.full((vocab, vocab), 0.5)
    np.add.at(counts, (ids[:-1], ids[1:]), 1.0)
    return DataLaw.markov(counts.tolist())


HORIZON_SHAPES = {
    "mlp": dict(graph=lambda: mlp(depth=2, act="tanh", biases=True), base=lambda v, t: {"in": v, "hidden": 16, "out": v},
                positions=lambda t: 1),
    "gpt": dict(graph=lambda: gpt(2), base=lambda v, t: {"vocab": v, "ctx": t, "d_model": 16, "heads": 2, "head_dim": 8,
                                                         "d_ff": 64}, positions=lambda t: t),
}


class Horizon:
    """The per-class lr sweep of the GPU experiment (findings 2026-09-30: one class's lr multiplied by 2^k around a global
    base lr, the others at x1; Adam (0.9, 0.99), linear warmup over steps / 20 then constant, fresh batches, the loss on held-out
    batches after the last step) run in the Tensor Programs limit (`tp.LimitModel`: width -> infinity, no finite-width
    run), on the bigram Markov chain of the research notes' text (`text_markov`)."""

    def __init__(self, model: str, optimizer, vocab: int, seq: int, batch: int, virtual: int, sample: int,
                 eval_batches: int = 4):
        shape = HORIZON_SHAPES[model]
        self.graph = shape["graph"]()
        self.base = shape["base"](vocab, seq)
        self.positions = shape["positions"](seq)
        self.optimizer, self.vocab, self.batch = optimizer, vocab, batch
        self.virtual, self.sample, self.eval_batches = virtual, sample, eval_batches
        self.derivation = derive_for(self.graph, optimizer, init_independent_of=("depth",))
        self.rules = parameterize(self.derivation, optimizer)
        self.groups = classify(self.graph)
        self.data = text_markov(vocab)
        self.key = (self.graph.loss_inputs[0].name, 0)

    def population_loss(self, m, step: int, seed: int) -> float:
        """The held-out loss with the targets' sampling removed: the cross-entropy against the chain's next-token law given the
        current token (a Rao-Blackwellised target). One position (an MLP): exact, every token once, weighted by the starting
        law; several positions: over ``eval_batches`` fresh batches of sequences."""
        rows = torch.as_tensor(self.data.transitions, dtype=torch.float64)
        if self.positions == 1:
            batches = [torch.arange(self.vocab).view(-1, 1)]
            weights = torch.as_tensor(self.data.tokens, dtype=torch.float64).view(-1, 1)
        else:
            evaluate = torch.Generator().manual_seed(10_000 + seed)
            batches = [self.data.sample(self.vocab, self.batch, self.positions, evaluate)[0] for _ in range(self.eval_batches)]
            weights = None
        total = 0.0
        for tokens in batches:
            logits = m.forward(tokens, step=step)[self.key].value.coef(0)
            if logits is None:
                logits = torch.zeros(tokens.shape + (self.vocab,), dtype=torch.float64)
            ce = -(rows[tokens] * torch.log_softmax(logits, -1)).sum(-1)
            total += float((ce * weights).sum()) if weights is not None else float(ce.mean()) / len(batches)
        return total

    def finite(self, steps: int, lr: float, multipliers: dict, seed: int, ratio: float) -> float:
        """The same run at finite width (`GraphModel` at width ratio ``ratio`` with `EngineOptimizer`, float64): the check of
        the limit where it can be computed, and its stand-in where the particles of the limit cannot resolve every direction
        the run creates (`tp_validity`)."""
        torch.manual_seed(seed)
        shape = Shape(self.base, _ratios_of({"width": ratio}), {})
        model = GraphModel(self.graph, self.derivation, self.rules, shape).double()
        groups = param_groups(model, 1.0, 1e-12, optimizer=self.optimizer, base_betas=(0.9, 0.99))
        cls_of = {n: c for c, names in self.groups.items() for n in names}
        peak = [g["lr"] * lr * multipliers.get(cls_of.get(g["name"].rsplit("__", 1)[0]), 1.0) for g in groups]
        opt = EngineOptimizer(groups, betas=(0.9, 0.99))
        rng = torch.Generator().manual_seed(seed)
        warmup = max(1, steps // 20)

        def inputs(tokens):
            out = {}
            for t in self.graph.tensors.values():
                if t.producer is None:
                    enc = ENCODINGS[t.encoding]
                    out[t.name] = enc.build(tokens if enc.from_ids else torch.zeros_like(tokens),
                                            shape.size(self.graph, t.dims[0].name)).double()
            return out
        for t in range(steps):
            for g, p in zip(opt.param_groups, peak):
                g["lr"] = p * min(1.0, (t + 1) / warmup)
            tokens, targets = self.data.sample(self.vocab, self.batch, self.positions, rng)
            (logits,), _ = model(None, inputs=inputs(tokens))
            loss = F.cross_entropy(logits.reshape(-1, self.vocab), targets.reshape(-1))
            if not torch.isfinite(loss):
                return float("inf")
            opt.zero_grad()
            loss.backward()
            opt.step()
        rows = torch.as_tensor(self.data.transitions, dtype=torch.float64)
        if self.positions == 1:
            batches, weights = [torch.arange(self.vocab).view(-1, 1)], torch.as_tensor(self.data.tokens).view(-1, 1)
        else:
            evaluate = torch.Generator().manual_seed(10_000 + seed)
            batches = [self.data.sample(self.vocab, self.batch, self.positions, evaluate)[0] for _ in range(self.eval_batches)]
            weights = None
        total = 0.0
        with torch.no_grad():
            for tokens in batches:
                (logits,), _ = model(None, inputs=inputs(tokens))
                ce = -(rows[tokens] * torch.log_softmax(logits, -1)).sum(-1)
                total += float((ce * weights).sum()) if weights is not None else float(ce.mean()) / len(batches)
        return total if math.isfinite(total) else float("inf")

    def run(self, steps: int, lr: float, multipliers: dict, seed: int) -> float:
        """The held-out loss after ``steps`` updates at global base lr ``lr`` with per-class multipliers (inf if the run leaves
        the regime of bounded maps)."""
        from tensor_engine.tp.program import LimitModel
        from tensor_engine.tp.series import Saturated, Scalar
        m = LimitModel(self.graph, self.derivation, self.rules, self.optimizer, self.base, base_lr=1.0,
                       virtual=self.virtual, sample=self.sample, seed=seed)
        peak = {}
        for cls, names in self.groups.items():
            for name in names:
                h = m.hyper[name]
                if h.lr is not None:
                    peak[name] = h.lr.coef * lr * multipliers.get(cls, 1.0)
        rng = torch.Generator().manual_seed(seed)
        warmup = max(1, steps // 20)
        try:
            for t in range(steps):
                for name, coef in peak.items():
                    h = m.hyper[name]
                    h.lr = Scalar(coef * min(1.0, (t + 1) / warmup), h.lr.exp)
                tokens, targets = self.data.sample(self.vocab, self.batch, self.positions, rng)
                if self.positions == 1:          # one position: the batch is its counts of (token, target) pairs
                    counts = torch.zeros(self.vocab, self.vocab, dtype=torch.float64)
                    counts.index_put_((tokens.view(-1), targets.view(-1)), torch.ones(tokens.numel(), dtype=torch.float64),
                                      accumulate=True)
                    seen = counts.sum(1)
                    rows = torch.nonzero(seen > 0).view(-1)
                    m.forward(rows.view(-1, 1), step=t)
                    m.backward((counts[rows] / seen[rows, None]).unsqueeze(1), (seen[rows] / tokens.numel()).view(-1, 1))
                else:
                    m.forward(tokens, step=t)
                    m.backward(targets)
                m.step(t + 1)
            losses = [self.population_loss(m, steps, seed)]
        except (Saturated, RuntimeError) as e:
            print(f"  run left the limit's regime ({e})", flush=True)
            return float("inf")
        finally:
            m.tape.clear()
        loss = float(np.mean(losses))
        return loss if math.isfinite(loss) else float("inf")


def horizon_table(model: str, optimizer, vocab, seq, batch, horizons, seeds, global_grid, mults, virtual, sample,
                  cache_path=None, workers=1, ratio=None, classes=None):
    """Per horizon: the best global base lr in the limit (multipliers 1), then each class's best multiplier around it (the
    vertex of a parabola in log lr through the minimum and its neighbours, `lr_transfer.fit_optimum`), per seed. Runs are
    cached in ``cache_path`` (JSON lines), so an interrupted table resumes."""
    setup = Horizon(model, optimizer, vocab, seq, batch, virtual, sample)
    cache = {}
    if cache_path and Path(cache_path).exists():
        for line in Path(cache_path).read_text().splitlines():
            row = json.loads(line)
            k = row["key"]
            cache[(k[0], k[1], tuple(tuple(x) for x in k[2]), k[3])] = row["loss"]

    def loss_of(jobs):
        todo = [j for j in jobs if j not in cache]
        if workers > 1 and len(todo) > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
                done = list(pool.map(_horizon_job, [(model, optimizer.name, vocab, seq, batch, virtual, sample, ratio, j)
                                                    for j in todo]))
        else:
            done = [_run(setup, ratio, j) for j in todo]
        for j, value in zip(todo, done):
            cache[j] = value
            if cache_path:
                with open(cache_path, "a") as f:
                    f.write(json.dumps({"key": [j[0], j[1], list(map(list, j[2])), j[3]], "loss": value}) + "\n")
        return [cache[j] for j in jobs]

    out = {"floor": setup.data.entropy(), "classes": setup.groups}
    for steps in horizons:
        logs = [math.log2(g) for g in global_grid]
        base = np.array(loss_of([(steps, g, (), s) for g in global_grid for s in range(seeds)])).reshape(len(global_grid), seeds)
        best = fit_optimum(logs, base.mean(1))
        i = int(np.argmin(base.mean(1)))
        center = global_grid[i]
        row = {"global_log2": logs, "global_loss": base.tolist(), "global_best": best, "center_log2": math.log2(center)}
        print(f"{model} T={steps}: global loss " + " ".join(f"2^{l:g}:{v:.4f}" for l, v in zip(logs, base.mean(1)))
              + f"  best 2^{best}", flush=True)
        ks = [math.log2(m) for m in mults]
        for cls in classes or setup.groups:
            jobs = [(steps, center, () if m == 1.0 else ((cls, m),), s) for m in mults for s in range(seeds)]
            losses = np.array(loss_of(jobs)).reshape(len(mults), seeds)
            fits = [fit_optimum(ks, losses[:, s]) for s in range(seeds)]
            row[cls] = {"log2_mult": ks, "loss": losses.tolist(), "fits": fits,
                        "fit_mean": fit_optimum(ks, losses.mean(1))}
            print(f"  {cls:8s} " + " ".join(f"{v:.4f}" for v in losses.mean(1)) + f"   best mult (per seed) {fits}"
                  f" (mean curve) {row[cls]['fit_mean']}", flush=True)
        out[steps] = row
    return out


def _run(setup: Horizon, ratio, job) -> float:
    steps, lr, mults, seed = job
    return setup.run(steps, lr, dict(mults), seed) if ratio is None else setup.finite(steps, lr, dict(mults), seed, ratio)


def _horizon_job(args):
    model, opt_name, vocab, seq, batch, virtual, sample, ratio, job = args
    return _run(Horizon(model, OPTIMIZERS[opt_name], vocab, seq, batch, virtual, sample), ratio, job)


def limit_optima(grid, loss):
    """Per T: the lr the class wants after T steps, from the losses ``loss[lr, T]`` (``loss[:, 0]``: the loss before any step).
    ``minimum``: the minimiser of the loss over the grid refined by a parabola in log lr (NaN at the grid's edge, where it is
    not bracketed). ``half_gain``: the smallest lr, interpolated in log lr, that achieves half of the best decrease of the
    loss on the grid (defined for every curve that decreases at all, also where the loss has a plateau at its floor and no
    minimiser, the readout learning a teacher outright)."""
    logs = [math.log2(g) for g in grid]
    start = float(loss[:, 0].mean())
    minimum, half = {}, {}
    for t in range(1, loss.shape[1]):
        curve = loss[:, t]
        i = int(np.argmin(curve))
        x = logs[i]
        if 0 < i < len(grid) - 1:
            a, b, c = curve[i - 1], curve[i], curve[i + 1]
            if a - 2 * b + c > 0:
                x += 0.5 * (logs[i + 1] - logs[i]) * (a - c) / (a - 2 * b + c)
        minimum[t] = x if 0 < i < len(grid) - 1 else float("nan")
        target = start - 0.5 * (start - curve[i])
        half[t] = float("nan")
        for j in range(i + 1):
            if curve[j] <= target:
                if j == 0:
                    half[t] = logs[0]
                else:
                    f = (curve[j - 1] - target) / (curve[j - 1] - curve[j])
                    half[t] = logs[j - 1] + f * (logs[j] - logs[j - 1])
                break
    return {"grid_log2": logs, "loss": loss.tolist(), "minimum": minimum, "half_gain": half}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["first", "tp", "greedy", "coherence", "fresh", "limit", "laws", "horizon"])
    ap.add_argument("--optimizer", default="adam", choices=sorted(OPTIMIZERS))
    ap.add_argument("--widths", default="64,128,256")
    ap.add_argument("--base-width", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--seq", type=int, default=127)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tokens", choices=["uniform", "zipf", "text"], default="uniform",
                    help="the data law: uniform tokens and targets, a Zipf unigram for the tokens, or the byte unigram of this "
                         "repository's text for both tokens and targets")
    ap.add_argument("--ratios", default="1,4,16,64")
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--model", default="mlp", choices=["mlp", "gpt"])
    ap.add_argument("--classes", default=None, help="limit mode: classes to run, comma separated (default: all)")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--grid", default="-10,-8,-6,-5,-4,-3,-2,-1,0,1", help="limit mode: log2 of the lr grid")
    ap.add_argument("--horizons", default="50,200,488", help="horizon mode: training lengths")
    ap.add_argument("--global-grid", default="-8,-7,-6,-5,-4,-3", help="horizon mode: log2 of the global base lrs")
    ap.add_argument("--mults", default="-4,-2,0,2,4", help="horizon mode: log2 of the class multipliers")
    ap.add_argument("--virtual", type=int, default=32)
    ap.add_argument("--sample", type=int, default=128)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cache", default=None, help="horizon mode: JSON-lines cache of the runs")
    ap.add_argument("--finite", type=float, default=None, help="horizon mode: run at finite width ratio instead of the limit")
    ap.add_argument("--threads", type=int, default=1, help="torch threads (small matrices: 1 avoids oversubscription)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    optimizer = OPTIMIZERS[args.optimizer]
    widths = [int(w) for w in args.widths.split(",")]
    data = {"uniform": None, "zipf": DataLaw(tokens=tuple(zipf(args.vocab))),
            "text": DataLaw.from_counts(np.bincount(corpus_bytes().numpy(), minlength=args.vocab)[:args.vocab] + 1)}[args.tokens]
    if args.mode == "first":
        result = first_step_table(optimizer, widths, args.seeds, args.vocab, args.seq, args.batch, args.base_width, data)
    elif args.mode == "greedy":
        result = greedy_table(optimizer, widths, args.seeds, args.vocab, args.seq, args.batch, args.base_width, data)
    elif args.mode == "coherence":
        result = coherence_table(optimizer, widths, args.seeds, args.vocab, args.seq, args.batch, args.base_width)
    elif args.mode == "fresh":
        result = fresh_gain_table(optimizer, widths, args.seeds, args.seq, args.batch, args.base_width)
    elif args.mode == "laws":
        result = laws_table(optimizer, widths[0], args.vocab, args.seq, args.batch, args.base_width)
    elif args.mode == "limit":
        graph = mlp(depth=2, act="tanh", biases=True) if args.model == "mlp" else gpt(1)
        classes = args.classes.split(",") if args.classes else list(classify(graph))
        result = limit_table(args.model, optimizer, classes, args.steps, [2.0 ** float(k) for k in args.grid.split(",")],
                             args.seeds)
    elif args.mode == "horizon":
        result = horizon_table(args.model, optimizer, args.vocab, args.seq, args.batch,
                               [int(h) for h in args.horizons.split(",")], args.seeds,
                               [2.0 ** float(k) for k in args.global_grid.split(",")],
                               [2.0 ** float(k) for k in args.mults.split(",")], args.virtual, args.sample, args.cache,
                               args.workers, args.finite, args.classes.split(",") if args.classes else None)
    else:
        result = tp_limit_table(optimizer, [float(w) for w in args.ratios.split(",")], args.draws)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

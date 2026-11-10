"""Half-depth normalised attention: score scale, softmax degeneracy, and own vs drift change of the softmax, at the
derived Q/K gains and at unit gains. Own change: the trained score path minus the same path rerun with its step-0
parameters on the same (trained) stream; drift: that rerun minus the init. RMS statistics over the mask's support."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.solve import _in_stream
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, _inputs, _mean_loss

BASE = {"vocab": 128, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 64}
DEPTHS = (4, 16, 64, 256)
SEEDS = (0, 1, 2)
STEPS = 3
T = 8
LR = 0.01
NULL_DRAWS = 8
KEY_AXIS = -2   # probs are (..., query, key, head)
COLUMNS = ("score_rms", "dev", "null_dev", "null_dev_1", "own_dscores", "own_dprobs", "null_own", "lin_resid",
           "drift_dprobs", "gain_prod")


def softmax_op(graph):
    return next(op for op in graph.ops if op.kind == "softmax")


def score_path(graph) -> list:
    """The ops from the stream to the softmax, in graph order."""
    path, todo = set(), [softmax_op(graph)]
    while todo:
        op = todo.pop()
        path.add(op)
        todo += [t.producer for t in op.inputs if t.producer is not None and not _in_stream(t.producer)]
    return [op for op in graph.ops if op in path]


def gain_ops(graph) -> list:
    """The ops whose outputs the softmax's input contracts (the Q/K norms, with their gains)."""
    ops = [t.producer for t in softmax_op(graph).inputs[0].producer.inputs]
    assert all(op is not None and op.kind == "norm" and op.param is not None for op in ops), "scores need Q/K gains"
    return ops


@contextmanager
def parameter(model, key: str, value: torch.Tensor):
    saved = model.params[key].data.clone()
    model.params[key].data.copy_(value)
    try:
        yield
    finally:
        model.params[key].data.copy_(saved)


def measure(model, inputs, start: dict) -> tuple[dict, dict]:
    """Records of a forward, and of the score path rerun per layer with parameters ``start`` on the same stream."""
    path, run, shadow, rerun = set(score_path(model.graph)), model._run, {}, {}

    def both(op, values, layer, recorded):
        run(op, values, layer, recorded)
        if op in path:
            local = {t: shadow.get(t, values[t]) for t in op.inputs}
            if op.param is None:
                run(op, local, layer, rerun)
            else:
                key = model._key(op, layer)
                with parameter(model, key, start[key]):
                    run(op, local, layer, rerun)
            shadow[op.output] = local[op.output]

    model.eval()
    model._run = both
    try:
        with torch.no_grad():
            _, record = model(None, record=True, inputs=inputs)
    finally:
        del model._run
        model.train()
    return record, rerun


def rms(x: torch.Tensor, support: torch.Tensor) -> float:
    return x[support.expand_as(x)].square().mean().sqrt().item()


def masked_softmax(scores, support):
    return scores.masked_fill(~support, -torch.inf).softmax(KEY_AXIS)


def statistics(record, rerun, probs0, support) -> list[float]:
    probs, scores = torch.stack(record["probs"]), torch.stack(record["scores"])
    shadow_probs, shadow_scores = torch.stack(rerun["probs"]), torch.stack(rerun["scores"])
    uniform = support / support.sum(KEY_AXIS, keepdim=True)
    score_rms = rms(scores, support)
    own_probs, own_scores = probs - shadow_probs, scores - shadow_scores
    linear = shadow_probs * (own_scores - (shadow_probs * own_scores).sum(KEY_AXIS, keepdim=True))
    own_rms, own_probs_rms = rms(own_scores, support), rms(own_probs, support)

    def null(base, scale, centre):
        return np.mean([rms(masked_softmax(base + scale * torch.randn_like(base), support) - centre, support)
                        for _ in range(NULL_DRAWS)])

    zero = torch.zeros_like(scores)
    return [score_rms, rms(probs - uniform, support), null(zero, score_rms, uniform), null(zero, 1.0, uniform),
            own_rms, own_probs_rms, null(shadow_scores, own_rms, shadow_probs),
            rms(own_probs - linear, support) / own_probs_rms if own_probs_rms else float("nan"),
            rms(shadow_probs - probs0, support)]


def gain_product(model, layers: int) -> float:
    q, k = gain_ops(model.graph)
    return max((model.params[model._key(q, l)] * model.params[model._key(k, l)]).abs().max().item()
               for l in range(layers))


def train(graph, derivation, depth: int, seed: int, steps: int, base_weight_decay=None, observe=None):
    """Adam steps on the shipped path, calling ``observe(model, inputs, start)`` before each step and after the
    last; returns the final logits."""
    torch.manual_seed(seed)
    shape = Shape(BASE, {"width": 1.0, "depth": float(depth)}, {"stream": 1})
    adam = ADAM.with_base((0.9, 0.99), BASE_EPS / T)     # base_eps / seq
    model = GraphModel(graph, derivation, parameterize(derivation, adam), shape).double()
    inputs = {k: v.double() if v.is_floating_point() else v for k, v in _inputs(graph, shape, 1, T).items()}
    targets = torch.randint(0, BASE["vocab"], (1, T))
    optimizer = EngineOptimizer(param_groups(model, LR, optimizer=adam,
                                             base_weight_decay=base_weight_decay))
    start = {key: p.detach().clone() for key, p in model.params.items()}
    for step in range(steps + 1):
        if observe is not None:
            observe(model, inputs, start)
        optimizer.zero_grad()
        logits, _ = model(None, inputs=inputs)
        if step < steps:
            _mean_loss(graph, logits, targets, 1).backward()
            optimizer.step()
    return logits[0].detach()


def run(graph, derivation, depth: int, seed: int) -> np.ndarray:
    """Rows per step (init, then after each step): `COLUMNS`."""
    rows, init = [], {}

    def observe(model, inputs, start):
        record, rerun = measure(model, inputs, start)
        if not init:
            init["probs"] = torch.stack(record["probs"])
        rows.append(statistics(record, rerun, init["probs"], init["probs"] > 0) + [gain_product(model, depth)])

    train(graph, derivation, depth, seed, STEPS, observe=observe)
    return np.array(rows)


def corners(graph) -> dict:
    return {"derived": derive_for(graph, ADAM),
            "unit": derive_for(graph, ADAM, init={op.param.name: Mono.of() for op in gain_ops(graph)})}


def main() -> None:
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)   # float32-built parameters would break exact gauge comparisons
    graph = deep_transformer(stream="normalized", branch_scale=Mono.of(depth="-1/2"))
    print(f"corner    L step  {'  '.join(COLUMNS)}   (mean+-sd over seeds {SEEDS})")
    for depth in DEPTHS:
        for label, derivation in corners(graph).items():
            runs = np.stack([run(graph, derivation, depth, seed) for seed in SEEDS])
            mean, sd = np.nanmean(runs, 0), np.nanstd(runs, 0)
            for step in range(STEPS + 1):
                cells = "  ".join(f"{m:.4f}+-{s:.4f}" for m, s in zip(mean[step], sd[step]))
                print(f"{label:7s} {depth:3d}  {step}  {cells}", flush=True)


if __name__ == "__main__":
    main()

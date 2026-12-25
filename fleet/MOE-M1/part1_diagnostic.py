"""Part 1's power diagnostic (PREREG.md) and its exploratory extension: at the parameters `validate.measure` has before
its step ``STEP`` (same model, rules, optimizer groups and data law), the mean gradients of independent fresh batches.
Their pairwise cosine is the coherent share of one batch's gradient (mean square), and their pairwise inner product
per entry an unbiased estimate of the coherent mean's mean square, whatever the noise.

usage: part1_diagnostic.py <sgd|adam> <batch> [draws]"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tensor_engine import validate
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.solve import derive_for
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer

ROWS = ("W_down", "W_up", "W_gate", "W_shared_up", "W_shared_down", "unembed")
RATIOS, SEQ, SEEDS, STEP, AXIS = (1, 2, 4, 8), 64, 6, 2, "experts"


def gradients(model, graph, shape, batch: int) -> dict[str, torch.Tensor]:
    inputs = validate._inputs(graph, shape, batch, SEQ)
    targets = torch.randint(0, validate._classes(graph, shape), (batch, SEQ))
    model.zero_grad()
    logits, _ = model(None, inputs=inputs)
    validate.mean_loss(graph, logits, targets, batch, shape.ratios).backward()
    return {key.rsplit("__", 1)[0]: p.grad.detach().double().clone() for key, p in model.params.items()
            if p.grad is not None}


def main(name: str, batch: int, draws: int) -> None:
    optimizer = {"sgd": SGD, "adam": ADAM}[name]
    graph = validate.at_measurement(moe_block("sqrt_softplus", shared_act="softplus"), MOE_BASE, {}, batch=batch,
                                    seq=SEQ)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    graph, rules = d.graph, validate._unrefused(parameterize(d, optimizer))
    found = {row: {ratio: [] for ratio in RATIOS} for row in ROWS}
    for ratio in RATIOS:
        shape = Shape(MOE_BASE, validate._ratios(AXIS, ratio), {})
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape)
            opt = EngineOptimizer(_measuring_param_groups(model, 1e-3, validate.BASE_EPS / SEQ, optimizer=optimizer,
                                                          base_weight_decay=None, base_betas=DEFAULT_BETAS))
            for _ in range(STEP - 1):       # the unmeasured updates, as `validate.measure` takes them
                inputs = validate._inputs(graph, shape, batch, SEQ)
                targets = torch.randint(0, validate._classes(graph, shape), (batch, SEQ))
                opt.zero_grad()
                logits, _ = model(None, inputs=inputs)
                validate.mean_loss(graph, logits, targets, batch, shape.ratios).backward()
                opt.step()
            grads = [gradients(model, graph, shape, batch) for _ in range(draws)]
            for row in ROWS:
                pairs = list(itertools.combinations([g[row] for g in grads], 2))
                cross = float(np.mean([(a * b).mean().item() for a, b in pairs]))
                total = float(np.mean([g[row].pow(2).mean().item() for g in grads]))
                found[row][ratio].append((cross, total))
    out = {}
    print(f"{name} batch {batch} seq {SEQ} step {STEP}: {draws} fresh batches per seed, {SEEDS} seeds, ratios {RATIOS}")
    print("row              ratio  coherent share   | slopes along experts: total RMS, coherent RMS (+- jackknife se)")
    for row in ROWS:
        cross = np.array([[c for c, _ in found[row][r]] for r in RATIOS])      # (ratio, seed)
        total = np.array([[t for _, t in found[row][r]] for r in RATIOS])
        shares = cross.mean(1) / total.mean(1)

        def slope(values) -> float:        # an RMS slope from seed-mean mean squares
            means = values.mean(1)
            return float(np.polyfit(np.log(RATIOS), np.log(means), 1)[0] / 2) if (means > 0).all() else float("nan")

        def jackknife(values) -> float:
            drops = np.array([slope(np.delete(values, s, axis=1)) for s in range(SEEDS)])
            return float(np.sqrt((SEEDS - 1) / SEEDS * ((drops - drops.mean()) ** 2).sum()))
        out[row] = dict(shares=shares.tolist(), total_slope=slope(total), total_se=jackknife(total),
                        coherent_slope=slope(cross), coherent_se=jackknife(cross))
        print(f"{row:16s} " + " ".join(f"{s:+.3f}" for s in shares)
              + f"  | total {out[row]['total_slope']:+.3f} +- {out[row]['total_se']:.3f}"
              + f"  coherent {out[row]['coherent_slope']:+.3f} +- {out[row]['coherent_se']:.3f}")
    Path(__file__).with_name(f"part1_diagnostic_{name}_b{batch}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2)

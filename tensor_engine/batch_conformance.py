"""Executed conformance along batch: under the emitted factors a run over fixed data moves each parameter the same
distance at every batch size (`sde.ISO_HORIZON`), measured on a model trained by the shipped groups and optimizer."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import torch

from .errors import UnsupportedMeasurementError
from .graph import Graph
from .objectives import law as objective_law
from .parameterization import Rule, parameterize
from .sde import TrainingScale, parameter_schedules, sums_batch
from .solve import derive_for
from .torch_bridge import param_groups
from .torch_model import AxisRatios, GraphModel, Shape
from .torch_optim import EngineOptimizer
from .validate import Check, _inputs, fit, mean_loss


def batch_conformance(graph: Graph, optimizer, training: TrainingScale, *, base: Mapping[str, int], base_lr: float,
                      base_eps: float, base_betas: tuple[float, float], base_depth: Mapping[str, int] | None = None,
                      ratios: Sequence[int] = (1, 2, 4), batch: int = 1, steps: int = 64, seeds: int = 3,
                      seed_offset: int = 0,
                      edit_rules: Callable[[dict[str, Rule]], dict[str, Rule]] | None = None) -> list[Check]:
    """Each stepped parameter's displacement slope along batch over fixed data, against its Delta exponent.

    Args:
        ratios: Batch sizes over ``batch``; every one reads the same examples in the same order.
        steps: The fewest optimizer steps, those of the largest batch: the finite-size bias falls as they grow.
        base_lr: Small enough that the run stays near the init, where a wrong lr exponent moves the slope one for one.
        edit_rules: Maps the emitted rules to the ones run (a planted wrong rule).

    Assumptions:
        Labels are drawn from a fixed random teacher (an independent init), so they are mostly noise: the mean gradient
        stays below the per-step noise at every batch. Only the lr's batch exponent is claimed: eps and betas run as
        emitted, but a wrong one need not move the displacement.
    """
    if training.mean_gradient.get("batch") or training.token_noise.get("batch"):
        raise UnsupportedMeasurementError("a fixed task keeps its mean gradient and per-example noise at every batch: "
                                          "this training scale moves them along batch")
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    graph = d.graph
    if (len(graph.loss_inputs) != 1 or objective_law(graph, graph.loss_inputs[0]) != "cross_entropy"
            or sums_batch(graph)):
        raise UnsupportedMeasurementError("the teacher labels one batch-mean cross-entropy loss")
    schedules = parameter_schedules(d, optimizer, training)
    rules = parameterize(d, optimizer, training=training)
    if edit_rules is not None:
        rules = edit_rules(rules)
    shape = Shape(dict(base), AxisRatios({}), dict(base_depth or {}))
    batches = [batch * r for r in ratios]
    unit = math.lcm(*batches)
    examples = unit * math.ceil(steps * max(batches) / unit)
    moved: list[dict[str, list[float]]] = [{} for _ in batches]     # per batch, each parameter's mean square per seed
    for seed in range(seed_offset, seed_offset + seeds):
        torch.manual_seed(seed)
        model, teacher = (GraphModel(graph, d, rules, shape) for _ in range(2))
        inputs = _inputs(graph, shape, examples, 1)
        with torch.no_grad():
            (logits,), _ = teacher(None, inputs=inputs)
            targets = torch.distributions.Categorical(logits=logits).sample()
        start = {key: value.clone() for key, value in model.state_dict().items()}
        for size, ratio, found in zip(batches, ratios, moved):
            model.load_state_dict(start)
            stepper = EngineOptimizer(param_groups(
                model.params, rules, AxisRatios({"batch": float(ratio)}), base_lr, base_eps, base_betas=base_betas,
                optimizer=optimizer, graph=graph, engine_name=lambda key: key.rsplit("__", 1)[0]))
            for at in range(0, examples, size):
                stepper.zero_grad()
                logits, _ = model(None, inputs={name: x[at:at + size] for name, x in inputs.items()})
                mean_loss(graph, logits, targets[at:at + size], size).backward()
                stepper.step()
            copies: dict[str, list[float]] = {}
            for key, p in model.params.items():
                name = key.rsplit("__", 1)[0]
                if name in schedules:
                    copies.setdefault(name, []).append((p.detach() - start[f"params.{key}"]).pow(2).mean().item())
            for name, squares in copies.items():
                found.setdefault(name, []).append(float(np.mean(squares)))
    x = np.log(np.array(ratios, dtype=float))
    checks = []
    for name, schedule in schedules.items():
        slope = fit(x, [found[name] for found in moved], 2, varying=False)
        checks.append(Check("displacement", name, float(schedule.exposure.seen(training.displacement).get("batch")),
                            slope.slope, slope.se, seeds, stated=(*d.stated, *schedule.assumes)))
    return checks

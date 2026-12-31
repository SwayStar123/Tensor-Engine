"""Executed conformance along batch: under the emitted factors a run over fixed data moves each parameter the same
distance at every batch size (`sde.ISO_HORIZON`), measured on a model trained by the shipped groups and optimizer."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from .errors import UnsupportedMeasurementError
from .objectives import law as objective_law
from .parameterization import Rule
from .sde import TrainingScale, parameter_schedules, sums_batch
from .solve import Derivation
from .torch_bridge import param_groups
from .torch_model import AxisRatios, GraphModel, Shape
from .torch_optim import EngineOptimizer
from .validate import Check, _inputs, fit, mean_loss

# The operating point `BATCH_ALLOWANCE` is calibrated at: batch sizes BATCH * RATIOS over the same examples, STEPS
# optimizer steps at the largest (the finite-size bias falls with them). Calibrated on held-out seeds of a bias-free
# 32-32-8 ReLU MLP under SGD and Adam; the bias of another graph is not bounded by it (more classes read larger).
RATIOS = (1, 2, 4)
BATCH = 1
STEPS = 64
BATCH_ALLOWANCE = 0.15
# A step moving the logits' RMS beyond softmax's unit scale leaves the region where one gradient describes it, so the
# run is no discretisation of the iso-horizon limit.
STEP_LOGIT_CHANGE = 1.0


def batch_conformance(derivation: Derivation, rules: Mapping[str, Rule], optimizer, training: TrainingScale, *,
                      base: Mapping[str, int], base_lr: float, base_eps: float, base_betas: tuple[float, float],
                      base_depth: Mapping[str, int] | None = None, seeds: int = 4, seed_offset: int = 0) -> list[Check]:
    """Each stepped parameter's displacement slope along batch over fixed data, against ``training``'s Delta exponent
    at its exposure (`sde.ISO_HORIZON`), to be gated at `BATCH_ALLOWANCE`.

    Args:
        rules: `parameterize(derivation, optimizer, training=training)`'s, as they are to be checked.

    Raises:
        UnsupportedMeasurementError: a training scale or loss the fixed task cannot realise, or a run whose steps
            leave `STEP_LOGIT_CHANGE`, non-finite ones included (lower ``base_lr``).

    Assumptions:
        Labels are drawn from a fixed random teacher (an independent init), so they are mostly noise: the mean gradient
        stays below the per-step noise at every batch. Claimed for the lr along batch only: eps, betas, weight decay and
        duration are not checked.
    """
    if training.mean_gradient.get("batch") or training.token_noise.get("batch"):
        raise UnsupportedMeasurementError("a fixed task keeps its mean gradient and per-example noise at every batch: "
                                          "this training scale moves them along batch")
    graph = derivation.graph
    if (len(graph.loss_inputs) != 1 or objective_law(graph, graph.loss_inputs[0]) != "cross_entropy"
            or sums_batch(graph)):
        raise UnsupportedMeasurementError("the teacher labels one batch-mean cross-entropy loss")
    schedules = parameter_schedules(derivation, optimizer, training)
    shape = Shape(dict(base), AxisRatios({}), dict(base_depth or {}))
    batches = [BATCH * r for r in RATIOS]
    examples = max(batches) * STEPS
    moved: list[dict[str, list[float]]] = [{} for _ in batches]     # per batch, each parameter's mean square per seed
    for seed in range(seed_offset, seed_offset + seeds):
        torch.manual_seed(seed)
        model, teacher = (GraphModel(graph, derivation, rules, shape) for _ in range(2))
        inputs = _inputs(graph, shape, examples, 1)
        with torch.no_grad():
            (logits,), _ = teacher(None, inputs=inputs)
            targets = torch.distributions.Categorical(logits=logits).sample()
        start = {key: value.clone() for key, value in model.state_dict().items()}
        for size, ratio, found in zip(batches, RATIOS, moved):
            model.load_state_dict(start)
            stepper = EngineOptimizer(param_groups(
                model.params, rules, AxisRatios({"batch": float(ratio)}), base_lr, base_eps, base_betas=base_betas,
                optimizer=optimizer, graph=graph, engine_name=lambda key: key.rsplit("__", 1)[0]))
            for at in range(0, examples, size):
                batch = {name: x[at:at + size] for name, x in inputs.items()}
                stepper.zero_grad()
                logits, _ = model(None, inputs=batch)
                mean_loss(graph, logits, targets[at:at + size], size).backward()
                stepper.step()
                with torch.no_grad():
                    after, _ = model(None, inputs=batch)
                change = (after[0] - logits[0]).pow(2).mean().sqrt().item()
                if not change <= STEP_LOGIT_CHANGE:     # NaN and infinity included
                    raise UnsupportedMeasurementError(
                        f"a step at batch {size} moved the logits' RMS by {change:.3g}, beyond {STEP_LOGIT_CHANGE:g}: "
                        "lower base_lr")
            copies: dict[str, list[float]] = {}
            for key, p in model.params.items():
                name = key.rsplit("__", 1)[0]
                if name in schedules:
                    copies.setdefault(name, []).append((p.detach() - start[f"params.{key}"]).pow(2).mean().item())
            for name, squares in copies.items():
                found.setdefault(name, []).append(float(np.mean(squares)))
    x = np.log(np.array(RATIOS, dtype=float))
    checks = []
    for name, schedule in schedules.items():
        slope = fit(x, [found[name] for found in moved], 2, varying=False)
        checks.append(Check("displacement", name, float(schedule.exposure.seen(training.displacement).get("batch")),
                            slope.slope, slope.se, seeds, stated=(*derivation.stated, *schedule.assumes)))
    return checks

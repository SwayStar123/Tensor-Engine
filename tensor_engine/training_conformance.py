"""Executed conformance along batch and tokens: under the emitted factors a noise-only run moves each parameter the
distance `sde.ISO_HORIZON` derives (`TrainingScale.displacement`) and decays its init over a fixed normalised time,
measured on a model trained by the shipped groups and optimizer. Batch moves the batch size over fixed data; tokens
moves the data at a fixed batch size."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch

from . import rule_memo
from .errors import UnsupportedMeasurementError
from .objectives import law as objective_law
from .parameterization import Rule
from .sde import TrainingScale, parameter_schedules, sums_batch
from .solve import Derivation
from .torch_bridge import param_groups
from .torch_model import AxisRatios, GraphModel, Shape
from .torch_optim import EngineOptimizer
from .validate import Check, _inputs, fit, mean_loss


@dataclass(frozen=True)
class OperatingPoint:
    """Where an axis's allowance is calibrated: the batch size and steps at ratio 1 (batch: at the largest ratio, over
    the same examples), each of ``RATIOS``' exponents of the batch size and the examples, and the seeds."""
    batch: int
    steps: int
    batch_power: int
    data_power: int
    seeds: int
    allowance: float


RATIOS = (1, 2, 4)
# Calibrated on held-out seeds of a bias-free 128-128-32 ReLU MLP under SGD (base lr 1e-3) and Adam (3e-4), each with
# decay horizon lr wd K = 1/4 at ratio 1; the bias of another graph is not bounded by it. Along tokens the null bias
# falls with the batch's examples per step (Adam's second moment over heavy-tailed steps) and rises with lr (the fixed
# task's restoring force, which the iso-horizon family scales away).
POINTS = {"batch": OperatingPoint(1, 64, 1, 0, 4, 0.15), "tokens": OperatingPoint(16, 64, 0, 1, 6, 0.15)}
# A step moving the logits' RMS beyond softmax's unit scale leaves the region where one gradient describes it, so the
# run is no discretisation of the iso-horizon limit.
STEP_LOGIT_CHANGE = 1.0


def training_conformance(derivation: Derivation, rules: Mapping[str, Rule], optimizer, training: TrainingScale,
                         axis: str, *, base: Mapping[str, int], base_lr: float, base_eps: float,
                         base_betas: tuple[float, float], base_weight_decay: float | None = None,
                         base_depth: Mapping[str, int] | None = None, seeds: int | None = None,
                         seed_offset: int = 0) -> list[Check]:
    """Each stepped parameter's displacement slope along ``axis`` ("batch" or "tokens", at its `POINTS` entry) against
    ``training``'s Delta exponent at its exposure (`sde.ISO_HORIZON`), and, under ``base_weight_decay``, the lost share
    of each nonzero init off a manifold against a fixed decay horizon (`sde.ISO_HORIZON`), where Delta does not move
    along ``axis``; a dropped decay rule is never passed (failing, or unresolved where underpowered). To be gated at
    that point's allowance.

    Args:
        rules: `parameterize(derivation, optimizer, training=training)`'s, as they are to be checked.

    Raises:
        UnsupportedMeasurementError: a training scale or loss the noise-only task cannot realise, or a run whose steps
            leave `STEP_LOGIT_CHANGE`, non-finite ones included (lower ``base_lr``).

    Assumptions:
        The targets are the model's own init softmax plus a centred Gaussian of a sampled label's covariance, so the
        mean gradient is zero at init, the innovations are Gaussian (`sde.Innovations`) and the displacement is the step
        noise's diffusion, which carries Delta in a noise-dominated run (a mean-dominated scale is refused). The
        displacement is read orthogonal to the init, which decay shrinks. Claimed for lr, decoupled weight decay and
        a beta clock that sets the step's gain (heavy ball's); an EMA's clocks (unit gain, `sde_step_diffusion`) and
        eps are not checked.
    """
    point = POINTS[axis]
    seeds = point.seeds if seeds is None else seeds
    if training.token_noise.get(axis):
        raise UnsupportedMeasurementError(f"a fixed task keeps its per-example noise along {axis}: this training "
                                          "scale moves it")
    graph = derivation.graph
    if (len(graph.loss_inputs) != 1 or objective_law(graph, graph.loss_inputs[0]) != "cross_entropy"
            or sums_batch(graph)):
        raise UnsupportedMeasurementError("the labels sample one batch-mean cross-entropy loss")
    if training.mean_noise_ratio is None or not training.mean_noise_ratio < 1:
        raise UnsupportedMeasurementError("a noise-only run realises a noise-dominated scale (mean_noise_ratio < 1): "
                                          "a mean-dominated one moves the parameters by its drift")
    schedules = parameter_schedules(derivation, optimizer, training)
    decayed = set()
    if base_weight_decay is not None:
        for name in schedules:
            r = derivation.params[name]
            if schedules[name].exposure.seen(training.displacement).get(axis):
                raise UnsupportedMeasurementError(f"{name}: Delta moves along {axis}, so its decay trades Delta "
                                                  "against the init's size and has no fixed horizon to gate")
            if optimizer.gradient_coupled_l2_for(r.param, r.geometry):
                raise UnsupportedMeasurementError(f"{name}: a decay coupled into the gradient has no decay row")
            if optimizer.manifold_for(r.param, r.geometry) is None and r.sigma is not None:
                decayed.add(name)
    shape = Shape(dict(base), AxisRatios({}), dict(base_depth or {}))
    largest = max(RATIOS) ** point.batch_power
    sizes = [point.batch * r ** point.batch_power for r in RATIOS]
    examples = [point.batch * point.steps * largest * r ** point.data_power for r in RATIOS]
    moved: list[dict[str, list[tuple[float, float]]]] = [{} for _ in RATIOS]     # per ratio, per seed: `_parts`
    with rule_memo.scope():     # the graph is fixed: each step's loss seed is derived once
        for seed in range(seed_offset, seed_offset + seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, derivation, rules, shape)
            inputs = _inputs(graph, shape, max(examples), 1)
            with torch.no_grad():
                (logits,), _ = model(None, inputs=inputs)
                p = logits.softmax(-1)
                noise = p.sqrt() * torch.randn_like(p)
                targets = p + noise - p * noise.sum(-1, keepdim=True)  # less a Gaussian of covariance diag(p) - p p^T
            start = {key: value.clone() for key, value in model.state_dict().items()}
            for size, count, ratio, found in zip(sizes, examples, RATIOS, moved):
                model.load_state_dict(start)
                stepper = EngineOptimizer(param_groups(
                    model.params, rules, AxisRatios({axis: float(ratio)}), base_lr, base_eps, base_betas=base_betas,
                    base_weight_decay=base_weight_decay, optimizer=optimizer, graph=graph,
                    engine_name=lambda key: key.rsplit("__", 1)[0]))
                for at in range(0, count, size):
                    _step(model, stepper, graph, {name: x[at:at + size] for name, x in inputs.items()},
                          targets[at:at + size], f"{axis} ratio {ratio}")
                parts: dict[str, list[tuple[float, float]]] = {}
                for key, value in model.params.items():
                    if (name := key.rsplit("__", 1)[0]) in schedules:
                        parts.setdefault(name, []).append(_parts(value.detach(), start[f"params.{key}"]))
                for name, copies in parts.items():
                    found.setdefault(name, []).append(tuple(np.mean(copies, axis=0)))
    x = np.log(np.array(RATIOS, dtype=float))
    checks = []
    for name, schedule in schedules.items():
        stated = (*derivation.stated, *schedule.assumes)
        residual, lost = ([[part[i] for part in found[name]] for found in moved] for i in (0, 1))
        slope = fit(x, residual, 2, varying=False)
        checks.append(Check("displacement", name, float(schedule.exposure.seen(training.displacement).get(axis)),
                            slope.slope, slope.se, seeds, stated=stated))
        if name in decayed:
            slope = fit(x, lost, 1, varying=False)     # `ISO_HORIZON`'s decay is fixed in normalised time
            checks.append(Check("decay", name, 0.0, slope.slope, slope.se, seeds, stated=stated))
    return checks


def _parts(now: torch.Tensor, init: torch.Tensor) -> tuple[float, float]:
    """The mean square of ``now`` less its projection on ``init`` (the diffusion), and the share of ``init`` lost (the
    decay; 0 for a zero init)."""
    kept = float((now * init).sum() / init.pow(2).sum()) if init.any() else 0.0
    return (now - kept * init).pow(2).mean().item(), 1 - kept

def _step(model: GraphModel, stepper: EngineOptimizer, graph, batch: dict, targets: torch.Tensor, at: str) -> None:
    """One optimizer step on ``batch``, refused where it moves the batch's logits' RMS beyond `STEP_LOGIT_CHANGE`."""
    stepper.zero_grad()
    logits, _ = model(None, inputs=batch)
    mean_loss(graph, logits, targets, len(targets)).backward()
    stepper.step()
    with torch.no_grad():
        after, _ = model(None, inputs=batch)
    change = (after[0] - logits[0]).pow(2).mean().sqrt().item()
    if not change <= STEP_LOGIT_CHANGE:     # NaN and infinity included
        raise UnsupportedMeasurementError(f"a step at {at} moved the logits' RMS by {change:.3g}, beyond "
                                          f"{STEP_LOGIT_CHANGE:g}: lower base_lr")

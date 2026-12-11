"""Measure routed score-gradient alignment against coordinate-shuffle nulls on the traced EngineOptimizer path."""
from __future__ import annotations

import argparse
import functools
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, MUON, Assumptions, EngineOptimizer, derive_for, parameterize, trace
from tensor_engine.assumptions import TAIL_CHANCE, TAIL_SHORTFALL
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.route import Route, route
from tensor_engine.sde import Undetermined

OPTIMIZERS = tuple(o.with_settings(momentum=0.0) for o in (ADAM, MUON))     # momentum-free steps, derived for as run
SEQ = 8             # tokens per sequence; the batch sets the per-step count P = batch x SEQ (`tail_batch`)
PROBE_BATCH = 2     # the batch of the trace `tail_batch` reads the selection tails' counts from
RAY = ("width", "experts")     # the measured builds move both together


class RoutedBlock(nn.Module):
    """A dense-execution top-k MoE block whose diagnostic tensors do not affect its traced forward."""

    def __init__(self, width: int, experts: int, top: int = 2, vocab: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.norm = nn.RMSNorm(width)
        self.router = nn.Linear(width, experts, bias=False)
        self.gate = nn.Parameter(torch.empty(experts, width, width))
        self.up = nn.Parameter(torch.empty(experts, width, width))
        self.down = nn.Parameter(torch.empty(experts, width, width))
        self.head = nn.Linear(width, vocab, bias=False)
        self.top = top
        self.diagnostics = False
        for weight in (self.gate, self.up, self.down):
            nn.init.normal_(weight, std=width ** -0.5)

    def forward(self, token_ids):
        x = self.norm(self.embed(token_ids))
        scores = torch.sigmoid(self.router(x))
        hidden = F.silu(grouped_linear(x, self.gate)) * grouped_linear(x, self.up)
        values = grouped_linear(hidden, self.down, batched=True)
        routed = route(scores, values, self.top, normalize=True)
        if self.diagnostics:
            scores.retain_grad()
            routed.retain_grad()
            self.saved = scores, values, routed
        return self.head(x + routed)


@dataclass(frozen=True)
class Measurement:
    width: int
    seed: int
    score_rms: float
    shuffled_rms: float
    control_rms: float
    control_shuffled_rms: float
    null_numerators: tuple[float, ...]
    null_denominators: tuple[float, ...]
    control_null_numerators: tuple[float, ...]
    control_null_denominators: tuple[float, ...]
    router_change: float

    @property
    def excess(self):
        return self.score_rms / self.shuffled_rms

    @property
    def control_excess(self):
        return self.control_rms / self.control_shuffled_rms


@dataclass(frozen=True)
class NullCalibration:
    interval: tuple[float, float]
    endpoint_confidence: tuple[tuple[float, float], tuple[float, float]]
    slopes: tuple[float, ...]

    @property
    def tail_probability_standard_error(self):
        return (0.025 * 0.975 / len(self.slopes)) ** 0.5


@functools.cache
def _traced(batch: int = PROBE_BATCH):
    """The block traced at the run's per-step shape (``batch`` x `SEQ`), so its selection counts are the run's."""
    # based on the measured experts = width ray: the router's init_std envelope moves jointly only along it (`joint`)
    return trace(lambda width, experts: RoutedBlock(width, experts), lambda m: (torch.randint(0, 32, (batch, SEQ)),),
                 None, {"token_ids": "BT"}, axes={"width": (8, 16), "experts": (8, 16)})


def _score_sums(model: RoutedBlock, generator: torch.Generator, null_ensembles=512, denominator_shuffles=16):
    scores, values, routed = model.saved
    index = scores.detach().topk(model.top, dim=-1).indices
    chosen_scores = scores.detach().gather(-1, index)
    chosen_values = values.detach().gather(
        -2, index.unsqueeze(-1).expand(*index.shape, values.shape[-1]))
    weights = chosen_scores / chosen_scores.sum(-1, keepdim=True)
    center = (weights.unsqueeze(-1) * chosen_values).sum(-2, keepdim=True)
    differences = chosen_values - center
    output_gradient = routed.grad.detach()
    normalizer = chosen_scores.sum(-1, keepdim=True)
    measured = scores.grad.detach().gather(-1, index)
    reconstructed = (differences * output_gradient.unsqueeze(-2)).sum(-1) / normalizer
    if not torch.allclose(measured, reconstructed, rtol=2e-4, atol=1e-8):
        raise RuntimeError("route score VJP does not match the measured autograd gradient")
    measured_sum = measured * normalizer
    control = differences.square().sum(-1)

    def rms(x):
        return x.square().mean().sqrt().item()

    nulls, control_nulls = [], []
    shuffle_count = denominator_shuffles + null_ensembles * (denominator_shuffles + 1)
    for start in range(0, shuffle_count, 128):
        count = min(128, shuffle_count - start)
        permutations = torch.rand((count, *differences.shape), generator=generator,
                                  device=differences.device).argsort(-1)
        shuffled = differences.unsqueeze(0).expand_as(permutations).gather(-1, permutations)
        aligned = (shuffled * output_gradient.unsqueeze(0).unsqueeze(-2)).sum(-1)
        control_aligned = (differences.unsqueeze(0) * shuffled).sum(-1)
        nulls.extend(aligned.square().flatten(1).mean(1).sqrt().tolist())
        control_nulls.extend(control_aligned.square().flatten(1).mean(1).sqrt().tolist())

    def split_ensembles(samples):
        shuffled_rms = float(np.mean(samples[:denominator_shuffles]))
        ensembles = np.asarray(samples[denominator_shuffles:]).reshape(null_ensembles, denominator_shuffles + 1)
        return shuffled_rms, tuple(ensembles[:, 0]), tuple(ensembles[:, 1:].mean(1))

    shuffled_rms, null_numerators, null_denominators = split_ensembles(nulls)
    control_shuffled_rms, control_null_numerators, control_null_denominators = split_ensembles(control_nulls)
    return (rms(measured_sum), shuffled_rms, rms(control), control_shuffled_rms,
            null_numerators, null_denominators, control_null_numerators, control_null_denominators)


@functools.cache
def derivation(optimizer, gradient_scale="training", batch: int = PROBE_BATCH):
    return derive_for(_traced(batch).graph, optimizer, Assumptions(gradient_scale=gradient_scale))


@functools.cache
def _rules(optimizer, batch: int = PROBE_BATCH):
    return parameterize(derivation(optimizer, batch=batch), optimizer)


def tail_batch(widths, steps: int) -> int:
    """The least batch whose per-step count puts every build of the experts = width ray at ``widths`` (and the base
    build, the reference) inside each routed rule's selection tail (`route.SelectionTail`) over a run of ``steps``
    optimizer steps: c - c/P >= (2 / delta^2) ln(N T / eta), with c = P k / N, P and N at the build from the probe
    trace's counts and orders (c and P scale with the batch) and delta, eta the engine's (`LIMITING_MEMBER_TAIL`)."""
    tails = {p.tail for optimizer in OPTIMIZERS for rule in _rules(optimizer).values() for p in rule.past_crossover
             if p.tail is not None}
    if not tails:
        raise ValueError("no routed rule rests on a selection tail")
    base = _traced().bases
    gain = 2 / TAIL_SHORTFALL ** 2

    def at(count, width) -> float:      # a count at the build of ``width`` (the ray's axes move, the batch is held)
        value, orders = count
        if value is None:
            raise ValueError("a selection tail's base count is unrecorded")
        ratios = {axis: Fraction(width, base[axis]) for axis in RAY}
        return float(value) * math.prod(float(ratios.get(axis, 1)) ** float(order) for axis, order in orders)

    def needed(tail, width) -> int:     # the least batch with c (1 - 1/P) >= gain ln(N T / eta) at ``width``
        per_batch = at(tail.selected, width) / PROBE_BATCH, at(tail.positions, width) / PROBE_BATCH
        bound = float(gain) * math.log(at(tail.members, width) * steps / float(TAIL_CHANCE))
        batch = 1
        while per_batch[0] * batch * (1 - 1 / (per_batch[1] * batch)) < bound:
            batch += 1
        return batch
    return max(needed(tail, width) for tail in tails for width in {base["width"], *widths})


def derived_alignment_gap(optimizer):
    """The derived router-score gradient's exponent on the experts = width ray under the aligned (training) reading
    over the independent (init) one, which the coordinate shuffle realises: a fully aligned sum's excess slope."""
    (op,) = [op for op in _traced().graph.ops if op.kind == Route.kind]
    scores = op.inputs[0].name
    ray = dict.fromkeys(RAY, Fraction(1))
    aligned, independent = (derivation(optimizer, scale).exponent_at("grad", scores, ray)
                            for scale in ("training", "init"))
    for value in (aligned, independent):
        if isinstance(value, Undetermined):
            return value
    return aligned - independent


def measure(width: int, seed: int, optimizer, backward_steps: int, batch: int) -> Measurement:
    """Train one joint-ray model and measure the last step's score VJP against its shuffled-coordinate null."""
    if backward_steps < 1:
        raise ValueError(f"backward_steps must be positive, got {backward_steps}")
    torch.manual_seed(1729)
    traced = _traced(batch)
    rules = _rules(optimizer, batch)
    torch.manual_seed(seed)
    model = RoutedBlock(width, width)
    shape = {"width": width, "experts": width}
    traced.init_(model, rules, shape)
    steps = backward_steps - 1      # the optimizer steps before the measured backward, at every width
    groups = traced.param_groups(model, rules, shape, 2e-2, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99),
                                 reference=traced.bases, base_steps=(steps, steps))
    engine = EngineOptimizer(groups)
    router_before = model.router.weight.detach().clone()
    generator = torch.Generator().manual_seed(10_000 + seed)
    for step in range(backward_steps):
        engine.zero_grad()
        x = torch.randint(0, 32, (batch, SEQ), generator=generator)
        target = torch.randint(0, 32, (batch, SEQ), generator=generator)
        model.diagnostics = step == backward_steps - 1
        loss = F.cross_entropy(model(x).flatten(0, 1), target.flatten())
        loss.backward()
        if step + 1 < backward_steps:
            engine.step()
    optimizer_seed = sum((index + 1) * ord(character) for index, character in enumerate(optimizer.name))
    shuffle_generator = torch.Generator().manual_seed(1_000_000 + 10_000 * seed + 100 * width + optimizer_seed)
    statistics = _score_sums(model, shuffle_generator)
    router_change = (model.router.weight.detach() - router_before).norm().item()
    return Measurement(width, seed, *statistics, router_change)


def slope(measurements: list[Measurement], field: str) -> float:
    """Log-log slope of seed-geometric means across widths."""
    widths = sorted({m.width for m in measurements})
    values = [np.exp(np.mean([np.log(getattr(m, field)) for m in measurements if m.width == width]))
              for width in widths]
    return float(np.polyfit(np.log(widths), np.log(values), 1)[0])


def calibrate_null_contrast(measurements: list[Measurement], control: bool = False) -> NullCalibration:
    """Calibrate the contrast with same-estimator null ensembles and endpoint uncertainty."""
    widths = sorted({m.width for m in measurements})
    numerator_field = "control_null_numerators" if control else "null_numerators"
    denominator_field = "control_null_denominators" if control else "null_denominators"
    slopes = []
    for index in range(len(getattr(measurements[0], numerator_field))):
        values = [np.exp(np.mean([
            np.log(getattr(m, numerator_field)[index] / getattr(m, denominator_field)[index])
            for m in measurements if m.width == width])) for width in widths]
        slopes.append(np.polyfit(np.log(widths), np.log(values), 1)[0])
    ordered = np.sort(slopes)
    interval = tuple(map(float, np.quantile(ordered, (0.025, 0.975))))
    endpoint_confidence = []
    for probability in (0.025, 0.975):
        ranks = binom.ppf((0.025, 0.975), len(ordered), probability).astype(int)
        ranks = np.clip(ranks, 0, len(ordered) - 1)
        endpoint_confidence.append((float(ordered[ranks[0]]), float(ordered[ranks[1]])))
    return NullCalibration(interval, tuple(endpoint_confidence), tuple(map(float, slopes)))


def run(widths=(8, 12, 16, 24), seeds=(0, 1, 2), backward_steps=8, batch: int | None = None):
    """Each optimizer's measurements; ``batch`` defaults to `tail_batch`'s, so every build's eps is the engine's."""
    batch = tail_batch(widths, backward_steps - 1) if batch is None else batch
    print(f"batch {batch} x {SEQ} tokens per step")
    results = {}
    for optimizer in OPTIMIZERS:
        measured = [measure(width, seed, optimizer, backward_steps, batch) for width in widths for seed in seeds]
        results[optimizer.name] = measured
        calibration = calibrate_null_contrast(measured)
        control_calibration = calibrate_null_contrast(measured, control=True)
        interval = calibration.interval
        gap = derived_alignment_gap(optimizer)
        prediction = str(gap) if isinstance(gap, Undetermined) else f"{float(gap):+.3f}"
        print(f"{optimizer.name}: aligned gap {prediction}, "
              f"score {slope(measured, 'score_rms'):+.3f}, "
              f"shuffle {slope(measured, 'shuffled_rms'):+.3f}, excess {slope(measured, 'excess'):+.3f}, "
              f"null 95% [{interval[0]:+.3f}, {interval[1]:+.3f}] "
              f"(endpoint 95% CIs [{calibration.endpoint_confidence[0][0]:+.3f}, "
              f"{calibration.endpoint_confidence[0][1]:+.3f}] and "
              f"[{calibration.endpoint_confidence[1][0]:+.3f}, "
              f"{calibration.endpoint_confidence[1][1]:+.3f}]; tail MC SE "
              f"{100 * calibration.tail_probability_standard_error:.1f} pp), "
              f"positive-control excess {slope(measured, 'control_excess'):+.3f}, "
              f"control null 95% [{control_calibration.interval[0]:+.3f}, "
              f"{control_calibration.interval[1]:+.3f}] "
              f"(upper endpoint 95% CI [{control_calibration.endpoint_confidence[1][0]:+.3f}, "
              f"{control_calibration.endpoint_confidence[1][1]:+.3f}])")
        for width in widths:
            xs = [m.excess for m in measured if m.width == width]
            print(f"  width {width:3d}: excess {np.mean(xs):.3f} +/- {np.std(xs):.3f}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", default="8,12,16,24")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--backward-steps", type=int, default=8)
    parser.add_argument("--batch", type=int, default=None, help="default: the least inside the selection tail")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(tuple(map(int, args.widths.split(","))), tuple(map(int, args.seeds.split(","))), args.backward_steps, args.batch)


if __name__ == "__main__":
    main()

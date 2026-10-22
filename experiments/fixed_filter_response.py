"""Calibrated estimators and the shipped-path batch-response measurement."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import nn

from experiments.two_moment_protocol import shipped_model
from tensor_engine import ADAM, LION, MUON, TrainingScale, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.torch_optim import EngineOptimizer

BATCHES = (4, 8, 16, 32)
HAC_LAG = 64
MEASUREMENT_SEEDS = (1701, 1702, 1703)
HELD_OUT_SEEDS = (2701, 2702, 2703)


class SmallModel(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.input = nn.Linear(3, width, bias=False)
        self.output = nn.Linear(width, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(torch.tanh(self.input(x)))


def _example(model: SmallModel) -> tuple[torch.Tensor]:
    return (torch.randn(2, 3),)


def rendered_configuration(batch: int, duration: int, optimizer=ADAM) -> list[dict[str, object]]:
    """Render exactly the scalar settings passed from ``parameterize`` to ``EngineOptimizer``."""
    traced = trace(SmallModel, _example, (4, 8), {"x": "BF"})
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer, training=TrainingScale.weak_force())
    model = SmallModel(4).double()
    traced.init_(model, rules, 4)
    ratios = {"batch": batch / BATCHES[-1], "tokens": 1.0}
    groups = traced.param_groups(model, rules, 4, 1e-2, 1e-8, optimizer=optimizer, depths=ratios)
    keys = ("name", "lr", "eps", "betas", "weight_decay", "direction", "transform")
    return [{key: str(group[key]) if key == "transform" else group[key]
             for key in keys if key in group} for group in groups]


def split_skew(g1: torch.Tensor, g2: torch.Tensor, independent: torch.Tensor) -> torch.Tensor:
    """Mean numerator of the split-batch skew diagnostic."""
    if g1.shape != g2.shape or g1.shape != independent.shape or g1.ndim != 2:
        raise ValueError("g1, g2, and independent must have equal (repetition, coordinate) shapes")
    mean = (g1 + g2) / 2
    difference = (g1 - g2) / 2
    return (difference.square() * (mean - independent)).mean()


def normalized_split_skew(g1: torch.Tensor, g2: torch.Tensor, independent: torch.Tensor,
                          batch: int, token_sd: float = 1.0) -> torch.Tensor:
    """Return E[d²(m-m')]/s_B³: m=(g1+g2)/2, d=(g1-g2)/2, m' is independent, B=batch, s_B=token_sd/√B."""
    if batch < 2 or batch % 2:
        raise ValueError(f"batch {batch} must be a positive even integer")
    if token_sd <= 0:
        raise ValueError("token_sd must be positive")
    return split_skew(g1, g2, independent) / (token_sd / math.sqrt(batch)) ** 3


def integrated_covariance(samples: torch.Tensor, max_lag: int = HAC_LAG) -> torch.Tensor:
    """Biased autocovariances with a Bartlett window."""
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or samples.shape[0] < 3:
        raise ValueError("samples must have (at least three times, coordinates) shape")
    if not 0 <= max_lag < samples.shape[0]:
        raise ValueError("max_lag must be between zero and the number of times minus one")
    centred = samples - samples.mean(0)
    result = centred.square().mean(0)
    for lag in range(1, max_lag + 1):
        covariance = (centred[lag:] * centred[:-lag]).mean(0)
        result = result + 2 * (1 - lag / (max_lag + 1)) * covariance
    return result.mean()


def response(positive: torch.Tensor, negative: torch.Tensor, force: float) -> torch.Tensor:
    if positive.shape != negative.shape or positive.ndim != 2:
        raise ValueError("positive and negative updates must have equal (time, coordinate) shapes")
    if force <= 0:
        raise ValueError("force must be positive")
    return (positive.mean() - negative.mean()) / (2 * force)


def traced_projections(batch: int, seed: int,
                       token_batches: Sequence[torch.Tensor]) -> torch.Tensor:
    torch.manual_seed(seed)
    model = shipped_model(batch, 32, reference=(BATCHES[0], 32))

    def gradient(values: torch.Tensor) -> torch.Tensor:
        x = torch.ones(len(values), 3, dtype=torch.float64)
        (prediction,), _ = model(None, inputs={"x": x})
        target = prediction.detach() - values[:, None]
        model.zero_grad()
        (prediction,), _ = model(None, inputs={"x": x})
        (prediction - target).square().mean().backward()
        missing = [name for name, parameter in model.named_parameters() if parameter.grad is None]
        if missing:
            raise RuntimeError(f"backward produced no gradient for parameters {missing}")
        return torch.cat([parameter.grad.detach().flatten().clone() for parameter in model.parameters()])

    reference = gradient(torch.ones(1, dtype=torch.float64))
    scale = reference.norm()
    if not bool(torch.isfinite(scale)) or scale <= 0:
        raise RuntimeError("backward produced no nonzero token-gradient direction")
    direction = reference / scale
    return torch.stack([gradient(values) @ direction / scale for values in token_batches])


@dataclass(frozen=True)
class ProcessEstimate:
    response: float
    integrated_covariance: float


def measure_process(batch: int, acquire: Callable[[int, float], torch.Tensor], force: float,
                    max_lag: int = HAC_LAG) -> ProcessEstimate:
    positive = acquire(batch, force)
    negative = acquire(batch, -force)
    zero = acquire(batch, 0.0)
    return ProcessEstimate(float(response(positive, negative, force)),
                           float(integrated_covariance(zero, max_lag)))


def slopes(estimates: Sequence[ProcessEstimate], batches: Sequence[int] = BATCHES) -> torch.Tensor:
    if len(estimates) != len(batches):
        raise ValueError("estimates must contain exactly one point per batch")
    if len(batches) < 2:
        raise ValueError("batch grid must contain at least two distinct points")
    batch_values = torch.as_tensor(batches, dtype=torch.float64)
    if not torch.isfinite(batch_values).all() or (batch_values <= 0).any():
        raise ValueError("batch sizes must be finite and positive")
    if torch.unique(batch_values).numel() < 2:
        raise ValueError("batch grid must contain at least two distinct points")
    values = torch.tensor([[item.response, item.integrated_covariance] for item in estimates], dtype=torch.float64)
    if not torch.isfinite(values).all() or (values <= 0).any():
        raise ValueError("response and integrated covariance must be finite and positive")
    x = batch_values.log()
    design = torch.stack((torch.ones_like(x), x), dim=1)
    if int(torch.linalg.matrix_rank(design)) != design.shape[1]:
        raise ValueError("batch grid produces a rank-deficient slope regression")
    return (torch.linalg.pinv(design) @ values.log())[1]


def _data(batch: int, generator: torch.Generator, force: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(batch, 3, generator=generator, dtype=torch.float64)
    noise = torch.empty(batch, 1, dtype=torch.float64).exponential_(1, generator=generator) - 1
    target = torch.tanh(x[:, :1] - 0.5 * x[:, 1:2]) + 0.25 * noise + force
    return x, target


def _shipped_run(batch: int, duration: int, seed: int, force: float,
                 lag: int) -> tuple[torch.Tensor, float]:
    torch.manual_seed(seed)
    traced = trace(SmallModel, _example, (4, 8), {"x": "BF"})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM, training=TrainingScale.weak_force())
    model = SmallModel(4).double()
    ratios = {"batch": batch / BATCHES[-1], "tokens": 1.0}
    traced.init_(model, rules, 4, ratios)
    groups = traced.param_groups(model, rules, 4, 1e-2, 1e-8, ratios, optimizer=ADAM)
    optimizer = EngineOptimizer(groups)
    generator = torch.Generator().manual_seed(seed + 91_003)
    parameter = dict(model.named_parameters())["output.weight"]
    group = next(group for group in optimizer.param_groups if group["name"] == "output.weight")
    direction = parameter.detach().flatten().clone()
    direction = direction / direction.norm()
    updates = []
    for _ in range(duration // batch):
        before = [parameter.detach().clone() for parameter in model.parameters()]
        optimizer.zero_grad()
        x, target = _data(batch, generator, force)
        (model(x) - target).square().mean().backward()
        optimizer.step()
        delta = parameter.detach().flatten() - before[-1].flatten()
        updates.append(delta @ direction / group["lr"])
        with torch.no_grad():
            for current, saved in zip(model.parameters(), before):
                current.copy_(saved)
    series = torch.stack(updates)
    tail = series[len(series) // 2:]
    if lag >= len(tail):
        raise ValueError(f"HAC lag {lag} must be smaller than stationary tail length {len(tail)}")
    return tail[:, None], float(integrated_covariance(tail, lag))


def _shipped_skew(batch: int, duration: int, seed: int, repetitions: int) -> float:
    torch.manual_seed(seed)
    traced = trace(SmallModel, _example, (4, 8), {"x": "BF"})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM, training=TrainingScale.weak_force())
    model = SmallModel(4).double()
    ratios = {"batch": batch / BATCHES[-1], "tokens": 1.0}
    traced.init_(model, rules, 4, ratios)
    optimizer = EngineOptimizer(traced.param_groups(model, rules, 4, 1e-2, 1e-8, ratios, optimizer=ADAM))
    train = torch.Generator().manual_seed(seed + 31_337)
    for _ in range(duration // batch):
        optimizer.zero_grad()
        x, target = _data(batch, train)
        (model(x) - target).square().mean().backward()
        optimizer.step()
    direction = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
    direction = direction / direction.norm()
    generator = torch.Generator().manual_seed(seed + 710_021)
    arms = []
    for size in (batch // 2, batch // 2, batch):
        values = []
        for _ in range(repetitions):
            model.zero_grad()
            x, target = _data(size, generator)
            prediction = model(x)
            (prediction - target).square().mean().backward()
            gradient = torch.cat([parameter.grad.flatten() for parameter in model.parameters()])
            values.append(gradient @ direction)
        arms.append(torch.stack(values)[:, None])
    token_sd = float(torch.cat(arms).std() * math.sqrt(batch))
    return float(normalized_split_skew(*arms, batch, token_sd))


def _scalar_skew_calibration(batch: int, seed: int, repetitions: int,
                             asymmetric: bool) -> float:
    generator = torch.Generator().manual_seed(seed + 404_009 + asymmetric)
    arms = []
    for size in (batch // 2, batch // 2, batch):
        shape = (repetitions, size, 1)
        if asymmetric:
            tokens = torch.empty(shape, dtype=torch.float64).exponential_(1, generator=generator) - 1
        else:
            tokens = torch.randn(shape, dtype=torch.float64, generator=generator)
        arms.append(tokens.mean(1))
    return float(normalized_split_skew(*arms, batch))


def run_measurement(batches: Sequence[int] = BATCHES, duration: int = 1024,
                    seeds: Sequence[int] = MEASUREMENT_SEEDS,
                    held_out: Sequence[int] = HELD_OUT_SEEDS, repetitions: int = 256,
                    lags: Sequence[int] = (4, 8)) -> dict[str, object]:
    """Run real forward/backward/update paths with separate calibration and held-out seeds."""
    force = duration ** -0.5
    rows = []
    for seed_role, seed_values in (("calibration", seeds), ("held_out", held_out)):
        for seed in seed_values:
            for batch in batches:
                positive, covariance = _shipped_run(batch, duration, seed, force, lags[0])
                negative, _ = _shipped_run(batch, duration, seed, -force, lags[0])
                response_value = float(response(positive, negative, force))
                tail_values = {str(lag): float(integrated_covariance(positive, lag)) for lag in lags}
                permutation = torch.randperm(len(positive), generator=torch.Generator().manual_seed(seed + batch))
                rows.append({"role": seed_role, "seed": seed, "batch": batch,
                             "skew": _shipped_skew(batch, duration, seed, repetitions),
                             "skew_null": _scalar_skew_calibration(batch, seed, repetitions, False),
                             "skew_known_alternative": _scalar_skew_calibration(batch, seed, repetitions, True),
                             "response": response_value,
                             "response_null": float(response(positive, positive.clone(), force)),
                             "integrated_covariance": covariance,
                             "covariance_null": float(integrated_covariance(positive[permutation], lags[0])),
                             "filter_tails": tail_values})
    fixed = {}
    for name, optimizer in (("muon", MUON), ("lion", LION)):
        try:
            fixed[name] = rendered_configuration(batches[0], duration, optimizer)
        except ValueError as error:
            fixed[name] = {"undetermined": str(error)}
    return {"batches": list(batches), "duration": duration, "force": force,
            "rendered_adam": {str(batch): rendered_configuration(batch, duration) for batch in batches},
            "fixed_filter_rendering": fixed, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=1024)
    parser.add_argument("--repetitions", type=int, default=256)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = run_measurement(duration=args.duration, repetitions=args.repetitions)
    rendered = json.dumps(report, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()

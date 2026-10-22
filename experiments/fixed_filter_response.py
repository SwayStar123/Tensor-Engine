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
from tensor_engine.sde import Undetermined
from tensor_engine.torch_optim import EngineOptimizer

BATCHES = (4, 8, 16, 32)
DURATION_REFERENCE = 1024
HAC_LAG = 64
RESPONSE_FAMILY_ALPHA = 0.05
RESPONSE_NULL_REPLICATES = 999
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


def _shipped_setup(batch: int, duration: int, optimizer=ADAM):
    traced = trace(SmallModel, _example, (4, 8), {"x": "BF"})
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer, training=TrainingScale.weak_force())
    model = SmallModel(4).double()
    ratios = {"batch": batch / BATCHES[-1], "tokens": duration / DURATION_REFERENCE}
    traced.init_(model, rules, 4, ratios)
    return traced, rules, model, ratios


def _shipped_groups(batch: int, duration: int, optimizer=ADAM):
    traced, rules, model, ratios = _shipped_setup(batch, duration, optimizer)
    groups = traced.param_groups(model, rules, 4, 1e-2, 1e-8, ratios, optimizer=optimizer)
    return model, groups


def rendered_configuration(batch: int, duration: int, optimizer=ADAM) -> list[dict[str, object]] | dict[str, object]:
    """Render exactly the scalar settings passed to ``EngineOptimizer``."""
    traced, rules, model, ratios = _shipped_setup(batch, duration, optimizer)
    missing = [{"parameter": name, "coefficient": coefficient, "reason": value.reason}
               for name, rule in rules.items()
               for coefficient in ("lr", "eps", "weight_decay")
               if isinstance((value := getattr(rule, coefficient)), Undetermined)]
    if missing:
        return {"undetermined": missing}
    groups = traced.param_groups(model, rules, 4, 1e-2, 1e-8, ratios, optimizer=optimizer)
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
    """Compute the normalised split-batch skew statistic."""
    if batch < 2 or batch % 2:
        raise ValueError(f"batch {batch} must be a positive even integer")
    for name, samples in (("g1", g1), ("g2", g2), ("independent", independent)):
        if not samples.is_floating_point() or not bool(torch.isfinite(samples).all()):
            raise ValueError(f"{name} samples must be finite floating values")
    if not math.isfinite(token_sd) or token_sd <= 0:
        raise ValueError("token_sd must be finite and positive")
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


def _shipped_run(batch: int, duration: int, seed: int, force: float, lag: int,
                 parameter_name: str, data_seed: int | None = None) -> tuple[torch.Tensor, float]:
    torch.manual_seed(seed)
    model, groups = _shipped_groups(batch, duration)
    optimizer = EngineOptimizer(groups)
    generator = torch.Generator().manual_seed(seed + 91_003 if data_seed is None else data_seed)
    parameters = dict(model.named_parameters())
    if parameter_name not in parameters:
        raise ValueError(f"unknown probed parameter {parameter_name!r}")
    parameter = parameters[parameter_name]
    group = next((group for group in optimizer.param_groups if group["name"] == parameter_name), None)
    if group is None:
        raise RuntimeError(f"EngineOptimizer has no group for probed parameter {parameter_name!r}")
    direction = parameter.detach().flatten().clone()
    direction = direction / direction.norm()
    updates = []
    for _ in range(duration // batch):
        before = {name: current.detach().clone() for name, current in model.named_parameters()}
        optimizer.zero_grad()
        x, target = _data(batch, generator, force)
        (model(x) - target).square().mean().backward()
        optimizer.step()
        delta = parameter.detach().flatten() - before[parameter_name].flatten()
        updates.append(delta @ direction / group["lr"])
        with torch.no_grad():
            for name, current in model.named_parameters():
                current.copy_(before[name])
    series = torch.stack(updates)
    tail = series[len(series) // 2:]
    if lag >= len(tail):
        raise ValueError(f"HAC lag {lag} must be smaller than stationary tail length {len(tail)}")
    return tail[:, None], float(integrated_covariance(tail, lag))


def _shipped_skew_arms(batch: int, duration: int, seed: int,
                       repetitions: int,
                       data: Callable[[nn.Module, int, torch.Generator], tuple[torch.Tensor, torch.Tensor]]
                       | None = None) -> tuple[list[torch.Tensor], float]:
    torch.manual_seed(seed)
    model, groups = _shipped_groups(batch, duration)
    optimizer = EngineOptimizer(groups)
    train = torch.Generator().manual_seed(seed + 31_337)
    for _ in range(duration // batch):
        optimizer.zero_grad()
        x, target = _data(batch, train)
        (model(x) - target).square().mean().backward()
        optimizer.step()
    direction = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
    direction = direction / direction.norm()
    generator = torch.Generator().manual_seed(seed + 710_021)
    sizes = (batch // 2, batch // 2, batch, 1)
    arms = []
    for size in sizes:
        values = []
        for _ in range(repetitions):
            model.zero_grad()
            x, target = _data(size, generator) if data is None else data(model, size, generator)
            prediction = model(x)
            (prediction - target).square().mean().backward()
            gradient = torch.cat([parameter.grad.flatten() for parameter in model.parameters()])
            values.append(gradient @ direction)
        arms.append(torch.stack(values)[:, None])
    if len(arms) != 4 or any(arm.shape != (repetitions, 1) for arm in arms):
        raise ValueError("projection batches must return four (repetitions, 1) tensors")
    token_sd = float(arms.pop().std())
    return arms, token_sd


def _shipped_skew(batch: int, duration: int, seed: int, repetitions: int) -> float:
    arms, token_sd = _shipped_skew_arms(batch, duration, seed, repetitions)
    return float(normalized_split_skew(*arms, batch, token_sd))


def randomized_response_nulls(positive: torch.Tensor, negative: torch.Tensor, force: float,
                              repetitions: int, generator: torch.Generator) -> torch.Tensor:
    """Randomised-label null draws for the paired response contrast."""
    if repetitions < 1:
        raise ValueError("response null repetitions must be positive")
    if positive.shape != negative.shape or positive.ndim != 2:
        raise ValueError("positive and negative updates must have equal (time, coordinate) shapes")
    if force <= 0:
        raise ValueError("force must be positive")
    differences = positive - negative
    signs = torch.randint(0, 2, (repetitions, len(differences), 1), generator=generator,
                          device=differences.device, dtype=torch.int64) * 2 - 1
    return (signs * differences).mean(dim=(1, 2)) / (2 * force)


def _scalar_skew_calibration(batch: int, seed: int, repetitions: int,
                             asymmetric: bool) -> float:
    generator = torch.Generator().manual_seed(seed + 404_009 + asymmetric)
    arms = []
    for size in (batch // 2, batch // 2, batch, 1):
        shape = (repetitions, size, 1)
        if asymmetric:
            tokens = torch.empty(shape, dtype=torch.float64).exponential_(1, generator=generator) - 1
        else:
            tokens = torch.randn(shape, dtype=torch.float64, generator=generator)
        arms.append(tokens.mean(1))
    token_sd = float(arms.pop().std())
    return float(normalized_split_skew(*arms, batch, token_sd))


def _validate_measurement_grid(batches: Sequence[int], duration: int, repetitions: int,
                               lags: Sequence[int]) -> None:
    if len(batches) < 4 or len(set(batches)) < 4:
        raise ValueError("batches must contain at least four distinct values")
    if any(not isinstance(batch, int) or batch < 2 or batch % 2 for batch in batches):
        raise ValueError("batches must contain positive even integers")
    if duration <= 0:
        raise ValueError("duration must be positive")
    if any(duration % batch for batch in batches):
        raise ValueError("duration must be divisible by every batch size")
    if repetitions < 2:
        raise ValueError("repetitions must be at least two")
    if not lags or len(set(lags)) != len(lags) or any(not isinstance(lag, int) or lag < 0 for lag in lags):
        raise ValueError("lags must contain unique nonnegative integers")
    largest_lag = max(lags)
    for batch in batches:
        tail_length = duration // batch - duration // batch // 2
        if tail_length < 3 or largest_lag >= tail_length:
            raise ValueError(
                f"duration {duration} gives stationary tail length {tail_length} for batch {batch}; "
                f"it must exceed max lag {largest_lag} and contain at least three updates")


def run_measurement(batches: Sequence[int] = BATCHES, duration: int = 1024,
                    seeds: Sequence[int] = MEASUREMENT_SEEDS,
                    held_out: Sequence[int] = HELD_OUT_SEEDS, repetitions: int = 256,
                    lags: Sequence[int] = (4, 8), parameter_name: str = "output.weight",
                    response_null_repetitions: int = RESPONSE_NULL_REPLICATES) -> dict[str, object]:
    """Run real forward/backward/update paths with separate calibration and held-out seeds."""
    _validate_measurement_grid(batches, duration, repetitions, lags)
    if len(seeds) < 3 or len(held_out) < 3 or set(seeds) & set(held_out):
        raise ValueError("calibration and held-out seeds must be disjoint and contain at least three values each")
    if response_null_repetitions < 1:
        raise ValueError("response null repetitions must be positive")
    force = duration ** -0.5
    rows = []
    for seed_role, seed_values in (("calibration", seeds), ("held_out", held_out)):
        for seed in seed_values:
            for batch in batches:
                positive, _ = _shipped_run(batch, duration, seed, force, lags[0], parameter_name)
                negative, _ = _shipped_run(batch, duration, seed, -force, lags[0], parameter_name)
                zero, covariance = _shipped_run(batch, duration, seed, 0.0, lags[0], parameter_name,
                                                seed + 1_000_003)
                response_value = float(response(positive, negative, force))
                nulls = randomized_response_nulls(
                    positive, negative, force, response_null_repetitions,
                    torch.Generator().manual_seed(seed + 2_000_003 + batch))
                tail_values = {str(lag): float(integrated_covariance(zero, lag)) for lag in lags}
                permutation = torch.randperm(len(zero), generator=torch.Generator().manual_seed(seed + batch))
                rows.append({"role": seed_role, "seed": seed, "batch": batch,
                             "skew": _shipped_skew(batch, duration, seed, repetitions),
                             "skew_null": _scalar_skew_calibration(batch, seed, repetitions, False),
                             "skew_known_alternative": _scalar_skew_calibration(batch, seed, repetitions, True),
                             "response": response_value,
                             "response_nulls": nulls.tolist(),
                             "integrated_covariance": covariance,
                             "covariance_null": float(integrated_covariance(zero[permutation], lags[0])),
                             "filter_tails": tail_values})
    comparison_count = len(batches) * len(held_out)
    quantile = 1 - RESPONSE_FAMILY_ALPHA / comparison_count
    null_limits = {}
    for batch in batches:
        draws = torch.tensor([value for row in rows
                              if row["role"] == "calibration" and row["batch"] == batch
                              for value in row["response_nulls"]])
        null_limits[batch] = float(torch.quantile(draws.abs(), quantile, interpolation="higher"))
    for row in rows:
        row["response_outside_calibrated_null"] = abs(row["response"]) > null_limits[row["batch"]]
    fixed = {}
    for name, optimizer in (("muon", MUON), ("lion", LION)):
        fixed[name] = rendered_configuration(batches[0], duration, optimizer)
    return {"batches": list(batches), "duration": duration, "force": force,
            "response_family_alpha": RESPONSE_FAMILY_ALPHA,
            "response_null_quantile": quantile,
            "response_null_limits": {str(batch): limit for batch, limit in null_limits.items()},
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

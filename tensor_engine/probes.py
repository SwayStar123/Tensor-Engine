"""Measurements of structural inputs used by Tensor Engine's theory.

The functions in this module do not infer scaling rules.  They reduce gradients or
activations observed in ordinary forward/backward passes to quantities which the
theory otherwise has to take as assumptions (in the same sense that it takes a
tensor shape as input).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn


Gradient = Mapping[nn.Parameter, Tensor]


def _groups(model: nn.Module, param_groups=None) -> list[dict]:
    if param_groups is None:
        return [{"params": list(model.parameters()), "name": "all"}]
    if isinstance(param_groups, torch.optim.Optimizer):
        return list(param_groups.param_groups)
    return [dict(group) for group in param_groups]


def capture_gradients(model: nn.Module, *, clone: bool = True) -> dict[nn.Parameter, Tensor]:
    """Capture the current gradients, normally immediately after ``backward()``.

    Missing gradients are omitted, allowing conditional models and frozen
    parameters.  Repeated calls provide the microbatch gradients accepted by
    :func:`gradient_noise_scale` and the per-use gradients accepted by
    :func:`effective_positions`.
    """
    return {
        parameter: parameter.grad.detach().clone() if clone else parameter.grad.detach()
        for parameter in model.parameters()
        if parameter.grad is not None
    }


def _metric_diagonal(parameter: nn.Parameter, group: dict, optimizer) -> Tensor | None:
    metric = group.get("metric", "auto")
    if isinstance(metric, Mapping):
        return metric.get(parameter)
    if isinstance(metric, Tensor):
        return metric
    if metric == "identity" or (metric == "auto" and optimizer is None):
        return None
    if metric in {"muon", "orthogonal"}:
        raise ValueError("Muon's orthogonalisation is not a fixed quadratic metric; B_noise is undefined")
    transform_name = getattr(group.get("transform"), "name", group.get("direction"))
    if metric == "auto" and transform_name == "orthogonal":
        raise ValueError("Muon's orthogonalisation is not a fixed quadratic metric; B_noise is undefined")
    state = optimizer.state.get(parameter, {}) if optimizer is not None else {}
    second_moment = state.get("exp_avg_sq", state.get("v"))
    if metric in {"adam", "auto"} and second_moment is not None:
        eps = group.get("eps", optimizer.defaults.get("eps", 0.0))
        return second_moment.sqrt().add(eps).reciprocal()
    if metric == "adam":
        raise ValueError("Adam metric requires initialized exp_avg_sq state")
    if metric == "auto":
        # State-free optimizers have the Euclidean metric.  A matrix transform
        # cannot silently masquerade as one: users mark it ``metric='muon'``.
        return None
    raise ValueError(f"unknown metric {metric!r}")


def _quadratic(gradient: Gradient, params: Sequence[nn.Parameter], group: dict, optimizer) -> float:
    result = 0.0
    for parameter in params:
        if parameter not in gradient:
            continue
        value = gradient[parameter].double()
        diagonal = _metric_diagonal(parameter, group, optimizer)
        result += float(value.square().sum() if diagonal is None else (value.square() * diagonal).sum())
    return result


@dataclass(frozen=True)
class NoiseScaleEstimate:
    """An unbiased signal/noise decomposition and their ratio.

    ``variance`` is a delete-one jackknife estimate for the variance of the
    ratio.  The ratio itself is not unbiased (no finite-sample ratio estimator
    can generally be), while ``signal`` and ``noise`` are the unbiased
    McCandlish two-batch-size estimates.
    """

    noise_scale: float
    signal: float
    noise: float
    variance: float
    small_batch_size: int
    big_batch_size: int


def _noise_one(gradients: Sequence[Gradient], params, group, optimizer, b: int, jackknife=True):
    n = len(gradients)
    big = {p: torch.stack([g[p] for g in gradients if p in g]).mean(0) for p in params
           if any(p in g for g in gradients)}
    small_sq = sum(_quadratic(g, params, group, optimizer) for g in gradients) / n
    big_sq = _quadratic(big, params, group, optimizer)
    B = b * n
    signal = (B * big_sq - b * small_sq) / (B - b)
    noise = b * B * (small_sq - big_sq) / (B - b)
    ratio = noise / signal if signal > 0 else math.inf
    variance = math.nan
    if jackknife and n > 2:
        leave = []
        for i in range(n):
            subset = gradients[:i] + gradients[i + 1:]
            leave.append(_noise_one(subset, params, group, optimizer, b, False).noise_scale)
        if all(math.isfinite(x) for x in leave):
            mean = sum(leave) / n
            variance = (n - 1) / n * sum((x - mean) ** 2 for x in leave)
    return NoiseScaleEstimate(ratio, signal, noise, variance, b, B)


def gradient_noise_scale(
    model: nn.Module,
    gradients: Sequence[Gradient],
    param_groups=None,
    *,
    small_batch_size: int = 1,
) -> dict[str, NoiseScaleEstimate]:
    """McCandlish's two-batch-size estimate, overall and per parameter group.

    Each item of ``gradients`` is a *mean* gradient from an independent
    microbatch of the same size.  Their average is the large-batch gradient.
    Metrics may be supplied as a group ``metric`` (``identity``, ``adam``, or a
    parameter-to-diagonal mapping).  Passing an Adam optimizer uses its current
    second moment.  Muon's nonlinear orthogonalisation has no fixed ``P`` and is
    deliberately reported as undefined.
    """
    if len(gradients) < 2 or small_batch_size < 1:
        raise ValueError("at least two equal, nonempty microbatches are required")
    optimizer = param_groups if isinstance(param_groups, torch.optim.Optimizer) else None
    groups = _groups(model, param_groups)
    answer = {}
    all_params = []
    for index, group in enumerate(groups):
        params = list(group["params"])
        all_params.extend(params)
        name = str(group.get("name", index))
        answer[name] = _noise_one(list(gradients), params, group, optimizer, small_batch_size)
    if len(groups) > 1:
        # Overall uses each group's own metric, rather than pretending a single
        # diagonal applies to heterogeneous optimizer groups.
        pieces = [answer[str(g.get("name", i))] for i, g in enumerate(groups)]
        signal, noise = sum(x.signal for x in pieces), sum(x.noise for x in pieces)
        answer["overall"] = NoiseScaleEstimate(noise / signal if signal > 0 else math.inf,
                                                signal, noise, math.nan, small_batch_size,
                                                small_batch_size * len(gradients))
    else:
        answer["overall"] = next(iter(answer.values()))
    return answer


class OnlineNoiseScale:
    """Exponentially smoothed live noise scale with propagated uncertainty."""

    def __init__(self, smoothing: float = 0.1):
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in (0, 1]")
        self.smoothing = smoothing
        self.value: float | None = None
        self.variance = 0.0

    def update(self, estimate: NoiseScaleEstimate) -> float:
        a = self.smoothing
        if self.value is None:
            self.value, self.variance = estimate.noise_scale, estimate.variance
        else:
            self.value = (1 - a) * self.value + a * estimate.noise_scale
            self.variance = (1 - a) ** 2 * self.variance + a**2 * estimate.variance
        return self.value

    @property
    def stationary_variance_factor(self) -> float:
        """Multiplier ``a/(2-a)`` for iid estimates of common variance."""
        return self.smoothing / (2 - self.smoothing)


def effective_positions(use_gradients: Sequence[Tensor], *, query: int | None = None) -> Tensor:
    """Measure ``P_eff = S_qq w / gamma²`` from per-use gradient contributions.

    With ``query=None`` the result is averaged over uses; otherwise it is the
    energy share for that use.  Leading dimensions are flattened, so this is
    valid for parameters of every shape.
    """
    uses = torch.stack([g.detach().double().reshape(-1) for g in use_gradients])
    total = uses.sum(0)
    w = total.square().sum()
    indices = range(len(uses)) if query is None else (query,)
    values = []
    for q in indices:
        sqq = uses[q].square().sum()
        gamma = (uses[q] * total).sum()
        values.append(sqq * w / gamma.square())
    return torch.stack(values).mean()


def attention_effective_keys(probabilities: Tensor, *, head_dim: int = -3) -> Tensor:
    """Return mean ``1/sum_k p_k²`` for every head.

    The final dimension is keys; all dimensions except ``head_dim`` are
    averaged (typically batch and query).  No module naming convention or
    attention implementation is assumed.
    """
    k_eff = probabilities.detach().double().square().sum(-1).reciprocal()
    head = head_dim % probabilities.ndim
    if head == probabilities.ndim - 1:
        raise ValueError("head_dim cannot be the key dimension")
    head_after_key_reduction = head
    reduce = tuple(i for i in range(k_eff.ndim) if i != head_after_key_reduction)
    return k_eff.mean(reduce)


def muon_effective_rank(gradient: Tensor) -> Tensor:
    """Participation ratio ``(sum s)² / sum s²`` of matrix singular values."""
    if gradient.ndim < 2:
        raise ValueError("Muon effective rank requires a matrix gradient")
    matrix = gradient.detach().double().reshape(gradient.shape[0], -1)
    singular = torch.linalg.svdvals(matrix)
    return singular.sum().square() / singular.square().sum()


@dataclass(frozen=True)
class RotatedSpread:
    decay: float
    participation: float


def _decay(energy: Tensor) -> RotatedSpread:
    energy = energy.double().clamp_min(torch.finfo(torch.float64).tiny)
    energy = energy.sort(descending=True).values
    rank = torch.arange(1, len(energy) + 1, dtype=torch.float64, device=energy.device)
    x, y = rank.log(), energy.log()
    slope = ((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum()
    pr = energy.sum().square() / energy.square().sum()
    return RotatedSpread(float(-slope), float(pr))


def soap_rotated_spread(gradient: Tensor, left_basis: Tensor, right_basis: Tensor) -> tuple[RotatedSpread, RotatedSpread]:
    """Fit T7's decay ``e_i ~ i^-a`` to rotated-gradient energy per side."""
    rotated = left_basis.detach().double().T @ gradient.detach().double() @ right_basis.detach().double()
    return _decay(rotated.square().sum(1)), _decay(rotated.square().sum(0))


def position_correlation_beta(use_gradients: Sequence[Tensor]) -> Tensor:
    """Measure the engine's Beta: ``K_eff = K^beta`` in its sum model.

    The equicorrelated model has ``||sum g||² / mean||g||² =
    K + K(K-1)/K_eff``.  Negative/no measured common correlation is treated as
    the independent endpoint ``K_eff=K``; finite-sample values are confined to
    the assumption's declared interval.
    """
    if len(use_gradients) < 2:
        raise ValueError("beta requires at least two positions")
    uses = torch.stack([g.detach().double().reshape(-1) for g in use_gradients])
    k = len(uses)
    summed_energy = uses.sum(0).square().sum()
    mean_energy = uses.square().sum(1).mean()
    coherent = summed_energy / mean_energy - k
    if coherent <= 0:
        effective = torch.as_tensor(float(k), dtype=uses.dtype, device=uses.device)
    else:
        effective = (k * (k - 1) / coherent).clamp(1, k)
    return effective.log() / math.log(k)

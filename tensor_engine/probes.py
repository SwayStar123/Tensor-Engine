"""Measurements of structural inputs used by Tensor Engine's theory.

The functions in this module do not infer scaling rules.  They reduce gradients or
activations observed in ordinary forward/backward passes to quantities which the
theory otherwise has to take as assumptions (in the same sense that it takes a
tensor shape as input).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn

from .calculus import Elementwise, Identity, Transform, group_transform


Gradient = Mapping[nn.Parameter, Tensor]

# McCandlish two-batch simplified-noise-scale estimator (main.tex:415-428).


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


def _adam_metric(parameter: nn.Parameter, group: dict, optimizer) -> Tensor:
    """``1 / (sqrt(v_hat) + eps)`` from an Adam-style optimizer's live second moment (bias-corrected when the
    state counts steps, as torch's ``step`` and `EngineOptimizer`'s ``t`` do)."""
    if optimizer is None:
        raise ValueError("the Adam metric needs the optimizer (its second-moment state)")
    state = optimizer.state.get(parameter, {})
    if "members" in state:
        raise ValueError("stacked (per-member) optimizer state: pass an explicit parameter-to-diagonal metric")
    second = state.get("exp_avg_sq", state.get("v"))
    if second is None:
        raise ValueError("the Adam metric requires an initialized second-moment state")
    step, betas = state.get("step", state.get("t")), group.get("betas")
    if step and betas is not None:
        second = second / (1 - betas[1] ** float(step))
    eps = group.get("eps", optimizer.defaults.get("eps", 0.0))
    return second.double().sqrt().add(eps).reciprocal()


def _metric_diagonal(parameter: nn.Parameter, group: dict, optimizer) -> Tensor | None:
    """The diagonal of the quadratic metric ``P`` of the group's update (None: Euclidean).

    ``group["metric"]`` may be ``"identity"``, ``"adam"``, a tensor, or a parameter-to-diagonal mapping.  The default,
    ``"auto"``, reads the group's engine transform (`calculus.group_transform`): SGD is Euclidean, damped Adam has the
    Adam metric, and every other transform (Muon, Shampoo, SOAP, Lion, ...) is refused, because its update is not a
    fixed diagonal quadratic form.  A group without a transform (a plain torch optimizer) is recognised as Adam (by its
    class or second-moment state) or as SGD; an unrecognised optimizer is refused rather than assumed Euclidean.
    """
    metric = group.get("metric", "auto")
    if isinstance(metric, Mapping):
        return metric[parameter]
    if isinstance(metric, Tensor):
        return metric
    if metric == "identity":
        return None
    if metric == "adam":
        return _adam_metric(parameter, group, optimizer)
    if metric in {"muon", "orthogonal"}:
        raise ValueError("Muon's orthogonalisation is not a fixed quadratic metric; B_noise is undefined")
    if metric != "auto":
        raise ValueError(f"unknown metric {metric!r}")
    if "transform" in group or "direction" in group:
        transform = group_transform(group)
        if isinstance(transform, Identity):
            return None
        if isinstance(transform, Elementwise) and transform.damped and transform.plain_step:
            return _adam_metric(parameter, group, optimizer)
        raise ValueError(f"the {transform.name} update is not a fixed diagonal quadratic metric, so B_noise is "
                         "undefined for it; pass metric=<a parameter-to-diagonal mapping> to choose one")
    if optimizer is None or isinstance(optimizer, torch.optim.SGD):
        return None
    is_adam = isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
    if is_adam or "exp_avg_sq" in optimizer.state.get(parameter, {}):
        return _adam_metric(parameter, group, optimizer)
    raise ValueError(f"cannot infer the metric of {type(optimizer).__name__}; pass metric= explicitly")


def _quadratic(gradient: Gradient, metrics: Mapping[nn.Parameter, Tensor | None]) -> float:
    """``g^T P g`` over the parameters in ``metrics`` (a parameter missing from ``gradient`` contributes zero)."""
    result = 0.0
    for parameter, diagonal in metrics.items():
        if parameter in gradient:
            square = gradient[parameter].double().square()
            result += float(square.sum() if diagonal is None else (square * diagonal).sum())
    return result


def _signal_noise(gradients: Sequence[Gradient], metrics, b: int) -> tuple[float, float]:
    """Unbiased signal/noise estimates from independent microbatch means; missing gradients count as zero."""
    n = len(gradients)
    mean = {}
    for parameter in metrics:
        present = [g[parameter] for g in gradients if parameter in g]
        if present:
            mean[parameter] = torch.stack(present).sum(0) / n
    small = sum(_quadratic(g, metrics) for g in gradients) / n
    big = _quadratic(mean, metrics)
    total = b * n
    return (total * big - b * small) / (total - b), b * total * (small - big) / (total - b)


def _jackknife_covariance(leave_one_out: Tensor) -> Tensor:
    """Delete-one jackknife covariance of an estimator, from its n leave-one-out values (shape (n, k))."""
    n = len(leave_one_out)
    centred = leave_one_out - leave_one_out.mean(0)
    return (n - 1) / n * centred.T @ centred


@dataclass(frozen=True)
class NoiseScaleEstimate:
    """An unbiased signal/noise decomposition, their ratio, and the uncertainty of all three.

    ``signal`` and ``noise`` are unbiased two-batch-size estimates. Their ``(signal_variance,
    noise_variance, covariance)`` are delete-one jackknife values (NaN with fewer than three microbatches).  The
    ratio ``noise_scale`` is not unbiased (no finite-sample ratio estimator generally is) and is infinite when the
    sampled signal is not positive; ``variance`` is its first-order (delta-method) variance, from the three jackknife
    values.
    """

    noise_scale: float
    signal: float
    noise: float
    variance: float
    small_batch_size: int
    big_batch_size: int
    signal_variance: float = math.nan
    noise_variance: float = math.nan
    covariance: float = math.nan


def _ratio(signal: float, noise: float) -> float:
    return noise / signal if signal > 0 else math.inf


def _ratio_variance(signal: float, noise: float, signal_variance: float, noise_variance: float,
                    covariance: float) -> float:
    """Delta method for ``noise / signal`` (NaN when the signal is not positive)."""
    if not signal > 0:
        return math.nan
    ratio = noise / signal
    return (noise_variance + ratio**2 * signal_variance - 2 * ratio * covariance) / signal**2


def _estimate(values: Tensor, covariance: Tensor | None, b: int, n: int) -> NoiseScaleEstimate:
    signal, noise = float(values[0]), float(values[1])
    vs, vn, c = (math.nan,) * 3 if covariance is None else (float(covariance[0, 0]), float(covariance[1, 1]),
                                                           float(covariance[0, 1]))
    return NoiseScaleEstimate(_ratio(signal, noise), signal, noise, _ratio_variance(signal, noise, vs, vn, c),
                              b, b * n, vs, vn, c)


def gradient_noise_scale(
    model: nn.Module,
    gradients: Sequence[Gradient],
    param_groups=None,
    *,
    small_batch_size: int = 1,
) -> dict[str, NoiseScaleEstimate]:
    """Two-batch-size estimate, overall and per parameter group.

    Each item of ``gradients`` is a *mean* gradient from an independent
    microbatch of the same size (a parameter absent from one had no gradient
    there).  Their average is the large-batch gradient.  The quadratic form is
    the optimizer metric of each group, inferred from the group's engine
    transform or given as its ``metric`` (see `_metric_diagonal`); non-diagonal
    or nonlinear updates (Muon, Shampoo, SOAP) are refused unless a metric is
    supplied.  The ``"overall"`` entry sums the groups' signals and noises, each
    in its own metric, and carries its own jackknife uncertainty.
    """
    n, b = len(gradients), small_batch_size
    if n < 2 or b < 1:
        raise ValueError("at least two equal, nonempty microbatches are required")
    gradients = list(gradients)
    optimizer = param_groups if isinstance(param_groups, torch.optim.Optimizer) else None
    groups = _groups(model, param_groups)
    names = [str(group.get("name", index)) for index, group in enumerate(groups)]
    if len(set(names)) != len(names) or "overall" in names:
        raise ValueError(f"group names must be unique and not 'overall': {names}")
    metrics = []
    for group in groups:
        used = [p for p in group["params"] if any(p in g for g in gradients)]
        metrics.append({p: _metric_diagonal(p, group, optimizer) for p in used})

    def measure(batches) -> Tensor:
        return torch.tensor([_signal_noise(batches, m, b) for m in metrics], dtype=torch.float64)

    full = measure(gradients)
    leave_one_out = None
    if n >= 3:
        leave_one_out = torch.stack([measure(gradients[:i] + gradients[i + 1:]) for i in range(n)])
    estimates = {}
    for index, name in enumerate(names):
        covariance = None if leave_one_out is None else _jackknife_covariance(leave_one_out[:, index])
        estimates[name] = _estimate(full[index], covariance, b, n)
    if len(groups) > 1:
        covariance = None if leave_one_out is None else _jackknife_covariance(leave_one_out.sum(1))
        estimates["overall"] = _estimate(full.sum(0), covariance, b, n)
    else:
        estimates["overall"] = estimates[names[0]]
    return estimates


class OnlineNoiseScale:
    """Exponentially smoothed live noise scale with propagated uncertainty.

    The ratio ``noise / signal`` of a single estimate is not averaged: one estimate with a non-positive signal is
    infinite and would poison the average for good.  Instead the signal, the noise and their jackknife (co)variances
    are averaged separately with new-observation weight ``smoothing`` = a, and the reported noise scale is the ratio of
    the averages.  For independent estimates the variance of an average obeys ``V_t = (1-a)² V_(t-1) + a² Vhat_t``
    (applied to the signal's, the noise's and their covariance); ``variance`` is the delta-method variance of the
    ratio of the averages from those three.  Training estimates are serially correlated, which this recurrence does
    not model, so it is a lower bound for the uncertainty.
    """

    def __init__(self, smoothing: float = 0.1):
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in (0, 1]")
        self.smoothing = smoothing
        self._means: list[float] | None = None          # signal, noise
        self._variances: list[float] | None = None      # their variances, then covariance

    def update(self, estimate: NoiseScaleEstimate) -> float:
        """Fold one estimate in and return the smoothed noise scale."""
        means = [estimate.signal, estimate.noise]
        variances = [estimate.signal_variance, estimate.noise_variance, estimate.covariance]
        if self._means is None:
            self._means, self._variances = means, variances
        else:
            a = self.smoothing
            self._means = [(1 - a) * old + a * new for old, new in zip(self._means, means)]
            self._variances = [(1 - a) ** 2 * old + a**2 * new for old, new in zip(self._variances, variances)]
        return self.noise_scale

    @property
    def noise_scale(self) -> float:
        """Ratio of the averaged noise to the averaged signal (infinite while the averaged signal is not positive)."""
        if self._means is None:
            raise ValueError("no estimate has been added yet")
        return _ratio(*self._means)

    @property
    def variance(self) -> float:
        """Delta-method variance of `noise_scale` (NaN while the averaged signal is not positive)."""
        if self._means is None:
            raise ValueError("no estimate has been added yet")
        return _ratio_variance(*self._means, *self._variances)


def effective_positions(use_gradients: Sequence[Tensor], *, query: int | None = None) -> Tensor:
    """Within-state covariance diagnostic; averages uses unless ``query`` selects one. Zero coherence yields infinite ``P_eff``."""
    if len(use_gradients) == 0:
        raise ValueError("effective-positions probe has no use gradients")
    detached = []
    for index, gradient in enumerate(use_gradients):
        value = gradient.detach().double().reshape(-1)
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"use gradient {index} contains non-finite values")
        detached.append(value)
    uses = torch.stack(detached)
    total = uses.sum(0)
    w = total.square().sum()
    if not bool(torch.isfinite(total).all()) or not bool(torch.isfinite(w)):
        raise ValueError("effective-positions probe has a non-finite total-gradient reduction")
    indices = range(len(uses)) if query is None else (query,)
    values = []
    for q in indices:
        sqq = uses[q].square().sum()
        gamma = (uses[q] * total).sum()
        denominator = sqq * w
        reductions = torch.stack((sqq, gamma, denominator))
        if not bool(torch.isfinite(reductions).all()):
            raise ValueError(f"use gradient {q} has a non-finite coherence reduction")
        value = denominator / gamma.square() if bool(gamma != 0) else denominator.new_tensor(torch.inf)
        values.append(value)
    aggregate = torch.stack(values).mean()
    return aggregate


def _linear_coherence_terms(
    values: Tensor,
    signals: Tensor,
    gradient: Tensor | None = None,
) -> tuple[Tensor, int]:
    """Return summed linear-action coherence and its entry count; zero denominators contribute zero."""
    if values.shape[:-1] != signals.shape[:-1]:
        raise ValueError(f"linear probe use shapes differ: {tuple(values.shape)} and {tuple(signals.shape)}")
    x = values.detach().double().reshape(-1, values.shape[-1])
    g = signals.detach().double().reshape(-1, signals.shape[-1])
    if len(x) == 0:
        raise ValueError("linear probe has no uses")
    sqq = x.square().mean(-1)[:, None]
    _require_finite(sqq, "coherence denominator")
    gradient = g.T @ x if gradient is None else gradient
    _require_finite(gradient, "coherence gradient")
    if gradient.shape != (g.shape[-1], x.shape[-1]):
        raise ValueError(f"linear probe gradient shape {tuple(gradient.shape)} does not match "
                         f"use coordinates {(g.shape[-1], x.shape[-1])}")
    gamma = x @ gradient.T / x.shape[1]
    w = gradient.square().sum(-1)[None, :] / x.shape[1]
    denominator = sqq * w
    _require_finite(gamma, "coherence numerator")
    _require_finite(w, "coherence denominator")
    _require_finite(denominator, "coherence denominator")
    zero = denominator == 0
    numerator = gamma.square()
    _require_finite(numerator, "coherence numerator")
    coherence = (numerator / denominator.masked_fill(zero, 1)).masked_fill(zero, 0)
    _require_finite(coherence, "coherence")
    total = coherence.sum()
    _require_finite(total, "coherence numerator")
    return total, coherence.numel()


def _linear_coherence(values: Tensor, signals: Tensor, gradient: Tensor | None = None) -> Tensor:
    total, count = _linear_coherence_terms(values, signals, gradient)
    return total / count


@dataclass(frozen=True)
class LinearEffectivePositions:
    """Joint and per-use covariance and gradient-energy diagnostics."""

    forward: Tensor
    backward: Tensor
    uses: tuple[tuple[Tensor, Tensor], ...]
    gradient_energy: Tensor
    diagonal_gradient_energy: Tensor
    gradient_coherence: Tensor
    use_energies: tuple[Tensor, ...]
    cross_use: Tensor
    gradients: tuple[Tensor, ...] = field(repr=False, compare=False)


@dataclass(frozen=True)
class _LookupUse:
    ids: Tensor
    signals: Tensor
    rows: int
    positions: int
    contribution: Tensor


def linear_lookup_use(
    ids: Tensor,
    signals: Tensor,
    rows: int,
    *,
    padding_idx: int | None = None,
    scale_grad_by_freq: bool = False,
) -> _LookupUse:
    """Build a lookup use without materialising its position-by-row one-hot matrix."""
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"lookup ids must have dtype int32 or int64, got {ids.dtype}")
    if ids.shape != signals.shape[:-1]:
        raise ValueError(f"lookup ids shape {tuple(ids.shape)} differs from signal positions {tuple(signals.shape[:-1])}")
    flat_ids = ids.detach().reshape(-1).long()
    flat_signals = signals.detach().double().reshape(-1, signals.shape[-1])
    if padding_idx is not None:
        padding_idx %= rows
    if scale_grad_by_freq:
        counts = torch.bincount(flat_ids, minlength=rows).clamp_min(1)
        flat_signals = flat_signals / counts[flat_ids, None]
    if padding_idx is not None:
        keep = flat_ids != padding_idx
        flat_ids = flat_ids[keep]
        flat_signals = flat_signals[keep]
    contribution = flat_signals.new_zeros(rows, flat_signals.shape[-1])
    contribution.index_add_(0, flat_ids, flat_signals)
    return _LookupUse(flat_ids, flat_signals, rows, ids.numel(), contribution)


def _require_finite(value: Tensor, quantity: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"linear probe {quantity} is non-finite")


def _inverse_coherence(coherence: Tensor) -> Tensor:
    _require_finite(coherence, "coherence")
    if bool(coherence < 0):
        raise ValueError("linear probe coherence is negative")
    if bool(coherence == 0):
        return coherence.new_tensor(torch.inf)
    inverse = coherence.reciprocal()
    _require_finite(inverse, "inverse coherence")
    return inverse


def _use_contribution(use: tuple[Tensor, Tensor] | _LookupUse) -> Tensor:
    if isinstance(use, _LookupUse):
        return use.contribution
    values, signals = use
    x = values.detach().double().reshape(-1, values.shape[-1])
    g = signals.detach().double().reshape(-1, signals.shape[-1])
    return g.T @ x


def _use_coherence_terms(
    use: tuple[Tensor, Tensor] | _LookupUse,
    gradient: Tensor,
    quantity: str,
) -> tuple[tuple[Tensor, int], tuple[Tensor, int]]:
    if not isinstance(use, _LookupUse):
        values, signals = use
        result = (_linear_coherence_terms(values, signals, gradient),
                  _linear_coherence_terms(signals, values, gradient.T))
        for orientation, (numerator, _count) in zip(("forward", "backward"), result):
            _require_finite(numerator, f"{quantity} {orientation} coherence numerator")
        return result
    ids, signals = use.ids, use.signals
    row_norms = gradient.square().sum(-1)
    signal_norms = signals.square().sum(-1)
    _require_finite(row_norms, f"{quantity} backward coherence denominator")
    _require_finite(signal_norms, f"{quantity} backward coherence denominator")
    backward = gradient.new_zeros(())
    for signal, signal_norm in zip(signals, signal_norms):
        denominator = signal_norm * row_norms
        overlap = (gradient @ signal).square()
        _require_finite(denominator, f"{quantity} backward coherence denominator")
        _require_finite(overlap, f"{quantity} backward coherence numerator")
        term = (overlap / denominator.masked_fill(denominator == 0, 1)).masked_fill(
            denominator == 0, 0).sum()
        _require_finite(term, f"{quantity} backward coherence")
        backward += term
        _require_finite(backward, f"{quantity} backward coherence numerator")
    forward_gamma = gradient.T[:, ids].T / use.rows
    forward_denominator = gradient.T.square().mean(-1)[None, :] / use.rows
    _require_finite(forward_gamma, f"{quantity} forward coherence numerator")
    _require_finite(forward_denominator, f"{quantity} forward coherence denominator")
    forward = (forward_gamma.square() /
               forward_denominator.masked_fill(forward_denominator == 0, 1)).masked_fill(
                   forward_denominator == 0, 0).sum()
    _require_finite(forward, f"{quantity} forward coherence numerator")
    _require_finite(backward, f"{quantity} backward coherence numerator")
    return (forward, use.positions * signals.shape[-1]), (backward, use.positions * use.rows)


def linear_effective_positions(
    states: Sequence[Sequence[tuple[Tensor, Tensor] | _LookupUse]],
) -> LinearEffectivePositions:
    """Diagnose linear uses after summing their gradients in parameter orientation."""
    if len(states) == 0:
        raise ValueError("linear probe has no conditional states")
    forwards, backwards, per_state = [], [], []
    energies, diagonal_energies, individual_energies, gradients = [], [], [], []
    expected_uses = None
    for state_index, state in enumerate(states):
        if not state:
            raise ValueError(f"linear probe state {state_index} has no uses")
        contributions = []
        diagonal_energy = None
        for use_index, use in enumerate(state):
            if isinstance(use, _LookupUse):
                values, signals = use.signals, use.signals
            else:
                values, signals = use
            if not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(signals).all()):
                raise ValueError(f"linear probe state {state_index} use {use_index} contains non-finite values")
            x = values.detach().double().reshape(-1, values.shape[-1])
            g = signals.detach().double().reshape(-1, signals.shape[-1])
            if x.shape[0] != g.shape[0]:
                raise ValueError(f"linear probe use shapes differ: {tuple(values.shape)} and {tuple(signals.shape)}")
            contributions.append(_use_contribution(use))
            _require_finite(contributions[-1], f"state {state_index} use {use_index} gradient")
            term = (x.square().sum(-1) if isinstance(use, _LookupUse)
                    else x.square().sum(-1) * g.square().sum(-1)).sum()
            _require_finite(term, f"state {state_index} use {use_index} diagonal gradient energy")
            diagonal_energy = term if diagonal_energy is None else diagonal_energy + term
            _require_finite(diagonal_energy, f"state {state_index} diagonal gradient energy")
        shapes = {tuple(item.shape) for item in contributions}
        if len(shapes) != 1:
            raise ValueError(f"linear probe state {state_index} gradient shapes differ: {sorted(shapes)}")
        if expected_uses is None:
            expected_uses = len(state)
        elif len(state) != expected_uses:
            raise ValueError("linear probe states have different numbers of uses")
        joint = torch.stack(contributions).sum(0)
        _require_finite(joint, f"state {state_index} joint gradient")
        coherence_terms = [_use_coherence_terms(use, joint, f"state {state_index} use {use_index} joint")
                           for use_index, use in enumerate(state)]
        forward_terms = [terms[0] for terms in coherence_terms]
        backward_terms = [terms[1] for terms in coherence_terms]
        forward_coherence = sum(total for total, _ in forward_terms) / sum(count for _, count in forward_terms)
        backward_coherence = sum(total for total, _ in backward_terms) / sum(count for _, count in backward_terms)
        _require_finite(forward_coherence, f"state {state_index} forward coherence")
        _require_finite(backward_coherence, f"state {state_index} backward coherence")
        forwards.append(forward_coherence)
        backwards.append(backward_coherence)
        own_terms = [_use_coherence_terms(use, contribution, f"state {state_index} use {use_index}")
                     for use_index, (use, contribution) in enumerate(zip(state, contributions))]
        per_state.append(tuple((forward[0] / forward[1], backward[0] / backward[1])
                               for forward, backward in own_terms))
        use_energy = tuple(item.square().sum() for item in contributions)
        energy = joint.square().sum()
        for use_index, value in enumerate(use_energy):
            _require_finite(value, f"state {state_index} use {use_index} gradient energy")
        _require_finite(energy, f"state {state_index} joint gradient energy")
        energies.append(energy)
        diagonal_energies.append(diagonal_energy)
        individual_energies.append(use_energy)
        gradients.append(joint)
    per_use = tuple((_inverse_coherence(torch.stack([state[i][0] for state in per_state]).mean()),
                     _inverse_coherence(torch.stack([state[i][1] for state in per_state]).mean()))
                    for i in range(expected_uses or 0))
    use_energies = tuple(torch.stack([state[i] for state in individual_energies]).mean()
                         for i in range(expected_uses or 0))
    for use_index, value in enumerate(use_energies):
        _require_finite(value, f"mean use {use_index} gradient energy")
    energy = torch.stack(energies).mean()
    diagonal_energy = torch.stack(diagonal_energies).mean()
    _require_finite(energy, "mean joint gradient energy")
    _require_finite(diagonal_energy, "mean diagonal gradient energy")
    if not bool(diagonal_energy > 0):
        raise ValueError("linear probe has zero gradient diagonal energy")
    gradient_coherence = energy / diagonal_energy
    _require_finite(gradient_coherence, "gradient coherence")
    cross_use = energy - torch.stack(use_energies).sum()
    _require_finite(cross_use, "cross-use gradient energy")
    return LinearEffectivePositions(
        _inverse_coherence(torch.stack(forwards).mean()),
        _inverse_coherence(torch.stack(backwards).mean()),
        per_use,
        energy,
        diagonal_energy,
        gradient_coherence,
        use_energies,
        cross_use,
        tuple(gradients),
    )


def optimizer_response_fraction(
    states: Sequence[tuple[Tensor, Tensor, Tensor]],
    transform: Transform,
    *,
    histories: Sequence[Sequence[Tensor]] | None = None,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 0.0,
    weight: Tensor | None = None,
) -> Tensor:
    """Measure conditional action of an optimizer's actual gradient transform.

    A state is ``(values, signals, tested_values)``.  All uses in that state are
    summed into ``signals.T @ values`` before the calculus transform is applied.
    ``histories`` optionally supplies earlier already-aggregated gradients for each
    state.  Inputs are never centred, so an intercept remains in the response.
    Each state's row-aggregated squared cosine is computed, then the states are averaged. ``weight``: the parameter
    the transform updates (the gradient's shape), required by a weight-relative transform (`LAMB`).
    """
    if len(states) == 0:
        raise ValueError("optimizer-response probe has no conditional states")
    if histories is None:
        histories = [()] * len(states)
    if len(histories) != len(states):
        raise ValueError("optimizer-response histories must match the conditional states")
    fractions = []
    for index, ((values, signals, tested), history) in enumerate(zip(states, histories)):
        if values.shape[:-1] != signals.shape[:-1]:
            raise ValueError(f"optimizer-response state {index} use shapes differ")
        x = values.detach().double().reshape(-1, values.shape[-1])
        g = signals.detach().double().reshape(-1, signals.shape[-1])
        tested = tested.detach().double().reshape(-1, tested.shape[-1])
        if len(x) == 0 or len(tested) == 0:
            raise ValueError(f"optimizer-response state {index} has no uses or tested values")
        if tested.shape[-1] != x.shape[-1]:
            raise ValueError(f"optimizer-response state {index} tested values do not match the parameter")
        gradient = g.T @ x
        previous = [item.detach().double() for item in history]
        if any(item.shape != gradient.shape for item in previous):
            raise ValueError(f"optimizer-response state {index} history shape differs from its gradient")
        tensors = (*previous, gradient)
        if not all(bool(torch.isfinite(item).all()) for item in (*tensors, tested)):
            raise ValueError(f"optimizer-response state {index} contains non-finite values")
        state = {}
        update = None
        for step, item in enumerate(tensors, 1):
            update = transform.execute(item, state, step, betas, eps, weight=weight)
        assert update is not None
        if tested.shape != update.shape:
            raise ValueError(f"optimizer-response state {index} tested values do not match update rows")
        action = (tested * update).mean(-1).square()
        scale = tested.square().mean(-1) * update.square().mean(-1)
        if not bool(torch.isfinite(action).all()) or not bool(torch.isfinite(scale).all()):
            raise ValueError(f"optimizer-response state {index} has a non-finite reduction")
        if not bool(scale.sum() > 0):
            raise ValueError(f"optimizer-response state {index} has zero input or update energy")
        fractions.append(action.sum() / scale.sum())
    return torch.stack(fractions).mean()


def tested_use_noncancellation(update: Tensor, values: Tensor, effective_positions: float) -> Tensor:
    """Observed RMS action relative to its predicted diluted scale.

    ``update`` is a matrix (with any leading output dimensions) and ``values`` is one or more tested input vectors.
    The prediction is the product of their entrywise RMS values and
    ``sqrt(n + n² / P_eff)``, including both the fluctuation and coherent terms.
    """
    if update.ndim < 2 or values.ndim < 1 or update.shape[-1] != values.shape[-1]:
        raise ValueError(f"tested-use shapes do not contract: {tuple(update.shape)} and {tuple(values.shape)}")
    matrix = update.detach().double().reshape(-1, update.shape[-1])
    tested = values.detach().double().reshape(-1, values.shape[-1])
    if not bool(torch.isfinite(matrix).all()) or not bool(torch.isfinite(tested).all()):
        raise ValueError("tested-use action requires finite updates and values")
    positions = torch.as_tensor(effective_positions, dtype=torch.double, device=matrix.device)
    if positions.numel() != 1 or not bool(torch.isfinite(positions)) or not bool(positions >= 1):
        raise ValueError("tested-use effective positions must be finite and at least one")
    fan_in = matrix.shape[-1]
    action = (tested @ matrix.T).square().mean().sqrt()
    diluted_gain = torch.sqrt(fan_in + fan_in**2 / positions)
    prediction = matrix.square().mean().sqrt() * tested.square().mean().sqrt() * diluted_gain
    if not bool(torch.isfinite(action)) or not bool(torch.isfinite(prediction)):
        raise ValueError("tested-use action has a nonfinite reduction")
    if not bool(prediction > 0):
        raise ValueError("tested-use action has a zero predicted scale")
    return action / prediction


def attention_effective_keys(probabilities: Tensor, *, head_dim: int = -3) -> Tensor:
    """Return mean ``1/sum_k p_k²`` for every head.

    The final dimension is keys; all dimensions except ``head_dim`` are
    averaged (typically batch and query).  No module naming convention or
    attention implementation is assumed.
    """
    head = head_dim % probabilities.ndim
    if head == probabilities.ndim - 1:
        raise ValueError("head_dim cannot be the key dimension")
    k_eff = probabilities.detach().double().square().sum(-1).reciprocal()
    return k_eff.mean(tuple(i for i in range(k_eff.ndim) if i != head))


def _participation_ratio(energy: Tensor) -> Tensor:
    """``(sum e)² / sum e²``: the number of equal entries carrying the same energy."""
    return energy.sum().square() / energy.square().sum()


def muon_effective_rank(gradient: Tensor) -> Tensor:
    """Energy participation ratio of a matrix gradient's singular values, ``(sum s²)² / sum s⁴``.

    This is the rank ``r`` of the engine's flat-spectrum assumption (`calculus.FLAT_SPECTRUM`): for ``r`` equal
    singular values ``s`` the Frobenius norm is ``s sqrt(r)`` (`claims.FLAT_SINGULAR_VALUE`) and the measure gives
    ``r`` exactly, and it is the same participation ratio SOAP's spread uses (`soap_rotated_spread`).  For a
    decaying spectrum it reads the rank carrying the energy; it does not model the executed Newton-Schulz map, which
    only lifts singular values above a threshold (relative to the largest) to about 1.
    """
    if gradient.ndim < 2:
        raise ValueError("Muon effective rank requires a matrix gradient")
    matrix = gradient.detach().double().reshape(gradient.shape[0], -1)
    return _participation_ratio(torch.linalg.svdvals(matrix).square())


@dataclass(frozen=True)
class RotatedSpread:
    """Spectral decay ``a`` (``e_i ~ i^-a``) and participation ratio of one side's rotated-gradient energy."""

    decay: float
    participation: float


def _decay(energy: Tensor) -> RotatedSpread:
    energy = energy.double()
    energy = energy[energy > 0].sort(descending=True).values       # exact zeros have no logarithm
    if len(energy) < 2:
        raise ValueError("a decay needs at least two nonzero rotated energies")
    rank = torch.arange(1, len(energy) + 1, dtype=torch.float64, device=energy.device)
    x, y = rank.log(), energy.log()
    slope = ((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum()
    return RotatedSpread(float(-slope), float(_participation_ratio(energy)))


def soap_rotated_spread(
    gradient: Tensor, left_basis: Tensor, right_basis: Tensor
) -> tuple[RotatedSpread, RotatedSpread]:
    """Fit T7's decay ``e_i ~ i^-a`` to rotated-gradient energy per side."""
    rotated = left_basis.detach().double().T @ gradient.detach().double() @ right_basis.detach().double()
    return _decay(rotated.square().sum(1)), _decay(rotated.square().sum(0))


def position_correlation_beta(use_gradients: Sequence[Tensor]) -> Tensor:
    """Measure the engine's Beta: ``K_eff = K^beta`` in its sum model.

    The equicorrelated model has ``||sum g||² / mean||g||² =
    K + K(K-1)/K_eff``.  Negative/no measured common correlation is treated as
    the independent endpoint ``K_eff=K``; finite-sample values are confined to
    the assumption's declared interval.  This ``K_eff = 1/c`` (c the average pairwise
    correlation) is the sum model's, not `effective_positions`' P_eff, which differs
    at finite K and saturates at the same ``1/c`` as K grows.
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
